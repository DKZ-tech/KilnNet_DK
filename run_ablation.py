#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_ablation.py —— 正式消融实验矩阵（论文 Table 的唯一来源）
============================================================================
逐档训练 → 统一评估 → 汇总成 Markdown/CSV 表格。每一档只相对上一档**多一个
因素**，因此表格中每一行的增量就是该因素的净贡献。

【消融设计（7 档，逐级叠加）】

| 档 | 名称              | 相对上一档新增的因素                     | 目的 |
|----|-------------------|------------------------------------------|------|
| A0 | 纯数据基线        | —（标准 MGN + 欧拉积分）                  | 基线 |
| A1 | +逐点物理约束(MSE)| 逐点强形式连续性/动量/能量残差，标准 MSE  | 隔离"约束本身" |
| A2 | +鲁棒归约(Huber)  | 把 A1 的 MSE 换成 Huber（抗喷口坏点）      | 隔离鲁棒归约的贡献 |
| A3 | +积分守恒         | 改用控制体积分形式（Green-Gauss 对偶几何） | 隔离"守恒形式 vs 逐点形式" |
| A4 | +源项监督         | 可学习源项 S_θ，监督目标=真值积分能量残差  | 补齐 2D 降维丢失的燃烧放热 |
| A5 | +源项一致性       | IntegralEnergy(预测态) ≈ S_θ(预测态)      | 让守恒约束"压向源项"而非"压向 0" |
| A6 | +AB2 二阶积分     | 二阶 Adams-Bashforth + 自洽中心差分目标    | 时间离散格式的探索性对照 |

⚠ 关于 A6 的诚实说明：AB2 在「完美模型」下不如欧拉（流映射本身精确），数值探查
  显示其收益边际（详见 utils/integrator.py 与 test_integrator.py 测试5b）。
  A6 应作为**探索性对照**呈现并如实报告结果——负结果同样可发表
  （说明时间积分阶数不是本问题的瓶颈）。

【参数预设（--preset）】

所有超参数集中在下面的 `PRESETS` 里，命令行同名参数可逐项覆盖（覆盖值会写进
summary.json，保证可复现）：

  · `--preset dev`    本地冒烟（RTX 2060 6G：batch=4、epochs=30、单 seed）
  · `--preset formal` 论文正式（V100 32G：batch=16、epochs=600、3 个 seed）

`formal` 的三个关键决策及理由（改之前请先看这里）：

  1. **epochs=600 而不是 300**：train 只有 310 帧，batch=16 时每 epoch 仅 20 步，
     300 epoch = 6000 步，对 15 层 MGN 偏少；600 epoch = 12000 步更接近收敛。
  2. **3 个 seed（42/43/44）**：论文表格报 mean±std，主动回应审稿人
     "结果是不是挑种子挑出来的"。代价是 3 倍 GPU 时间（7 档 × 3 = 21 个任务）。
  3. **rollout_steps=100**：test 划分 104 帧 → 最长 103 步；用 100 步把
     "长时程自回归是否发散"这件事讲到接近极限（原来只报 50 步）。

【用法】

  # 只打印命令，不执行（先看一遍参数对不对）
  python run_ablation.py --dry_run

  # 本地冒烟（2 档、2 epoch，几分钟）
  python run_ablation.py --preset dev --only A0,A4 --epochs 2

  # 正式全量（HPC，建议用 sbatch 数组任务；见 hpc/ablation.sbatch）
  python run_ablation.py --preset formal --dataset data/datapkls

  # 断点续跑（已完成的 arm+seed 自动跳过）
  python run_ablation.py --preset formal --skip_done

  # 跑完只重新汇总（扫目录，不在乎 --seeds 是否一致）
  python run_ablation.py --summary_only

产物（默认 result/ablation/）：
  A0_s42/{ckpt.pth,best.pth,train.log,metrics_valid.json,metrics_test.json}
  ...
  summary.md    论文用 Markdown 表格（多 seed 时自动显示 mean±std）
  summary.csv   逐档逐指标明细（含 std 列）
  summary.json  完整结果（含每档每 seed 的完整命令行 + 生效超参数）
"""

import argparse
import csv
import glob
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def _rel_dataset(path):
    """数据集路径显示为相对项目根目录的形式（跨机器/集群路径不可移植）。"""
    try:
        rel = os.path.relpath(os.path.abspath(path), PROJECT_ROOT)
    except ValueError:          # Windows 下跨盘符
        return path
    if rel.startswith('..'):
        return path
    return rel.replace(os.sep, '/')


# =====================================================================
# 一、参数预设（唯一需要改数字的地方）
# =====================================================================
PRESETS = {
    # ---------------- 论文正式档（HPC 双 V100）----------------
    'formal': {
        'epochs': 600,          # 每 epoch 仅 20 步（310 帧/batch16）→ 共 12000 步
        'batch': 16,            # V100 32G 充裕；显存紧可降到 8
        'lr': 1e-4,             # 与 MGN 原版一致
        'noise': 2e-2,          # MGN 原版用 2e-2 作为"rollout 训练噪声"
        'patience': 60,         # eval_every=5 → 最多容忍 300 个 epoch 不改善
        'eval_every': 5,        # 评估要跑完整个 valid 集，别太频繁
        'rollout_steps': 100,   # test 有 103 个有效步
        'seeds': [42, 43, 44],  # 论文报 mean±std
        # --- 物理约束超参 ---
        'phys_warmup': 10,      # 每 epoch 步数少，warmup 需按 epoch 给足
        'huber_k': 3.0,         # δ = 3σ（σ 用 EMA 追踪，见 utils/robust.py）
        'trim_ratio': 0.05,     # trimmed 归约时截掉的比例（备用）
        'w_cont': 1e-3, 'w_mom': 1e-2, 'w_energy': 1e-3,   # 逐点强形式权重
        'wc_int': 1e-3,         # 控制体连续性权重（A3 起）
        # --- 可学习源项 ---
        'src_hidden': 128, 'src_depth': 4, 'src_lr': 1e-3,
        'src_pretrain_steps': 6000,   # 与探查出的 valid R²=0.825 配置一致
        'src_frames': 160,            # 统计量+预训练都用同一批帧，避免切片歧义
        'w_src_sup': 1.0,             # 监督权重
        'w_cons': 1e-2,               # 一致性权重（A5/A6 启用）
    },
    # ---------------- 本地开发档（RTX 2060 6G）----------------
    'dev': {
        'epochs': 30,
        'batch': 4,
        'lr': 1e-4,
        'noise': 2e-2,
        'patience': 30,
        'eval_every': 2,
        'rollout_steps': 50,
        'seeds': [42],
        'phys_warmup': 5,
        'huber_k': 3.0,
        'trim_ratio': 0.05,
        'w_cont': 1e-3, 'w_mom': 1e-2, 'w_energy': 1e-3,
        'wc_int': 1e-3,
        'src_hidden': 128, 'src_depth': 4, 'src_lr': 1e-3,
        'src_pretrain_steps': 2000,
        'src_frames': 60,
        'w_src_sup': 1.0,
        'w_cons': 1e-2,
    },
}

# 预设里可以被命令行逐项覆盖的键 → 对应的命令行参数名
_PRESET_OVERRIDES = {
    'epochs': 'epochs', 'batch': 'batch', 'lr': 'lr', 'noise': 'noise',
    'patience': 'patience', 'eval_every': 'eval_every',
    'rollout_steps': 'rollout_steps',
    'phys_warmup': 'phys_warmup', 'huber_k': 'huber_k',
    'trim_ratio': 'trim_ratio',
    'w_cont': 'w_cont', 'w_mom': 'w_mom', 'w_energy': 'w_energy',
    'wc_int': 'wc_int',
    'src_hidden': 'src_hidden', 'src_depth': 'src_depth', 'src_lr': 'src_lr',
    'src_pretrain_steps': 'src_pretrain_steps', 'src_frames': 'src_frames',
    'w_src_sup': 'w_src_sup', 'w_cons': 'w_cons',
}


# =====================================================================
# 二、消融档定义
# =====================================================================
# 每个配置 = (档名, 中文名, 相对上一档的新增因素说明, 附加命令行参数)
# 参数里的 '$xxx' 会被替换成 PRESETS 里同名的值（单一来源，改数只需改预设）。
ABLATION = [
    ('A0', '纯数据基线', '—（标准 MGN，欧拉积分）', []),

    ('A1', '+逐点物理约束(MSE)', '逐点强形式连续性/动量/能量残差，标准 MSE',
     ['--physics', '--phys_form', 'pointwise',
      '--phys_robust', 'none',
      '--w_cont', '$w_cont', '--w_mom', '$w_mom', '--w_energy', '$w_energy',
      '--phys_warmup', '$phys_warmup']),

    ('A2', '+鲁棒归约(Huber)', '把 A1 的标准 MSE 换成 Huber（抑制喷口区数值坏点）',
     ['--physics', '--phys_form', 'pointwise',
      '--phys_robust', 'huber', '--huber_k', '$huber_k',
      '--trim_ratio', '$trim_ratio',
      '--w_cont', '$w_cont', '--w_mom', '$w_mom', '--w_energy', '$w_energy',
      '--phys_warmup', '$phys_warmup']),

    ('A3', '+积分守恒(控制体)', '改用 median-dual 控制体积分形式（Green-Gauss）',
     ['--phys_form', 'integral', '--wc_int', '$wc_int',
      '--phys_robust', 'huber', '--huber_k', '$huber_k',
      '--trim_ratio', '$trim_ratio',
      '--phys_warmup', '$phys_warmup']),

    ('A4', '+源项监督', '可学习源项 S_θ，监督目标 = 真值积分能量残差',
     ['--phys_form', 'integral', '--wc_int', '$wc_int',
      '--phys_robust', 'huber', '--huber_k', '$huber_k',
      '--trim_ratio', '$trim_ratio',
      '--phys_warmup', '$phys_warmup',
      '--source_term', '--w_src_sup', '$w_src_sup', '--w_src_cons', '0.0',
      '--src_hidden', '$src_hidden', '--src_depth', '$src_depth',
      '--src_lr', '$src_lr',
      '--src_pretrain_steps', '$src_pretrain_steps',
      '--src_pretrain_frames', '$src_frames',
      '--src_stats_frames', '$src_frames']),

    ('A5', '+源项一致性', 'IntegralEnergy(预测态) ≈ S_θ(预测态)，守恒压向源项而非 0',
     ['--phys_form', 'integral', '--wc_int', '$wc_int',
      '--phys_robust', 'huber', '--huber_k', '$huber_k',
      '--trim_ratio', '$trim_ratio',
      '--phys_warmup', '$phys_warmup',
      '--source_term', '--w_src_sup', '$w_src_sup', '--w_src_cons', '$w_cons',
      '--src_hidden', '$src_hidden', '--src_depth', '$src_depth',
      '--src_lr', '$src_lr',
      '--src_pretrain_steps', '$src_pretrain_steps',
      '--src_pretrain_frames', '$src_frames',
      '--src_stats_frames', '$src_frames']),

    ('A6', '+AB2 二阶积分', '二阶 Adams-Bashforth + 与自洽的中心差分训练目标',
     ['--phys_form', 'integral', '--wc_int', '$wc_int',
      '--phys_robust', 'huber', '--huber_k', '$huber_k',
      '--trim_ratio', '$trim_ratio',
      '--phys_warmup', '$phys_warmup',
      '--source_term', '--w_src_sup', '$w_src_sup', '--w_src_cons', '$w_cons',
      '--src_hidden', '$src_hidden', '--src_depth', '$src_depth',
      '--src_lr', '$src_lr',
      '--src_pretrain_steps', '$src_pretrain_steps',
      '--src_pretrain_frames', '$src_frames',
      '--src_stats_frames', '$src_frames',
      '--integrator', 'ab2', '--ab2_target', 'centered']),
]

# summary.csv / summary.md 中展示的指标（顺序即表格列顺序）
METRIC_KEYS = [
    ('one_rmse_v_mean', '单步 RMSE_v (m/s)', '{:.4f}'),
    ('one_rmse_T_mean', '单步 RMSE_T (K)', '{:.3f}'),
    ('one_relL2_T_mean', '单步 relL2_T', '{:.3e}'),
    ('roll_rmse_v@stepN', 'N步 RMSE_v (m/s)', '{:.4f}'),
    ('roll_rmse_T@stepN', 'N步 RMSE_T (K)', '{:.3f}'),
    ('roll_relL2_T@stepN', 'N步 relL2_T', '{:.3e}'),
    ('roll_rmse_v_mean', 'rollout均值 RMSE_v', '{:.4f}'),
    ('roll_rmse_T_mean', 'rollout均值 RMSE_T', '{:.3f}'),
    ('cint_ratio', '守恒残差比(预测/真值)', '{:.3f}'),
    # 源项 R² 是**逐点**口径（所有帧所有点摊平算，见 evaluate_kiln.py 第 4 节）：
    # 零膨胀（约半数节点 S 精确为 0）+ 重尾 → 负值是数据口径陷阱的体现，不是训练失败。
    # 论文报的是**气候态**口径 R²≈0.9074（逐点沿时间求均值后比较），两者不可混用。
    ('source_r2', '源项 R²(逐点)', '{:.4f}'),
]


# =====================================================================
# 三、参数解析与命令拼装
# =====================================================================
def _fmt(v, fmt):
    if v is None:
        return '—'
    try:
        return fmt.format(float(v))
    except Exception:
        return str(v)


def _override(extra, flag, value):
    """把 extra 里 --flag 的值替换为 value（不存在则追加）。"""
    extra = list(extra)
    if flag in extra:
        i = extra.index(flag)
        if i + 1 < len(extra):
            extra[i + 1] = str(value)
        else:
            extra.append(str(value))
    else:
        extra += [flag, str(value)]
    return extra


def resolve_preset(preset_name, args):
    """预设 + 命令行覆盖 → 生效的超参数字典。"""
    if preset_name not in PRESETS:
        raise SystemExit(f'未知预设 --preset {preset_name}；'
                         f'可选 {", ".join(PRESETS)}')
    cfg = dict(PRESETS[preset_name])
    for key, argname in _PRESET_OVERRIDES.items():
        v = getattr(args, argname, None)
        if v is not None:
            cfg[key] = v
    if args.seeds:
        cfg['seeds'] = [int(s) for s in args.seeds.split(',') if s.strip()]
    return cfg


def resolve_extra(extra_raw, cfg, args):
    """把档位定义里的 '$token' 换成生效超参数值，再叠命令行覆盖。"""
    out = []
    for tok in extra_raw:
        if isinstance(tok, str) and tok.startswith('$'):
            key = tok[1:]
            if key not in cfg:
                raise SystemExit(f'❌ 档位定义引用了未知参数 {tok}'
                                 f'（PRESETS 里没有 {key}）')
            v = cfg[key]
            out.append(f'{v:g}' if isinstance(v, float) else str(v))
        else:
            out.append(tok)
    # 兼容旧的逐项覆盖（只作用于真的带这个 flag 的档）
    if args.src_pretrain_steps is not None and '--source_term' in out:
        out = _override(out, '--src_pretrain_steps', args.src_pretrain_steps)
    if args.src_pretrain_frames is not None and '--source_term' in out:
        out = _override(out, '--src_pretrain_frames', args.src_pretrain_frames)
        out = _override(out, '--src_stats_frames', args.src_pretrain_frames)
    if args.w_src_cons is not None and '--source_term' in out:
        out = _override(out, '--w_src_cons', args.w_src_cons)
    if args.wc_int is not None and '--wc_int' in out:
        out = _override(out, '--wc_int', args.wc_int)
    return out


def build_train_cmd(name, extra, cfg, args, out_dir, seed, suffix):
    ckpt_dir = os.path.join(out_dir, f'{name}{suffix}')
    cmd = [sys.executable, os.path.join(PROJECT_ROOT, 'train_kiln_full.py'),
           '--dataset', args.dataset,
           '--batch', str(cfg['batch']),
           '--epochs', str(cfg['epochs']),
           '--lr', str(cfg['lr']),
           '--noise', str(cfg['noise']),
           '--patience', str(cfg['patience']),
           '--eval_every', str(cfg['eval_every']),
           '--seed', str(seed),
           '--ckpt', os.path.join(ckpt_dir, 'ckpt.pth'),
           '--best_ckpt', os.path.join(ckpt_dir, 'best.pth'),
           '--phys_log', os.path.join(ckpt_dir, 'phys_log.csv')]
    cmd += list(extra)
    cmd += list(args.extra_args)      # --extra 透传（放最后，可覆盖前面的同名项）
    return cmd


def build_eval_cmd(name, cfg, args, out_dir, split, suffix):
    ckpt = os.path.join(out_dir, f'{name}{suffix}', 'best.pth')
    out = os.path.join(out_dir, f'{name}{suffix}', f'metrics_{split}.json')
    return [sys.executable, os.path.join(PROJECT_ROOT, 'evaluate_kiln.py'),
            '--ckpt', ckpt,
            '--dataset', args.dataset,
            '--split', split,
            '--rollout_steps', str(cfg['rollout_steps']),
            '--tag', f'{name}{suffix}',
            '--out', out,
            '--source_r2']


def run(cmd, log_path, echo=True):
    """执行命令并把 stdout/stderr 同时写日志（HPC 上便于事后排查）。"""
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    t0 = time.time()
    with open(log_path, 'a', encoding='utf-8') as lf:
        lf.write('\n' + '=' * 78 + '\n$ ' + ' '.join(cmd) + '\n' + '=' * 78 + '\n')
        lf.flush()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, bufsize=1,
                                universal_newlines=True)
        for line in proc.stdout:
            lf.write(line)
            if echo:
                sys.stdout.write(line)
        proc.wait()
    return proc.returncode, time.time() - t0


# =====================================================================
# 四、结果收集与汇总（多 seed 感知）
# =====================================================================
def collect_runs(out_dir, name, splits):
    """扫描某档的所有 seed 目录，返回 [{seed, suffix, metrics:{split:{...}}}]。

    · 兼容两种命名：`A0`（单 seed）与 `A0_s42`（多 seed）
    · 只有在**所有** request 的划分都有指标 JSON 时才收录该 run
    """
    runs = []
    cand = [(None, name)]
    for d in sorted(glob.glob(os.path.join(out_dir, name + '_s*'))):
        m = re.search(r'_s(\d+)$', os.path.basename(d))
        if m and os.path.isdir(d):
            cand.append((int(m.group(1)), os.path.basename(d)))
    for seed, dirname in cand:
        d = os.path.join(out_dir, dirname)
        metrics, ok = {}, True
        for sp in splits:
            p = os.path.join(d, f'metrics_{sp}.json')
            if os.path.isfile(p):
                try:
                    with open(p, 'r', encoding='utf-8') as f:
                        metrics[sp] = json.load(f)
                except Exception as e:
                    print(f'  ⚠ 读取 {p} 失败: {e}')
                    ok = False
            else:
                ok = False
        if ok and metrics:
            runs.append({'seed': seed, 'dir': dirname, 'metrics': metrics})
    return runs


def aggregate(runs, splits):
    """多 seed → 每个指标的 mean / std（stdlib 实现，不依赖 numpy）。"""
    agg = {}
    for sp in splits:
        ms = [r['metrics'][sp] for r in runs if sp in r['metrics']]
        if not ms:
            continue
        keys = set()
        for m in ms:
            keys |= set(m.keys())
        out = {}
        for k in sorted(keys):
            vals = [float(m[k]) for m in ms
                    if isinstance(m.get(k), (int, float))
                    and not isinstance(m.get(k), bool)]
            if not vals:
                continue
            out[k] = statistics.mean(vals)
            out[k + '_std'] = (statistics.stdev(vals) if len(vals) > 1 else 0.0)
            out[k + '_n'] = len(vals)
        agg[sp] = out
    return agg


def cell(agg_sp, key, fmt, multi):
    """表格单元：单 seed 显示数值；多 seed 显示 mean±std。"""
    if not agg_sp or agg_sp.get(key) is None:
        return '—'
    mean = agg_sp[key]
    if not multi:
        return _fmt(mean, fmt)
    s = agg_sp.get(key + '_std')
    return _fmt(mean, fmt) + (f' ± {s:.3g}' if s is not None else '')


def _arm_to_json(a):
    """arm（含 runs）→ 可 JSON 序列化的字典（Python 3.8 兼容写法）。"""
    d = {k: v for k, v in a.items() if k != 'runs'}
    d['runs'] = [{'seed': r['seed'], 'dir': r['dir'],
                  'train_cmd': r['train_cmd'], 'metrics': r['metrics']}
                 for r in a['runs']]
    return d


def dump_run_config(d, cfg, preset_name, args, seed, train_cmd):
    """把该 (档, seed) **实际生效**的超参数落到目录里。

    为什么必须有这个文件：`--summary_only` 时命令行上的 `--preset` 可能与真正
    训练时用的不一样（例如训练用 dev、汇总时忘了带 `--preset dev`），
    若直接把命令行参数写进论文 Methods 表就会**写错超参数**。
    有了 run_config.json，汇总时以"实际跑过的那份配置"为准。
    """
    os.makedirs(d, exist_ok=True)
    payload = {'preset': preset_name, 'config': cfg, 'seed': seed,
               'dataset': args.dataset,
               'eval_splits': args.eval_splits,
               'rollout_steps': cfg.get('rollout_steps'),
               'out_dir': args.out_dir,
               'train_cmd': ' '.join(train_cmd)}
    with open(os.path.join(d, 'run_config.json'), 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def recover_run_config(arms, cli_cfg, args):
    """从各 run 目录的 run_config.json 恢复**实际用过**的超参数与预设。"""
    found = {}
    for a in arms:
        for r in a['runs']:
            p = os.path.join(args.out_dir, r['dir'], 'run_config.json')
            if not os.path.isfile(p):
                continue
            try:
                with open(p, 'r', encoding='utf-8') as f:
                    j = json.load(f)
            except Exception:
                continue
            # seed 是每个 run 的固有差异，多 seed 汇总时必然不同，不计入"超参数组"
            jc = {k: v for k, v in j.get('config', {}).items() if k != 'seeds'}
            key = json.dumps(jc, sort_keys=True)
            found.setdefault(key, []).append((r['dir'], j))
    if not found:
        if not args.no_summary:
            print('⚠ 未找到 run_config.json（旧产物或 dry-run），'
                  '汇总按命令行 --preset 的超参数记录')
        return cli_cfg, None
    if len(found) > 1:
        print(f'⚠ 发现 {len(found)} 组不同的超参数，可能混了多次不同设置的运行：')
        for _, v in found.items():
            print('   · ' + ', '.join(d for d, _ in v))
        print('   → 报告采用出现次数最多的那一组（请自行确认是否该混在一起）')
    best_key = max(found, key=lambda k: len(found[k]))
    pairs = found[best_key]          # [(dirname, json_dict), ...]
    j0 = pairs[0][1]
    cfg = j0.get('config') or cli_cfg
    return cfg, j0.get('preset')


def write_summary(arms, cfg, args, out_dir, preset_name):
    """生成 summary.md / summary.csv / summary.json。"""
    splits = args.eval_splits
    multi = any(len(a['runs']) > 1 for a in arms)

    # ---- JSON（完整，含每档每 seed 的命令行 + 生效超参数）----
    payload = {'preset': preset_name, 'config': cfg,
               'dataset': args.dataset,
               'eval_splits': splits,
               'rollout_steps': cfg['rollout_steps'],
               'seeds': cfg['seeds'],
               'ablation': [_arm_to_json(a) for a in arms]}
    with open(os.path.join(out_dir, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    # ---- CSV（逐档逐指标，含 std 列）----
    header = ['档', '名称', '新增因素', 'seeds']
    for sp in splits:
        for key, lbl, _ in METRIC_KEYS:
            header += [f'{lbl}[{sp}]', f'{lbl}[{sp}]_std']
    with open(os.path.join(out_dir, 'summary.csv'), 'w', newline='',
              encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(header)
        for a in arms:
            line = [a['name'], a['title'], a['delta'],
                    ','.join(str(r['seed']) if r['seed'] is not None else '—'
                             for r in a['runs'])]
            for sp in splits:
                m = a['agg'].get(sp, {})
                for key, _, _ in METRIC_KEYS:
                    line.append('' if m.get(key) is None
                                else f'{float(m[key]):.6g}')
                    line.append('' if m.get(key + '_std') is None
                                else f'{float(m[key + "_std"]):.6g}')
            w.writerow(line)

    # ---- Markdown（论文初稿表格）----
    # seeds 一栏用**实际存在的 run 的 seed 并集**，而不是配置里的声明值
    # （HPC 数组任务每任务只带一个 seed，配置里写的会是单个值）
    used_seeds = sorted({r['seed'] for a in arms for r in a['runs']
                         if r['seed'] is not None})
    L = ['# 消融实验结果', '',
         f'- 预设：`{preset_name}`；数据集：`{_rel_dataset(args.dataset)}`',
         f'- epoch：{cfg["epochs"]}，batch：{cfg["batch"]}，lr：{cfg["lr"]}，'
         f'noise：{cfg["noise"]}，patience：{cfg["patience"]}，'
         f'eval_every：{cfg["eval_every"]}',
         f'- seeds：{used_seeds or cfg["seeds"]}'
         + ('（表格中为 mean ± std）' if multi else '（单 seed）'),
         f'- 评估划分：{", ".join(splits)}；rollout 步数：{cfg["rollout_steps"]}',
         '- 指标口径见 `evaluate_kiln.py` 头部说明；'
         '`守恒残差比` ≈ 1 表示与 CFD 真值同水平',
         '- **源项 R² 为逐点口径**（所有帧所有点摊平计算）：源项约半数节点'
         '精确为 0 + 重尾，逐点 R² 为负是数据口径陷阱，**不代表训练失败**。'
         '论文报的是**气候态**口径 R² ≈ 0.9074（逐节点沿时间求均值后比较），'
         '两者不可混用。',
         '']
    cols = [lbl for _, lbl, _ in METRIC_KEYS[:6] + METRIC_KEYS[8:]]
    pick = METRIC_KEYS[:6] + METRIC_KEYS[8:]
    for sp in splits:
        L += [f'## 划分：{sp}', '',
              '| 档 | 名称 | 新增因素 | ' + ' | '.join(cols) + ' |',
              '|---|---|---|' + '---|' * len(cols)]
        for a in arms:
            m = a['agg'].get(sp, {})
            cells = [a['name'], a['title'], a['delta']]
            for key, _, fmt in pick:
                cells.append(cell(m, key, fmt, multi))
            L.append('| ' + ' | '.join(cells) + ' |')
        L.append('')

        # 相对 A0 基线的改善幅度（多 seed 时按均值比较）
        base = arms[0]['agg'].get(sp, {}) if arms else {}
        if base:
            L += ['**相对 A0 基线的改善**（负号 = 误差更小，即更好）', '',
                  '| 档 | Δ单步 RMSE_T | ΔN步 RMSE_T | Δ守恒残差比 | Δ源项 R² |',
                  '|---|---|---|---|---|']

            def _d(m, k, lower_is_better=True):
                a_, b_ = m.get(k), base.get(k)
                if a_ is None or b_ is None or float(b_) == 0:
                    return '—'
                rel = 100 * (float(a_) - float(b_)) / abs(float(b_))
                return f'{rel:+.2f}%'
            for a in arms[1:]:
                m = a['agg'].get(sp, {})
                L.append(f"| {a['name']} | {_d(m, 'one_rmse_T_mean')} | "
                         f"{_d(m, 'roll_rmse_T@stepN')} | "
                         f"{_d(m, 'cint_ratio')} | {_d(m, 'source_r2')} |")
            L.append('')

    # ---- 生效超参数（论文 Methods 直接抄）----
    L += ['## 生效超参数（论文 Methods）', '', '| 参数 | 值 |', '|---|---|']
    for k in sorted(cfg):
        if k == 'seeds':
            # 与文件头部同口径：HPC 数组任务每 run 只带一个 seed，
            # 直接写 cfg['seeds'] 会写成单值，抄进论文 Methods 就是错的
            seeds_shown = used_seeds or cfg[k]
            L.append(f'| {k} | {", ".join(str(s) for s in seeds_shown)} |')
        else:
            L.append(f'| {k} | {cfg[k]} |')
    L.append('')

    # ---- 复现命令 ----
    L += ['## 各档完整命令（可复现）', '', '```bash']
    for a in arms:
        for r in a['runs']:
            L.append(f"# {a['name']}  {a['title']}  seed={r['seed']}")
            L.append(' '.join(r['train_cmd']))
    L.append('```')
    with open(os.path.join(out_dir, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')

    print(f'\n汇总已写入: {os.path.join(out_dir, "summary.md")}')
    print(f'           {os.path.join(out_dir, "summary.csv")}')
    print(f'           {os.path.join(out_dir, "summary.json")}')


def warn_on_hardware(cfg):
    """formal 档 + 小显存 → 明确提醒（避免本地 2060 直接 OOM）。"""
    if shutil.which('nvidia-smi') is None:
        return
    try:
        out = subprocess.run(
            ['nvidia-smi', '--query-gpu=name,memory.total',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=10).stdout.strip()
        if not out:
            return
        first = out.splitlines()[0]
        name, mem = [s.strip() for s in first.split(',')[:2]]
        mem_gb = float(mem) / 1024.0
        if cfg['batch'] > 4 and mem_gb < 12:
            print(f'⚠ 检测到 {name}（{mem_gb:.1f} GB 显存），但 batch={cfg["batch"]}。'
                  f'\n  本地请用 --preset dev（batch=4），'
                  f'formal 档留给 HPC 的 V100/A100。')
    except Exception:
        pass


# =====================================================================
# 五、主流程
# =====================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preset', choices=list(PRESETS), default='formal',
                    help='参数预设：formal=论文正式（V100），dev=本地冒烟')
    ap.add_argument('--dataset', default=os.path.join(PROJECT_ROOT, 'data', 'datapkls'))
    ap.add_argument('--out_dir', default=os.path.join(PROJECT_ROOT, 'result', 'ablation'))
    ap.add_argument('--only', default=None,
                    help='只跑指定档，逗号分隔，如 A0,A3,A4')
    ap.add_argument('--skip_done', action='store_true',
                    help='已完成（指标 JSON 存在）的 arm+seed 自动跳过，便于断点续跑')
    ap.add_argument('--dry_run', action='store_true', help='只打印命令，不执行')
    ap.add_argument('--summary_only', action='store_true',
                    help='不训练，只从已有 metrics_*.json 重新生成汇总表'
                         '（HPC 数组任务跑完后聚合用；扫目录，不在乎 seeds 参数）')
    ap.add_argument('--no_summary', action='store_true',
                    help='不写汇总文件（HPC 数组任务中每档单独跑时用，'
                         '避免用不完整的表覆盖）')
    ap.add_argument('--extra', default='',
                    help='透传到**每个**训练命令的额外参数（原样附加在最后），'
                         '如 --extra "--phys_min_degree 3"')
    ap.add_argument('--seed_dir', choices=['auto', 'on', 'off'], default='auto',
                    help='输出目录是否带 _s<seed> 后缀。auto=多 seed 或显式给 '
                         '--seeds 时带；on=总是带（HPC 数组任务用）；off=总不带')
    ap.add_argument('--eval_splits', default='valid,test',
                    help='评估划分，逗号分隔（默认同时报 valid 与 test）')
    # ---- 可被命令行覆盖的超参数（默认 None → 用预设值）----
    for key, argname in _PRESET_OVERRIDES.items():
        typ = int if key in ('epochs', 'batch', 'patience', 'eval_every',
                             'rollout_steps', 'phys_warmup', 'src_hidden',
                             'src_depth', 'src_pretrain_steps',
                             'src_frames') else float
        ap.add_argument(f'--{argname}', type=typ, default=None,
                        help=f'覆盖预设里的 {key}（默认取 --preset）')
    ap.add_argument('--seeds', default=None,
                    help='覆盖预设的 seed 列表，如 42,43,44')
    # ---- 单元级覆盖（向后兼容旧参数名）----
    ap.add_argument('--src_pretrain_frames', type=int, default=None,
                    help='覆盖源项预训练/统计量使用的帧数')
    ap.add_argument('--w_src_cons', type=float, default=None,
                    help='覆盖源项一致性权重（兼容旧名；等价于 --w_cons）')
    args = ap.parse_args()
    args.eval_splits = [s.strip() for s in args.eval_splits.split(',') if s.strip()]
    args.extra_args = args.extra.split() if args.extra else []

    cfg = resolve_preset(args.preset, args)
    n_seeds = len(cfg['seeds'])
    only = ({s.strip().upper() for s in args.only.split(',')} if args.only else None)
    configs = [c for c in ABLATION if (only is None or c[0] in only)]

    # ---------------- --summary_only：只做汇总 ----------------
    if args.summary_only:
        arms = []
        for name, title, delta, extra_raw in ABLATION:
            runs = collect_runs(args.out_dir, name, args.eval_splits)
            if not runs:
                print(f'  · {name} 无指标文件，跳过')
                continue
            for r in runs:
                r['train_cmd'] = build_train_cmd(
                    name, resolve_extra(extra_raw, cfg, args), cfg, args,
                    args.out_dir, r['seed'],
                    '' if r['dir'] == name else r['dir'][len(name):])
            arms.append({'name': name, 'title': title, 'delta': delta,
                         'runs': runs, 'agg': aggregate(runs, args.eval_splits)})
        if not arms:
            print(f'⚠ 在 {args.out_dir} 未找到任何 metrics_*.json')
            return
        os.makedirs(args.out_dir, exist_ok=True)
        # 以"实际跑过的配置"为准，避免用命令行的 preset 写错论文 Methods
        rep_cfg, rep_preset = recover_run_config(arms, cfg, args)
        write_summary(arms, rep_cfg, args, args.out_dir,
                      rep_preset or args.preset)
        shown = ', '.join(f'{a["name"]}({len(a["runs"])} seeds)' for a in arms)
        print('\n已汇总 {} 档：{}'.format(len(arms), shown))
        return

    if not configs:
        print(f'⚠ --only={args.only} 没有匹配的档位；可选 '
              f'{", ".join(c[0] for c in ABLATION)}')
        return

    os.makedirs(args.out_dir, exist_ok=True)

    print('=' * 78)
    print('消融实验矩阵')
    print('=' * 78)
    print(f'  预设       : {args.preset}')
    print(f'  数据集     : {args.dataset}')
    print(f'  epoch/batch: {cfg["epochs"]} / {cfg["batch"]}   '
          f'lr={cfg["lr"]}  noise={cfg["noise"]}  patience={cfg["patience"]}')
    print(f'  seeds      : {cfg["seeds"]}   （共 '
          f'{len(configs) * n_seeds} 个训练任务）')
    print(f'  评估划分   : {args.eval_splits}   rollout={cfg["rollout_steps"]} 步')
    print(f'  输出目录   : {args.out_dir}')
    print(f'  待跑档位   : {", ".join(c[0] for c in configs)}')
    print(f'  物理/源项  : warmup={cfg["phys_warmup"]}  huber_k={cfg["huber_k"]}  '
          f'wc_int={cfg["wc_int"]}  src={cfg["src_hidden"]}x{cfg["src_depth"]}  '
          f'pretrain={cfg["src_pretrain_steps"]}步/{cfg["src_frames"]}帧  '
          f'w_cons={cfg["w_cons"]}')
    print(f'  {"（dry run，只打印命令）" if args.dry_run else ""}')
    print('=' * 78)
    # dry run 也要检查：这正是"提交前发现自己配错了"的最佳时机
    warn_on_hardware(cfg)

    arms = []
    # 是否给输出目录加 _s<seed> 后缀（决定 HPC 数组任务能否并行写互不冲突）
    add_suffix = (args.seed_dir == 'on'
                  or (args.seed_dir == 'auto' and (n_seeds > 1 or bool(args.seeds))))

    for name, title, delta, extra_raw in configs:
        extra = resolve_extra(extra_raw, cfg, args)
        os.makedirs(os.path.join(args.out_dir, name), exist_ok=True)
        seed_cmds = {}
        print(f'\n{"-" * 78}\n[{name}] {title}  —— 新增: {delta}\n{"-" * 78}')

        for seed in cfg['seeds']:
            suffix = f'_s{seed}' if add_suffix else ''
            d = os.path.join(args.out_dir, f'{name}{suffix}')
            os.makedirs(d, exist_ok=True)
            train_cmd = build_train_cmd(name, extra, cfg, args, args.out_dir,
                                        seed, suffix)
            seed_cmds[f'{name}{suffix}'] = train_cmd
            print(f'  [seed={seed}] 目录 {name}{suffix}')
            print('    ' + ' '.join(train_cmd))

            if args.dry_run:
                for sp in args.eval_splits:
                    print('    ' + ' '.join(
                        build_eval_cmd(name, cfg, args, args.out_dir, sp, suffix)))
                continue

            # 落盘"实际生效的超参数"，供 --summary_only 还原（见 recover_run_config）
            dump_run_config(d, cfg, args.preset, args, seed, train_cmd)

            done = all(os.path.isfile(os.path.join(d, f'metrics_{sp}.json'))
                       for sp in args.eval_splits)
            if done and args.skip_done:
                print(f'    ⏭ 已完成，跳过（--skip_done）')
                continue
            rc, secs = run(train_cmd, os.path.join(d, 'train.log'))
            if rc != 0:
                print(f'    ❌ 训练失败（退出码 {rc}），详见 {d}/train.log')
                print('    已完成的 arm+seed 会保留，修好后用 --skip_done 续跑')
                break
            print(f'    ✅ 训练完成（{secs / 60:.1f} min）')
            for sp in args.eval_splits:
                ec = build_eval_cmd(name, cfg, args, args.out_dir, sp, suffix)
                rc2, secs2 = run(ec, os.path.join(d, f'eval_{sp}.log'))
                if rc2 != 0:
                    print(f'    ⚠ 评估失败（{sp}，退出码 {rc2}），'
                          f'详见 {d}/eval_{sp}.log')

        runs = collect_runs(args.out_dir, name, args.eval_splits)
        for r in runs:
            r['train_cmd'] = seed_cmds.get(r['dir'], [])
        arms.append({'name': name, 'title': title, 'delta': delta,
                     'runs': runs, 'agg': aggregate(runs, args.eval_splits)})

    if args.dry_run:
        print('\n（dry run 结束。去掉 --dry_run 即开始正式执行）')
        if not args.no_summary:
            write_summary(arms, cfg, args, args.out_dir, args.preset)
            print('已生成 dry-run 版汇总（指标为占位）。')
        return

    if args.no_summary:
        print('\n（--no_summary：已跳过汇总；全部档跑完后用 '
              '--summary_only 生成总表）')
    else:
        write_summary(arms, cfg, args, args.out_dir, args.preset)

    # ---- 终端速览表（有 test 就用 test）----
    sp = 'test' if 'test' in args.eval_splits else args.eval_splits[0]
    print('\n' + '=' * 78)
    print(f'速览（{sp} 划分）')
    print('=' * 78)
    print(f'{"档":<4}{"seeds":>7}{"单步RMSE_T":>14}{"N步RMSE_T":>14}'
          f'{"N步relL2_T":>14}{"守恒比":>12}{"源项R²":>11}')
    for a in arms:
        m = a['agg'].get(sp, {})
        ns = len(a['runs'])
        print(f'{a["name"]:<4}{ns:>7}'
              f'{cell(m, "one_rmse_T_mean", "{:.3f}", False):>14}'
              f'{cell(m, "roll_rmse_T@stepN", "{:.3f}", False):>14}'
              f'{cell(m, "roll_relL2_T@stepN", "{:.3e}", False):>14}'
              f'{cell(m, "cint_ratio", "{:.3f}", False):>12}'
              f'{cell(m, "source_r2", "{:.4f}", False):>11}')


if __name__ == '__main__':
    main()
