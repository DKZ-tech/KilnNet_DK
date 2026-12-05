#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
benchmark_speed.py —— 推理加速比基准（论文 "加速比" 那一栏的唯一数据来源）
============================================================================
回答一个问题：**训练好的代理模型，比 CFD 快多少倍？**

这件事必须用**同一口径**的两次测量来算，不能拍脑袋：

  分母（CFD 侧）: 跑一个物理时间步（Δt = 0.2 s）花多少墙钟秒？
  分子（模型侧）: 推进一步（含构建图 + 传到 GPU + 前向 + 积分）花多少墙钟秒？

  speedup = CFD 每步耗时 / 模型每步耗时

【CFD 侧耗时的三个来源（按优先级）】

  1. `--fluent_sec_per_step 217.6`        ← 最准：你自己计时/抄 Fluent 输出的数
  2. `--fluent_log <transcript.trn>` + `--fluent_steps N`
       解析 "Total Transcript Time: X Day Y Hour Z Minute W Second." ÷ N
       ⚠ 只在「该 transcript 覆盖的正好是一段纯求解」时成立；含建网格/后处理的
         transcript 会严重高估（本项目 20260825 那份覆盖了 5 天交互操作）。
  3. `--fluent_export_dir <逐帧导出目录>`  ← 零成本、可复现的一手估计
       逐帧导出文件（.h5 / .cgns）的**文件 mtime 间隔** ≈ 每个时间步的真实墙钟耗时
       （含"求解 + 导出 I/O + 写盘"）。本项目实测：516 个间隔，中位 217.6 s/步，
       p10 164.2 / p90 293.9 s。附带自动剔除跨会话(重启/隔夜)的异常间隔。

【模型侧测什么（两个口径都要报，论文里写清楚用哪个）】

  A. 纯前向延迟 forward_ms       : 输入固定、只测网络本体（batch=1，CUDA event 计时）
  B. 端到端单步 step_ms          : 自回归 rollout 的真实单步耗时，
                                   含 next(dataset) → transform → H2D → 前向 → 积分
                                   **这是与 CFD 对比时应使用的口径**（B 更保守、更真实）

【⚠ 对比公平性（必须写进论文 Limitations，别被审稿人抓）】

  · CFD 是**三维全窑**算例（157,428 个网格单元，7 个 MPI 进程），
    代理模型是**中心截面二维降维**（5,066 个单元中心节点）。
    二者自由度不同 —— 加速比里既含"模型快"，也含"降维省"。
    论文里应同时给出两个数字：
      (a) 与 CFD 端到端的整体加速比（工程价值）
      (b) 代理模型自身的实时因子（realtime factor = step_ms / 0.2 s，
          说明模型是否具备在线/实时可用性）
  · CFD 侧耗时**包含逐帧导出 I/O**（每帧 155 MB，共 75 GB），属上界估计；
    若你单独测过"纯求解、不导出"的每步耗时，用 --fluent_sec_per_step 覆盖。

【用法】

  # 本地（RTX 2060）快速自检
  python benchmark_speed.py --warmup 20 --reps 100

  # 正式（HPC V100），CFD 耗时从逐帧导出目录估计
  python benchmark_speed.py --ckpt result/ablation/A0/best.pth \
      --fluent_export_dir ~/fluent_case --warmup 50 --reps 300 --rollout_steps 100

  # 手工指定 CFD 每步耗时（最准）
  python benchmark_speed.py --fluent_sec_per_step 217.6

产物：result/benchmark/speed_<tag>.json + .md（含可直接粘进论文的成段文字）
"""

import argparse
import glob
import json
import os
import re
import statistics as st
import sys
import time

import numpy as np
import torch
import torch_geometric.transforms as T

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset.kiln import KilnRollout
from model.simulator import Simulator
from utils.integrator import get_integrator

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DT = 0.2          # 物理时间步（s），与数据集一致
DEFAULT_N_FRAMES = 517    # 本算例总帧数（= 5200 个 0.02s 内迭代）


# =====================================================================
# 工具
# =====================================================================
def pct(arr, q):
    return float(np.percentile(np.asarray(arr, dtype=np.float64), q))


def fmt_hms(sec):
    """秒 → 人话（用于论文/日志）。"""
    if sec is None:
        return '—'
    if sec < 1:
        return f'{sec * 1000:.1f} ms'
    if sec < 120:
        return f'{sec:.2f} s'
    if sec < 7200:
        return f'{sec / 60:.2f} min'
    if sec < 86400 * 3:
        return f'{sec / 3600:.2f} h'
    return f'{sec / 86400:.2f} d'


def stats_of(arr):
    """一组耗时 → 论文用统计量。"""
    a = [float(x) for x in arr]
    if not a:
        return None
    return {
        'n': len(a),
        'mean': float(np.mean(a)),
        'median': float(np.median(a)),
        'std': float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
        'min': float(np.min(a)),
        'max': float(np.max(a)),
        'p10': pct(a, 10),
        'p90': pct(a, 90),
        'p95': pct(a, 95),
    }


# =====================================================================
# CFD 侧：每时间步墙钟耗时
# =====================================================================
def fluent_from_export_dir(d, pattern='*.h5', verbose=True):
    """用逐帧导出文件的 mtime 间隔估计「每个物理时间步」的墙钟耗时。

    稳健做法：
      1. 从文件名尾部解析出物理时刻（最后一个浮点数），按时刻排序
      2. 求相邻时刻的差值，取**众数**作为名义步长 Δt_nom（自动识别 0.2s / 0.5s …）
      3. 只保留「时刻差 == Δt_nom 且 mtime 递增」的相邻对，算 mtime 差
      4. 返回中位数等统计量（中位数抗跨会话/重启造成的长间隔）
    """
    if not os.path.isdir(d):
        return {'error': f'目录不存在: {d}'}
    files = glob.glob(os.path.join(d, pattern))
    rec = []
    _EXTS = ('.h5', '.cgns', '.dat', '.trn', '.out', '.encas', '.cas')
    for p in files:
        stem = os.path.basename(p)
        # 反复剥掉已知扩展名（.dat.h5 这类双扩展要剥两次）
        changed = True
        while changed:
            changed = False
            for ext in _EXTS:
                if stem.lower().endswith(ext):
                    stem = stem[:-len(ext)]
                    changed = True
        # 只接受**以小数结尾**的名字（case1_trans-1-51.00）；
        # 排除 case1_trans-1.cas 这类"看似有数字但时刻是整数噪音"的文件
        m = re.search(r'(\d+\.\d+)$', stem)
        if not m:
            m = re.search(r'[-_](\d+)$', stem)   # 兜底：纯整数帧号 frame_50
        if not m:
            continue
        try:
            t = float(m.group(1))
        except ValueError:
            continue
        rec.append((t, os.path.getmtime(p), os.path.basename(p)))
    # 同一时刻可能有多份文件（重跑/覆盖）→ 只保留最早的一份
    dedup = {}
    for t, mt, name in rec:
        if t not in dedup or mt < dedup[t][0]:
            dedup[t] = (mt, name)
    rec = [(t, mt, nm) for t, (mt, nm) in dedup.items()]
    if len(rec) < 3:
        return {'error': f'在 {d} 只找到 {len(rec)} 个可解析时刻的文件'
                         f'（pattern={pattern}）'}

    rec.sort()
    # 名义步长 = 相邻时刻差的众数（按 1e-6 取整避免浮点抖动），必须为正
    diffs = [round(rec[i + 1][0] - rec[i][0], 6) for i in range(len(rec) - 1)]
    pos = [x for x in diffs if x > 0]
    dt_nom = st.mode(pos) if pos else None

    gaps, dropped = [], 0
    for i in range(len(rec) - 1):
        t1, m1, _ = rec[i]
        t2, m2, _ = rec[i + 1]
        if dt_nom is None or abs(round(t2 - t1, 6) - dt_nom) > 1e-6:
            dropped += 1
            continue
        g = m2 - m1
        if g <= 0:
            dropped += 1
            continue
        gaps.append(g)

    if not gaps:
        return {'error': '没有有效的相邻间隔（时间戳全部逆序或缺失）'}

    s = stats_of(gaps)
    out = {
        'source': 'export_mtime',
        'dir': os.path.abspath(d),
        'pattern': pattern,
        'n_files': len(rec),
        'dt_nominal': dt_nom,
        'n_gaps': len(gaps),
        'n_dropped': dropped,
        'sec_per_step': s['median'],
        'sec_per_step_mean': s['mean'],
        'sec_per_step_p10': s['p10'],
        'sec_per_step_p90': s['p90'],
        'sec_per_step_min': s['min'],
        'sec_per_step_max': s['max'],
        'span_seconds': rec[-1][1] - rec[0][1],
        't_first': rec[0][0], 't_last': rec[-1][0],
        'note': '含求解 + 逐帧导出 I/O（上界估计）',
    }
    if verbose:
        print(f'  [export_mtime] {out["n_files"]} 个文件，名义 Δt={dt_nom}s，'
              f'有效间隔 {len(gaps)} 个（丢弃 {dropped}）')
        print(f'  [export_mtime] 每步耗时: 中位 {s["median"]:.1f} s  '
              f'均值 {s["mean"]:.1f} s  p10 {s["p10"]:.1f}  p90 {s["p90"]:.1f}  '
              f'[{s["min"]:.1f}, {s["max"]:.1f}]')
        print(f'  [export_mtime] 全算例墙钟跨度 {fmt_hms(out["span_seconds"])}'
              f'（物理时长 {out["t_last"] - out["t_first"]:.1f} s）')
    return out


def fluent_from_log(path, steps=None, verbose=True):
    """解析 Fluent transcript 的 'Total Transcript Time: X Day Y Hour Z Minute W Second.'"""
    if not os.path.isfile(path):
        return {'error': f'文件不存在: {path}'}
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        txt = f.read()
    m = re.findall(r'Total\s+Transcript\s+Time:\s*(.*?)\.', txt, re.I)
    if not m:
        return {'error': '未找到 "Total Transcript Time" 行'}
    last = m[-1]
    units = {'day': 86400.0, 'hour': 3600.0, 'minute': 60.0, 'second': 1.0}
    total = 0.0
    for mm in re.finditer(r'(\d+)\s*(Day|Hour|Minute|Second)', last, re.I):
        total += float(mm.group(1)) * units[mm.group(2).lower()]
    out = {'source': 'transcript_total', 'log': os.path.abspath(path),
           'total_seconds': total, 'total_hms': fmt_hms(total),
           'raw': last.strip()}
    if steps:
        out['n_steps'] = steps
        out['sec_per_step'] = total / float(steps)
        if verbose:
            print(f'  [transcript] 总时长 {out["total_hms"]} ÷ {steps} 步 '
                  f'= {out["sec_per_step"]:.2f} s/步')
    elif verbose:
        print(f'  [transcript] 总时长 {out["total_hms"]}；'
              f'未提供 --fluent_steps，无法折算每步')
    return out


# =====================================================================
# 模型侧
# =====================================================================
def load_simulator(ckpt, device):
    sim = Simulator(message_passing_num=15, node_input_size=12,
                    edge_input_size=3, device=device)
    sim.load_checkpoint(ckpt)
    sim.eval()
    return sim


def make_first_graph(dataset_dir, split):
    """取该划分的第 0 帧图（与训练/评估同一条数据通路）。"""
    ds = KilnRollout(dataset_dir=dataset_dir, split=split)
    g = next(iter(ds))
    transformer = T.Compose([T.Cartesian(norm=False), T.Distance(norm=False)])
    return transformer(g)


@torch.no_grad()
def bench_forward(sim, graph, device, warmup, reps, verbose=True):
    """A 口径：固定输入的纯前向延迟（batch=1）。

    注意 Simulator.forward 在 eval 分支里会**原地覆盖 graph.x**
    （换成 12 维归一化特征），所以每次迭代前必须从克隆恢复原始 x，
    否则第 2 次调用拿到的输入就错了。
    """
    g = graph.to(device)
    x0 = g.x.clone()
    use_cuda = (device.type == 'cuda')

    if use_cuda:
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)

    def _one():
        g.x = x0.clone()          # 恢复输入（不计时）
        if use_cuda:
            ev0.record()
        sim(g, velocity_sequence_noise=None)
        if use_cuda:
            ev1.record()

    for _ in range(max(0, warmup)):
        _one()
    if use_cuda:
        torch.cuda.synchronize()

    wall, gpu = [], []
    for _ in range(reps):
        if use_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _one()
        if use_cuda:
            torch.cuda.synchronize()
            # elapsed_time 返回毫秒 → 统一换算成秒，避免与其他统计量单位混淆
            gpu.append(ev0.elapsed_time(ev1) / 1e3)
        wall.append(time.perf_counter() - t0)

    res = {'wall_seconds': stats_of(wall)}
    if gpu:
        res['gpu_seconds'] = stats_of(gpu)
    if verbose:
        w = res['wall_seconds']
        print(f'  [A 纯前向] wall 中位 {w["median"] * 1e3:.3f} ms  '
              f'均值 {w["mean"] * 1e3:.3f}  p95 {w["p95"] * 1e3:.3f} ms  '
              f'(n={w["n"]})')
        if gpu:
            gg = res['gpu_seconds']
            print(f'  [A 纯前向] GPU 中位 {gg["median"] * 1e3:.3f} ms '
                  f'（host 侧额外开销 ≈ '
                  f'{(w["median"] - gg["median"]) * 1e3:.3f} ms/步）')
    return res


@torch.no_grad()
def bench_rollout(sim, dataset_dir, split, device, steps, integrator_name='euler',
                  verbose=True):
    """B 口径：端到端自回归单步耗时（与 CFD 对比时应使用这个数）。

    完整复刻真实的在线推理通路，不含任何"省掉"的环节：
      next(dataset) → transform → .to(device) → 前向 → 时间积分 → 回写状态
    """
    ds = KilnRollout(dataset_dir=dataset_dir, split=split)
    it = iter(ds)
    transformer = T.Compose([T.Cartesian(norm=False), T.Distance(norm=False)])
    integ = get_integrator(integrator_name)

    # 预热 5 步（分配显存、编译 kernel），不计入
    # 注意：sim() 在 eval 分支会原地改写 g.x，故每步都用新图、只取输出丢弃
    for _ in range(min(5, steps)):
        gw = transformer(next(it)).to(device)
        sim(gw, velocity_sequence_noise=None)
    if device.type == 'cuda':
        torch.cuda.synchronize()

    pred_v = pred_T = delta_prev = None
    n = 0
    t0 = time.perf_counter()
    for _ in range(steps):
        try:
            g = next(it)
        except StopIteration:
            break
        g = transformer(g).to(device)
        if pred_v is not None:
            g.x[:, 1:3] = pred_v
            g.x[:, 3:4] = pred_T
        cur_v, cur_T = g.x[:, 1:3].clone(), g.x[:, 3:4].clone()
        raw_v, raw_T = sim(g, velocity_sequence_noise=None)
        delta = torch.cat([raw_v - cur_v, raw_T - cur_T], dim=1)
        delta_app = integ.advance(delta, delta_prev)
        pred_v = cur_v + delta_app[:, 0:2]
        pred_T = cur_T + delta_app[:, 2:3]
        delta_prev = delta_app.detach()
        n += 1
    if device.type == 'cuda':
        torch.cuda.synchronize()
    total = time.perf_counter() - t0

    out = {'steps': n, 'total_seconds': total,
           'sec_per_step': total / max(n, 1),
           'integrator': integ.name}
    if verbose:
        print(f'  [B 端到端] {n} 步共 {fmt_hms(total)} → '
              f'{out["sec_per_step"] * 1e3:.3f} ms/步（含建图+传输+积分）')
    return out


def model_info(sim, device, dataset_dir, split):
    n_param = sum(p.numel() for p in sim.parameters())
    info = {
        'params': int(n_param),
        'params_note': f'{n_param / 1e6:.2f} M（主干；源项小网络另计）',
        'torch': torch.__version__,
        'device': str(device),
    }
    try:
        import torch_geometric
        info['torch_geometric'] = torch_geometric.__version__
    except Exception:
        pass
    if device.type == 'cuda':
        info['gpu'] = torch.cuda.get_device_name(device)
        info['gpu_mem_total_gb'] = round(
            torch.cuda.get_device_properties(device).total_memory / 1024 ** 3, 2)
        info['gpu_mem_peak_gb'] = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3)
        info['cudnn'] = torch.backends.cudnn.version()
        info['cuda'] = torch.version.cuda
    import h5py
    with h5py.File(os.path.join(dataset_dir, split + '.h5'), 'r') as f:
        info['n_nodes'] = int(f['velocity'].shape[1])
        info['n_edges'] = int(f['edge_index'].shape[1])
        info['n_frames_split'] = int(f['velocity'].shape[0])
    return info


# =====================================================================
# 汇总
# =====================================================================
def build_report(args, model, cfd, device_info):
    """按统一口径算出所有论文要用的数字。

    单位约定：**本函数内部一律用秒**，只在写报告/打印时换算成 ms。
    """
    step_s = model['rollout']['sec_per_step']
    fwd_s = model['forward']['wall_seconds']['median']
    dt = args.dt
    n_frames = args.n_frames

    rep = {'model': model, 'cfd': cfd, 'device': device_info,
           'dt': dt, 'n_frames': n_frames,
           'caveats': [
               'CFD 为三维全窑算例（157,428 单元 / 7 MPI 进程），'
               '代理模型为中心截面二维降维（5,066 单元中心节点）；'
               '加速比同时包含"模型快"与"降维省"两部分贡献。',
               'CFD 侧耗时含逐帧导出 I/O（每帧约 155 MB），属上界估计。',
               '模型侧主口径为**端到端单步**（含建图/传输），'
               '纯前向延迟更低，不应单独引用以免高估。',
               'GPU 型号不同（本地 RTX 2060 / HPC V100）结果差异明显，'
               '论文需注明测试硬件。',
           ]}

    rep['forward_ms_median'] = fwd_s * 1e3
    rep['forward_steps_per_sec'] = 1.0 / fwd_s if fwd_s > 0 else None
    rep['step_ms'] = step_s * 1e3
    rep['steps_per_sec'] = 1.0 / step_s if step_s > 0 else None
    rep['model_realtime_factor'] = step_s / dt
    rep['model_faster_than_realtime'] = bool(step_s < dt)
    rep['time_full_sequence_model_s'] = step_s * n_frames
    rep['time_full_sequence_model_hms'] = fmt_hms(step_s * n_frames)

    sec_per_step_cfd = cfd.get('sec_per_step') if isinstance(cfd, dict) else None
    if sec_per_step_cfd:
        rep['sec_per_step_cfd'] = sec_per_step_cfd
        rep['speedup_per_step'] = sec_per_step_cfd / step_s
        rep['cfd_realtime_factor'] = sec_per_step_cfd / dt
        rep['cfd_faster_than_realtime'] = bool(sec_per_step_cfd < dt)
        if cfd.get('span_seconds'):
            rep['time_full_sequence_cfd_s'] = cfd['span_seconds']
        elif cfd.get('total_seconds'):
            rep['time_full_sequence_cfd_s'] = cfd['total_seconds']
        else:
            rep['time_full_sequence_cfd_s'] = sec_per_step_cfd * n_frames
        rep['time_full_sequence_cfd_hms'] = fmt_hms(rep['time_full_sequence_cfd_s'])
        rep['speedup_total'] = rep['time_full_sequence_cfd_s'] / (step_s * n_frames)
    return rep


def write_markdown(rep, path):
    model, cfd = rep['model'], rep['cfd']
    d = rep['device']
    L = []
    L += ['# 推理加速比基准（benchmark_speed.py 自动生成）', '']
    L += ['## 1. 测试环境', '',
          '| 项 | 值 |', '|---|---|',
          f'| 代理模型参数 | {d.get("params_note", "—")} |',
          f'| 计算设备 | {d.get("device", "—")}'
          + (f'（{d.get("gpu")}，显存 {d.get("gpu_mem_total_gb")} GB，'
             f'峰值分配 {d.get("gpu_mem_peak_gb")} GB）' if d.get('gpu') else '') + ' |',
          f'| PyTorch / PyG | {d.get("torch", "—")} / {d.get("torch_geometric", "—")} |',
          f'| 节点数 / 边数 | {d.get("n_nodes", "—")} / {d.get("n_edges", "—")} |',
          f'| 物理时间步 Δt | {rep["dt"]} s |',
          f'| 序列长度 | {rep["n_frames"]} 帧 |', '']

    L += ['## 2. 模型侧（本机实测）', '',
          '| 口径 | 中位耗时 | 均值 | p95 | 吞吐 |',
          '|---|---|---|---|---|']
    fw = model['forward']['wall_seconds']
    L.append(f'| A. 纯前向延迟（batch=1，不含建图/传输） | '
             f'{fw["median"] * 1e3:.3f} ms | {fw["mean"] * 1e3:.3f} ms | '
             f'{fw["p95"] * 1e3:.3f} ms | {1 / fw["median"]:.1f} 步/s |')
    if 'gpu_seconds' in model['forward']:
        gg = model['forward']['gpu_seconds']
        L.append(f'| A′. 其中 GPU 执行时间（CUDA event） | '
                 f'{gg["median"] * 1e3:.3f} ms | '
                 f'{gg["mean"] * 1e3:.3f} ms | {gg["p95"] * 1e3:.3f} ms | — |')
    ro = model['rollout']
    L.append(f'| **B. 端到端单步（建图+H2D+前向+积分）** | '
             f'**{ro["sec_per_step"] * 1e3:.3f} ms** | '
             f'（{ro["steps"]} 步共 {fmt_hms(ro["total_seconds"])}） | — | '
             f'**{1 / ro["sec_per_step"]:.1f} 步/s** |')
    L.append('')
    L.append(f'- 实时余量：单步 {rep["step_ms"]:.2f} ms vs 物理步长 '
             f'{rep["dt"] * 1000:.0f} ms → realtime factor = '
             f'**{rep["model_realtime_factor"]:.3f}**'
             + ('（快于实时）' if rep['model_faster_than_realtime'] else '（慢于实时）'))
    L.append(f'- 推完 {rep["n_frames"]} 帧整条序列：**{rep["time_full_sequence_model_hms"]}**')
    L.append('')

    L += ['## 3. CFD 侧', '',
          f'- 数据来源：`{cfd.get("source", "—")}`'
          + (f'（{cfd.get("dir") or cfd.get("log") or ""}）' if (cfd.get('dir') or cfd.get('log')) else ''),
          f'- 原始信息：{cfd.get("raw") or cfd.get("note") or "—"}', '']
    if cfd.get('sec_per_step'):
        L += ['| 每时间步耗时统计 | 值 |', '|---|---|',
              f'| 中位 | **{cfd["sec_per_step"]:.1f} s** |',
              f'| 均值 | {cfd.get("sec_per_step_mean", float("nan")):.1f} s |',
              f'| p10 / p90 | {cfd.get("sec_per_step_p10", float("nan")):.1f} / '
              f'{cfd.get("sec_per_step_p90", float("nan")):.1f} s |',
              f'| 范围 | [{cfd.get("sec_per_step_min", float("nan")):.1f}, '
              f'{cfd.get("sec_per_step_max", float("nan")):.1f}] s |',
              f'| 有效样本 | {cfd.get("n_gaps", "—")} 个相邻时间步 |', '']
    else:
        L += ['> ⚠ 未获得 CFD 每步耗时。请用 `--fluent_sec_per_step` 手工指定，'
              '或 `--fluent_export_dir` 指向逐帧导出目录。', '']

    if rep.get('speedup_per_step'):
        L += ['## 4. 加速比（论文主表）', '',
              '| 指标 | CFD | 代理模型 | 加速比 |',
              '|---|---|---|---|',
              f'| 单时间步（Δt={rep["dt"]} s） | {rep["sec_per_step_cfd"]:.1f} s | '
              f'{rep["step_ms"]:.2f} ms | **{rep["speedup_per_step"]:.0f}×** |',
              f'| 整条序列（{rep["n_frames"]} 帧） | {rep["time_full_sequence_cfd_hms"]} | '
              f'{rep["time_full_sequence_model_hms"]} | '
              f'**{rep.get("speedup_total", float("nan")):.0f}×** |',
              '',
              f'- CFD 实时因子：{rep["cfd_realtime_factor"]:.0f}× 实时'
              '（即算 1 s 物理过程需要'
              f' {rep["cfd_realtime_factor"]:.0f} s 墙钟）',
              f'- 代理模型实时因子：{rep["model_realtime_factor"]:.3f}'
              '（即算 1 s 物理过程只需'
              f' {rep["model_realtime_factor"] * 1e3:.1f} ms）', '']

    L += ['## 5. ⚠ 对比公平性说明（写进论文 Limitations）', '']
    for c in rep['caveats']:
        L.append(f'- {c}')
    L.append('')

    if rep.get('speedup_per_step'):
        L += ['## 6. 可直接引用的成段文字（中英对照草稿）', '',
              '**中文**', '',
              f'> 在 {d.get("gpu", d.get("device", "—"))} 上，代理模型单步推理（含图构建与'
              f'主机-设备传输）耗时 {rep["step_ms"]:.1f} ms，对应物理时间步 '
              f'Δt = {rep["dt"]} s，实时因子为 {rep["model_realtime_factor"]:.3f}，'
              f'即比实时快约 {1 / rep["model_realtime_factor"]:.1f} 倍。'
              f'作为对比，三维全窑 CFD（157,428 单元，7 MPI 进程）在 AMD Ryzen 7 '
              f'9800X3D 上完成同一时间步平均需 {rep["sec_per_step_cfd"]:.0f} s'
              f'（中位数，含逐帧场数据导出），据此单步加速比约 '
              f'**{rep["speedup_per_step"]:.0f} 倍**；完整 {rep["n_frames"]} 帧序列'
              f'（103.2 s 物理时间）CFD 需 {rep["time_full_sequence_cfd_hms"]}，'
              f'代理模型仅需 {rep["time_full_sequence_model_hms"]}，整体加速约 '
              f'**{rep.get("speedup_total", float("nan")):.0f} 倍**。'
              f'需说明的是，CFD 为三维全窑算例而代理模型作用于中心截面二维降维，'
              f'该加速比同时包含降维带来的计算量削减与代理模型本身的高效性。', '',
              '**English**', '',
              f'> On an {d.get("gpu", d.get("device"))}, a single surrogate step '
              f'(including graph construction and host-to-device transfer) takes '
              f'{rep["step_ms"]:.1f} ms for a physical time step of '
              f'Δt = {rep["dt"]} s, i.e. a real-time factor of '
              f'{rep["model_realtime_factor"]:.3f} '
              f'({1 / rep["model_realtime_factor"]:.1f}x faster than real time). '
              f'For comparison, the three-dimensional full-kiln CFD simulation '
              f'(157,428 cells, 7 MPI ranks) requires {rep["sec_per_step_cfd"]:.0f} s '
              f'per time step on an AMD Ryzen 7 9800X3D (median, including '
              f'per-frame field export), giving a per-step speed-up of approximately '
              f'{rep["speedup_per_step"]:.0f}x. For the complete '
              f'{rep["n_frames"]}-frame sequence (103.2 s of physical time), CFD '
              f'requires {rep["time_full_sequence_cfd_hms"]} against '
              f'{rep["time_full_sequence_model_hms"]} for the surrogate, a total '
              f'speed-up of about {rep.get("speedup_total", float("nan")):.0f}x. '
              f'We note that the CFD case is three-dimensional while the surrogate '
              f'operates on a reduced two-dimensional centre-plane description; the '
              f'speed-up therefore reflects both the reduction in problem size and '
              f'the efficiency of the surrogate itself.', '']

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    return path


# =====================================================================
# main
# =====================================================================
def main():
    ap = argparse.ArgumentParser(
        description='推理加速比基准（CFD 每步耗时 vs 代理模型单步耗时）')
    # 模型侧
    ap.add_argument('--ckpt', default=os.path.join(PROJECT_ROOT, 'checkpoint', 'kiln_best.pth'))
    ap.add_argument('--dataset', default=os.path.join(PROJECT_ROOT, 'data', 'datapkls'))
    ap.add_argument('--split', default='test')
    ap.add_argument('--device', default='auto', help='auto / cuda / cpu')
    ap.add_argument('--warmup', type=int, default=20)
    ap.add_argument('--reps', type=int, default=200)
    ap.add_argument('--rollout_steps', type=int, default=100,
                    help='端到端计时的自回归步数（test 最多 103）')
    ap.add_argument('--integrator', default=None,
                    help='覆盖 checkpoint 记录的积分格式（默认随 checkpoint）')
    ap.add_argument('--dt', type=float, default=DEFAULT_DT)
    ap.add_argument('--n_frames', type=int, default=DEFAULT_N_FRAMES)
    ap.add_argument('--skip_rollout', action='store_true', help='只测纯前向')
    # CFD 侧
    ap.add_argument('--fluent_sec_per_step', type=float, default=None,
                    help='（最准）手工指定 CFD 每时间步墙钟秒数')
    ap.add_argument('--fluent_export_dir', default=None,
                    help='逐帧导出目录（.h5/.cgns），用文件 mtime 间隔估计每步耗时')
    ap.add_argument('--fluent_export_glob', default='*.h5')
    ap.add_argument('--fluent_log', default=None, help='Fluent transcript (.trn) 路径')
    ap.add_argument('--fluent_steps', type=int, default=None,
                    help='配合 --fluent_log：该 transcript 覆盖的时间步数')
    ap.add_argument('--fluent_note', default=None, help='CFD 算例说明（写进报告）')
    # 输出
    ap.add_argument('--out_dir', default=os.path.join(PROJECT_ROOT, 'result', 'benchmark'))
    ap.add_argument('--tag', default=None, help='结果文件名标签（默认取 ckpt 名/设备）')
    args = ap.parse_args()

    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    print('=' * 78)
    print('推理加速比基准')
    print('=' * 78)
    print(f'  ckpt   : {args.ckpt}')
    print(f'  dataset: {args.dataset}/{args.split}.h5')
    print(f'  device : {device}')
    print('=' * 78)

    # ---- 模型侧 ----
    print('\n[模型侧]')
    sim = load_simulator(args.ckpt, device)

    # 积分格式：默认随 checkpoint（保证与训练口径一致）
    integ_name = args.integrator
    if integ_name is None:
        try:
            integ_name = (torch.load(args.ckpt, map_location='cpu')
                          .get('phys_config') or {}).get('integrator') or 'euler'
        except Exception:
            integ_name = 'euler'
    print(f'  积分格式: {integ_name}')

    graph = make_first_graph(args.dataset, args.split)
    fwd = bench_forward(sim, graph, device, args.warmup, args.reps)
    rollout = {'steps': 0, 'total_seconds': 0.0, 'sec_per_step': float('nan')}
    if not args.skip_rollout:
        rollout = bench_rollout(sim, args.dataset, args.split, device,
                               args.rollout_steps, integ_name)
    dev_info = model_info(sim, device, args.dataset, args.split)
    model = {'forward': fwd, 'rollout': rollout}

    # ---- CFD 侧 ----
    print('\n[CFD 侧]')
    if args.fluent_sec_per_step:
        cfd = {'source': 'manual', 'sec_per_step': float(args.fluent_sec_per_step)}
        print(f'  [manual] 每步 {cfd["sec_per_step"]:.2f} s（用户指定）')
    elif args.fluent_log:
        cfd = fluent_from_log(args.fluent_log, args.fluent_steps)
        if 'sec_per_step' not in cfd:
            cfd['sec_per_step'] = None
    elif args.fluent_export_dir:
        cfd = fluent_from_export_dir(args.fluent_export_dir, args.fluent_export_glob)
        cfd.setdefault('sec_per_step', None)
    else:
        cfd = {'source': 'none', 'sec_per_step': None}
        print('  ⚠ 未指定 CFD 耗时来源（--fluent_sec_per_step / '
              '--fluent_export_dir / --fluent_log），只输出模型侧数据')
    if args.fluent_note:
        cfd['case_note'] = args.fluent_note

    # ---- 汇总 ----
    rep = build_report(args, model, cfd, dev_info)
    tag = args.tag or os.path.splitext(os.path.basename(args.ckpt))[0]
    tag = f'{tag}_{device.type}'
    os.makedirs(args.out_dir, exist_ok=True)
    jp = os.path.join(args.out_dir, f'speed_{tag}.json')
    mp = os.path.join(args.out_dir, f'speed_{tag}.md')
    with open(jp, 'w', encoding='utf-8') as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    write_markdown(rep, mp)

    # ---- 终端总表 ----
    print('\n' + '=' * 78)
    print('结果汇总')
    print('=' * 78)
    print(f'  纯前向延迟      : {rep["forward_ms_median"]:8.3f} ms  '
          f'({rep["forward_steps_per_sec"]:.1f} 步/s)')
    print(f'  端到端单步      : {rep["step_ms"]:8.3f} ms  '
          f'({rep["steps_per_sec"]:.1f} 步/s)   ← 与 CFD 对比用这个')
    print(f'  模型实时因子    : {rep["model_realtime_factor"]:.3e} '
          f'({"快于" if rep["model_faster_than_realtime"] else "慢于"}实时)')
    print(f'  整条序列({args.n_frames}帧) : {rep["time_full_sequence_model_hms"]}')
    if rep.get('speedup_per_step'):
        print(f'  CFD 每步        : {rep["sec_per_step_cfd"]:8.1f} s')
        print(f'  CFD 整条序列    : {rep["time_full_sequence_cfd_hms"]}')
        print(f'  {"-" * 60}')
        print(f'  ★ 单步加速比    : {rep["speedup_per_step"]:.0f} ×')
        print(f'  ★ 整体加速比    : {rep.get("speedup_total", float("nan")):.0f} ×')
    else:
        print('  ⚠ 缺 CFD 侧耗时，无法给出加速比')
    print('=' * 78)
    print(f'\nJSON: {jp}')
    print(f'报告: {mp}')
    return rep


if __name__ == '__main__':
    main()
