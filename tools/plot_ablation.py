#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
plot_ablation.py —— 消融实验结果 → 论文成套图（HPC 跑完后一次性产出）

读取 run_ablation.py 产出的 summary.json + 每个 run 目录下的 metrics_*.json，
自动生成论文需要的图，保存到 out_dir/figures/。

用法：
  python plot_ablation.py --out_dir result/ablation --split test
  python plot_ablation.py --out_dir result/ablation --split test --dpi 300
  python plot_ablation.py --out_dir result/ablation --only curves   # 只画误差曲线

产出（out_dir/figures/）：
  1. metrics_bars.png          —— 七档核心指标对比（带 mean±std 误差棒）
  2. rollout_error_curves.png  —— rollout 误差随步数增长曲线（瞬态稳定性）
  3. conserv_source.png        —— 守恒残差比 + 源项 R²（双面板）

设计原则：
  - 中文标签用 SimHei 回退，避免缺字报错；找不到就用英文标签兜底。
  - 容忍「部分档位没跑完」：缺失的档自动跳过，图照常出。
"""

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


# ---- 中文字体设置（找不到就回退英文，不报错）----
def _setup_cn_font():
    from matplotlib import font_manager
    for name in ['SimHei', 'Microsoft YaHei', 'Noto Sans CJK SC']:
        try:
            font_manager.findfont(name, fallback_to_default=False)
            plt.rcParams['font.sans-serif'] = [name, 'DejaVu Sans']
            plt.rcParams['axes.unicode_minus'] = False
            return True
        except Exception:
            continue
    return False


_CN = _setup_cn_font()

# 中文/英文双语标签，按字体能力选择
def _L(cn, en):
    return cn if _CN else en


ARM_LABEL = {
    'A0': 'A0 基线',
    'A1': 'A1 逐点约束',
    'A2': 'A2 Huber',
    'A3': 'A3 积分守恒',
    'A4': 'A4 源项监督',
    'A5': 'A5 源项一致',
    'A6': 'A6 AB2',
}
ARM_LABEL_EN = {
    'A0': 'A0 baseline', 'A1': 'A1 pointwise', 'A2': 'A2 Huber',
    'A3': 'A3 integral', 'A4': 'A4 source', 'A5': 'A5 src-cons',
    'A6': 'A6 AB2',
}
ARM_LABEL = ARM_LABEL if _CN else ARM_LABEL_EN
ARM_ORDER = ['A0', 'A1', 'A2', 'A3', 'A4', 'A5', 'A6']


def load_summary(out_dir):
    p = os.path.join(out_dir, 'summary.json')
    if not os.path.isfile(p):
        return None
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def load_run_metrics(out_dir, arm_name, seeds, split):
    """收集某档某划分所有 seed 的 metrics + 逐步曲线。"""
    curves = []
    for seed in seeds:
        # 尝试 A0 和 A0_s42 两种目录命名
        cand_dirs = [f'{arm_name}', f'{arm_name}_s{seed}']
        hit = None
        for d in cand_dirs:
            mf = os.path.join(out_dir, d, f'metrics_{split}.json')
            if os.path.isfile(mf):
                hit = mf
                break
        if hit is None:
            continue
        with open(hit, encoding='utf-8') as f:
            m = json.load(f)
        curves.append(m)
    return curves


def arm_metrics_from_summary(summary, split):
    """从 summary.json 提取 (arm_name, mean_dict, std_dict) 列表。"""
    out = []
    for a in summary.get('ablation', []):
        name = a.get('name', '')
        agg = a.get('agg', {}).get(split, {})
        if not agg:
            continue
        out.append((name, agg))
    return out


# =====================================================================
# 图 1：核心指标对比柱状图
# =====================================================================
def plot_metric_bars(summary, out_dir, split):
    pairs = arm_metrics_from_summary(summary, split)
    if not pairs:
        print('  [metrics_bars] 无数据，跳过')
        return None

    names = [p[0] for p in pairs]
    labels = [ARM_LABEL.get(n, n) for n in names]

    metrics = [
        ('one_rmse_T_mean', _L('单步 RMSE_T (K)', 'RMSE_T (K)'),
         '单步温度 RMSE', 'one-step temperature RMSE'),
        ('roll_rmse_T@stepN', _L('N步 RMSE_T (K)', 'RMSE_T@N (K)'),
         'N 步温度 RMSE', 'N-step temperature RMSE'),
        ('one_rmse_v_mean', _L('单步 RMSE_v (m/s)', 'RMSE_v (m/s)'),
         '单步速度 RMSE', 'one-step velocity RMSE'),
        ('roll_rmse_v@stepN', _L('N步 RMSE_v (m/s)', 'RMSE_v@N (m/s)'),
         'N 步速度 RMSE', 'N-step velocity RMSE'),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.ravel()
    for ax, (key, label, _, _) in zip(axes, metrics):
        vals, errs = [], []
        xs = []
        for i, (name, agg) in enumerate(pairs):
            v = agg.get(key)
            if v is None:
                continue
            vals.append(float(v))
            errs.append(float(agg.get(key + '_std', 0) or 0))
            xs.append(i)
        pos = np.arange(len(vals))
        ax.bar(pos, vals, yerr=errs, capsize=4, color='#4472C4', alpha=0.85)
        ax.set_xticks(pos)
        ax.set_xticklabels([labels[i] for i in xs], rotation=30, ha='right')
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.grid(axis='y', alpha=0.3)

    fig.suptitle(_L('七档消融核心指标对比', 'Ablation core metrics'),
                 fontsize=14, y=1.02)
    fig.tight_layout()
    p = os.path.join(out_dir, 'figures', 'metrics_bars.png')
    os.makedirs(os.path.dirname(p), exist_ok=True)
    fig.savefig(p, dpi=ARGS.dpi, bbox_inches='tight')
    plt.close(fig)
    return p


# =====================================================================
# 图 2：rollout 误差随步数曲线（瞬态稳定性核心图）
# =====================================================================
def plot_rollout_curves(summary, out_dir, split):
    """从 metrics 的 roll_curve 画 rmse_T 随步数曲线，对比各档。"""
    arms = summary.get('ablation', [])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, field, title_cn, title_en, ylab_cn, ylab_en in [
        (axes[0], 'rmse_T', _L('温度场 rollout 误差', 'Rollout temperature error'),
         'temperature', _L('RMSE_T (K)', 'RMSE_T (K)'), 'K'),
        (axes[1], 'rmse_v', _L('速度场 rollout 误差', 'Rollout velocity error'),
         'velocity', _L('RMSE_v (m/s)', 'RMSE_v (m/s)'), 'm/s'),
    ]:
        plotted = 0
        for a in arms:
            name = a.get('name', '')
            seeds = [r['seed'] for r in a.get('runs', []) if r.get('seed') is not None]
            curves = load_run_metrics(out_dir, name, seeds, split)
            if not curves:
                continue
            # 取所有 seed 中首个含 roll_curve 的，逐步曲线取平均（若多 seed）
            allc = []
            for m in curves:
                rc = m.get('roll_curve', {})
                if field in rc:
                    allc.append(np.asarray(rc[field], dtype=float))
            if not allc:
                continue
            maxlen = max(len(c) for c in allc)
            mat = np.full((len(allc), maxlen), np.nan)
            for i, c in enumerate(allc):
                mat[i, :len(c)] = c
            mean = np.nanmean(mat, axis=0)
            std = np.nanstd(mat, axis=0)
            steps = np.arange(1, maxlen + 1)
            ax.plot(steps, mean, label=ARM_LABEL.get(name, name), linewidth=1.6)
            ax.fill_between(steps, mean - std, mean + std, alpha=0.18)
            plotted += 1
        if plotted == 0:
            ax.text(0.5, 0.5, _L('(无 rollout 曲线数据)', '(no rollout curve data)'),
                    ha='center', va='center', transform=ax.transAxes, color='gray')
        ax.set_xlabel(_L('自回归步数', 'Autoregressive step'))
        ax.set_ylabel(ylab_cn)
        ax.set_title(title_cn)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle(_L('长时程 rollout 稳定性（预测 vs 真值）',
                    'Long-horizon rollout stability'), fontsize=13, y=1.02)
    fig.tight_layout()
    p = os.path.join(out_dir, 'figures', 'rollout_error_curves.png')
    os.makedirs(os.path.dirname(p), exist_ok=True)
    fig.savefig(p, dpi=ARGS.dpi, bbox_inches='tight')
    plt.close(fig)
    return p


# =====================================================================
# 图 3：守恒残差比 + 源项 R² 双面板
# =====================================================================
def plot_conserv_source(summary, out_dir, split):
    pairs = arm_metrics_from_summary(summary, split)
    if not pairs:
        print('  [conserv_source] 无数据，跳过')
        return None

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 左：守恒残差比（cint_ratio，虚线标 1.0 = 与真值同水平）
    ax = axes[0]
    names, ratios, errs = [], [], []
    for name, agg in pairs:
        v = agg.get('cint_ratio')
        if v is None:
            continue
        names.append(ARM_LABEL.get(name, name))
        ratios.append(float(v))
        errs.append(float(agg.get('cint_ratio_std', 0) or 0))
    pos = np.arange(len(ratios))
    ax.bar(pos, ratios, yerr=errs, capsize=4, color='#70AD47', alpha=0.85)
    ax.axhline(1.0, color='r', linestyle='--', linewidth=1.2,
               label=_L('与 CFD 真值同水平 (=1)', 'CFD-truth level'))
    ax.set_xticks(pos)
    ax.set_xticklabels(names, rotation=30, ha='right')
    ax.set_ylabel(_L('守恒残差比 (预测/真值)', 'Conservation ratio (pred/truth)'))
    ax.set_title(_L('物理一致性', 'Physical consistency'))
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.3)

    # 右：源项 R²
    ax = axes[1]
    names2, r2s = [], []
    for name, agg in pairs:
        v = agg.get('source_r2')
        if v is None:
            continue
        names2.append(ARM_LABEL.get(name, name))
        r2s.append(float(v))
    if r2s:
        pos2 = np.arange(len(r2s))
        ax.bar(pos2, r2s, color='#ED7D31', alpha=0.85)
        ax.set_xticks(pos2)
        ax.set_xticklabels(names2, rotation=30, ha='right')
        ax.set_ylabel(_L('源项 R^2', 'Source R^2'))
        ax.set_title(_L('可学习源项闭合质量', 'Learnable source closure'))
        ax.grid(axis='y', alpha=0.3)
    else:
        ax.text(0.5, 0.5, _L('(无源项数据)', '(no source R² data)'),
                ha='center', va='center', transform=ax.transAxes, color='gray')

    fig.suptitle(_L('物理约束与源项闭合效果', 'Physics constraint & source closure'),
                 fontsize=13, y=1.02)
    fig.tight_layout()
    p = os.path.join(out_dir, 'figures', 'conserv_source.png')
    os.makedirs(os.path.dirname(p), exist_ok=True)
    fig.savefig(p, dpi=ARGS.dpi, bbox_inches='tight')
    plt.close(fig)
    return p


# =====================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--split', default='test')
    ap.add_argument('--dpi', type=int, default=200)
    ap.add_argument('--only', default=None,
                    help='只画指定图：bars / curves / conserv（逗号分隔）')
    global ARGS
    ARGS = ap.parse_args()

    summary = load_summary(ARGS.out_dir)
    if summary is None:
        print(f'⚠ 未找到 summary.json（{ARGS.out_dir}），请先跑 run_ablation.py --summary_only')
        return

    only = set((ARGS.only or '').split(',')) if ARGS.only else None

    produced = []
    if only is None or 'bars' in only:
        p = plot_metric_bars(summary, ARGS.out_dir, ARGS.split)
        produced.append((_L('指标对比', 'metrics bars'), p))
    if only is None or 'curves' in only:
        p = plot_rollout_curves(summary, ARGS.out_dir, ARGS.split)
        produced.append((_L('rollout 误差曲线', 'rollout curves'), p))
    if only is None or 'conserv' in only:
        p = plot_conserv_source(summary, ARGS.out_dir, ARGS.split)
        produced.append((_L('守恒+源项', 'conservation+source'), p))

    print('\n' + '=' * 60)
    print(_L('已生成的图：', 'Generated figures:'))
    for label, p in produced:
        if p:
            print(f'  ✅ {label}: {p}')
    print('=' * 60)


if __name__ == '__main__':
    main()
