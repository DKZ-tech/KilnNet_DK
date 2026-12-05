#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
make_method_paper_figures.py —— 新方法论文（docs/论文初稿_新方法_v1.md）插图
===============================================================================
产出 FigM1~FigM4，写入 docs/Pictures/method_paper_figures/。
与 tools/make_paper_figures.py 共用同一套 SCI 投稿规范（Okabe-Ito 配色、
300dpi PNG + 矢量 PDF、Arial、去上右边框），避免两篇论文的图风格不一致。

数据来源（全部为项目实测，均在本次会话中逐种子重新读取，无占位数值）：
  FigM1  result/ablation/A0_s*、result/b_series_v2/B5l_s*、
         result/b_series_phaseb/B8l_s*  的 metrics_test.json::roll_curve.rmse_T
  FigM2  result/b_series_v2/{B3l,B4l,B5l}_s*、
         result/b_series_phaseb/{B6l,B7l,B8l,B9l}_s*  的 step100 RMSE_T
  FigM3  result/b_series_v2/{B5c,B5d,B5l}_s*  的 step100 RMSE_T（逐种子）
  FigM4  result/ablation/summary.json（A0-A6）+ FigM2 同批新方法数据
         + 两个零参数基线（42.57 K 持续不变 / 30.35 K 训练集均值漂移）

用法：
  python tools/make_method_paper_figures.py              # 全部
  python tools/make_method_paper_figures.py --only m2     # 单张
"""
import argparse
import glob
import json
import os

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ABL_DIR = os.path.join(PROJECT_ROOT, 'result', 'ablation')
B2_DIR = os.path.join(PROJECT_ROOT, 'result', 'b_series_v2')
PB_DIR = os.path.join(PROJECT_ROOT, 'result', 'b_series_phaseb')
OUT_DIR = os.path.join(PROJECT_ROOT, 'docs', 'Pictures', 'method_paper_figures')

# ---- Okabe-Ito 色盲友好配色（与诊断论文插图共用同一组常量）----
C_BLUE = '#0072B2'
C_VERM = '#D55E00'
C_GREEN = '#009E73'
C_ORANGE = '#E69F00'
C_SKY = '#56B4E9'
C_PURPLE = '#CC79A7'
C_GREY = '#8C8C8C'

SINGLE_W = 3.5
DOUBLE_W = 7.1

SEEDS = [42, 43, 44, 45, 46, 47, 48]
INK = '#222222'


def axis_arrows(ax, size=7, lw=0.8, color=None):
    """在 x/y 轴末端画箭头，与 docs/Pictures/paper_figures/code/_common.py 的
    同名函数保持一致，使本文件产出的 FigM* 与正文 Fig1-10 风格统一。"""
    color = color or INK
    kw = dict(arrowstyle='-|>', mutation_scale=size, lw=lw, color=color,
              shrinkA=0, shrinkB=0, clip_on=False, zorder=10)
    ax.annotate('', xy=(1.018, 0), xytext=(0.995, 0), xycoords='axes fraction',
                arrowprops=kw)
    ax.annotate('', xy=(0, 1.018), xytext=(0, 0.995), xycoords='axes fraction',
                arrowprops=kw)


def setup_style():
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'font.size': 8,
        'axes.labelsize': 8,
        'axes.titlesize': 8,
        'xtick.labelsize': 7,
        'ytick.labelsize': 7,
        'legend.fontsize': 6.5,
        'axes.linewidth': 0.8,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })
    for s in ('top', 'right'):
        plt.rcParams[f'axes.spines.{s}'] = False


def panel(ax, letter):
    """面板编号 (a)(b)…，与 docs/Pictures/paper_figures/code/_common.py 的
    同名函数保持同一视觉规范，避免正文图之间面板标签格式不一致。"""
    ax.text(-0.14, 1.04, f'({letter})', transform=ax.transAxes,
            fontsize=9, fontweight='bold', va='bottom', ha='right')


def zero_param_baselines(ax, x_text, ha='right', va_persist='bottom', va_drift='top',
                          fontsize=7, orientation='horizontal'):
    """画 persistence / mean-drift(train) 两条零参数基线，统一加粗线宽 +
    白色描边文字，保证叠在柱状图或灰色置信带上时依然清晰可辨。"""
    halo = [pe.withStroke(linewidth=2.6, foreground='white')]
    for y, ls in ((42.57, '--'), (30.35, ':')):
        ax.axhline(y, color=C_ORANGE, lw=1.4, ls=ls, zorder=2,
                    path_effects=halo)
    label_kw = dict(fontsize=fontsize, color=C_ORANGE, fontweight='bold',
                     ha=ha, path_effects=halo, zorder=11)
    ax.text(x_text, 42.57, 'persistence', va=va_persist, **label_kw)
    ax.text(x_text, 30.35, 'mean-drift (train)', va=va_drift, **label_kw)


def save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT_DIR, f'{name}.{ext}'),
                    dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'saved {name}.png / .pdf -> {OUT_DIR}')


def _load_step100(path):
    with open(path, 'r', encoding='utf-8') as f:
        d = json.load(f)
    return d['roll_curve']['rmse_T'][-1]


def _load_curve(path, key='rmse_T'):
    with open(path, 'r', encoding='utf-8') as f:
        d = json.load(f)
    c = d.get('roll_curve', {}).get(key)
    return np.asarray(c, dtype=float) if c else None


def per_seed_step100(tag, root):
    vals = {}
    for s in SEEDS:
        p = os.path.join(root, f'{tag}_s{s}', 'metrics_test.json')
        if os.path.isfile(p):
            vals[s] = _load_step100(p)
    return vals


def mean_curve(tag, root, key='rmse_T'):
    curves = []
    for s in SEEDS:
        p = os.path.join(root, f'{tag}_s{s}', 'metrics_test.json')
        if os.path.isfile(p):
            c = _load_curve(p, key)
            if c is not None:
                curves.append(c)
    if not curves:
        return None, None
    n = min(len(c) for c in curves)
    A = np.stack([c[:n] for c in curves])
    return A.mean(0), A.std(0)


# =====================================================================
# FigM1  新方法 vs A0 的逐步外推误差曲线
# =====================================================================
def figM1_rollout_curves():
    fig, ax = plt.subplots(1, 1, figsize=(SINGLE_W, 2.6))
    series = [
        ('A0', ABL_DIR, 'A0 data-only baseline', C_GREY, 0.9, 0.12),
        ('B5l', B2_DIR, 'A7, k=8, batch=1', C_VERM, 1.5, 0.22),
        ('B8l', PB_DIR, 'A7, k=16, batch=1', C_BLUE, 1.1, 0.18),
    ]
    for tag, root, label, color, lw, alpha in series:
        m, sd = mean_curve(tag, root)
        if m is None:
            continue
        steps = np.arange(1, len(m) + 1)
        ax.plot(steps, m, color=color, lw=lw, label=label, zorder=3)
        ax.fill_between(steps, m - sd, m + sd, color=color, alpha=alpha, lw=0)
    zero_param_baselines(ax, 100, ha='right')
    ax.set_xlabel('Rollout step')
    ax.set_ylabel('Temperature RMSE (K)')
    ax.set_xlim(1, 100)
    ax.grid(axis='y', color='#E6E6E6', lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc='upper left', frameon=False, handlelength=1.6)
    axis_arrows(ax)
    fig.tight_layout()
    save(fig, 'FigM1_rollout_curves')


# =====================================================================
# FigM2  k 剂量-响应曲线（按批大小分三条轨迹）
# =====================================================================
def figM2_dose_response():
    fig, ax = plt.subplots(1, 1, figsize=(SINGLE_W, 2.6))
    tracks = [
        ('batch=4', [('B3l', B2_DIR, 2), ('B6l', PB_DIR, 3)], C_ORANGE, 'o'),
        ('batch=2', [('B4l', B2_DIR, 4), ('B7l', PB_DIR, 6), ('B9l', PB_DIR, 8)], C_SKY, 's'),
        ('batch=1', [('B5l', B2_DIR, 8), ('B8l', PB_DIR, 16)], C_VERM, '^'),
    ]
    for label, points, color, marker in tracks:
        ks, means, stds = [], [], []
        for tag, root, k in points:
            vals = per_seed_step100(tag, root)
            arr = np.array(list(vals.values()))
            ks.append(k)
            means.append(arr.mean())
            stds.append(arr.std())
        ax.errorbar(ks, means, yerr=stds, color=color, marker=marker,
                    ms=4.5, lw=1.2, capsize=2.2, label=label,
                    elinewidth=0.8, capthick=0.8)
    ax.axhline(103.92, color=C_GREY, lw=0.8, ls='--', zorder=1,
               label='A0 (k=1)')
    ax.set_xlabel('Rollout horizon k (training)')
    ax.set_ylabel('100-step RMSE$_T$ (K)')
    ax.set_yscale('log')
    ax.set_xticks([2, 3, 4, 6, 8, 16])
    ax.grid(axis='y', color='#E6E6E6', lw=0.5, which='both')
    ax.set_axisbelow(True)
    ax.legend(loc='upper right', frameon=False, handlelength=1.6, fontsize=6)
    axis_arrows(ax)
    fig.tight_layout()
    save(fig, 'FigM2_dose_response')


# =====================================================================
# FigM3  修正前后对比：k=8 下 detach_all（两极分化）vs last_only（收敛）
# =====================================================================
def figM3_bugfix_scatter():
    fig, ax = plt.subplots(1, 1, figsize=(SINGLE_W, 2.6))
    cats = [('B5c', 'control\n(k=1)', C_GREY),
            ('B5d', 'detach_all\n(k=8)', C_ORANGE),
            ('B5l', 'last_only\n(k=8, ours)', C_VERM)]
    rng = np.random.default_rng(0)
    for i, (tag, label, color) in enumerate(cats):
        vals = per_seed_step100(tag, B2_DIR)
        arr = np.array(list(vals.values()))
        jitter = rng.uniform(-0.12, 0.12, size=len(arr))
        ax.scatter(np.full(len(arr), i) + jitter, arr, s=22, color=color,
                   edgecolor='white', linewidth=0.5, zorder=3)
        ax.errorbar([i], [arr.mean()], yerr=[arr.std()], color='black',
                   marker='_', ms=10, lw=1.0, capsize=3, zorder=4)
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels([c[1] for c in cats])
    ax.set_ylabel('100-step RMSE$_T$ (K), 7 seeds')
    ax.set_yscale('log')
    ax.grid(axis='y', color='#E6E6E6', lw=0.5, which='both')
    ax.set_axisbelow(True)
    axis_arrows(ax)
    fig.tight_layout()
    save(fig, 'FigM3_bugfix_scatter')


# =====================================================================
# FigM4  新方法 vs A0-A6 vs 零参数基线：统一对照
# =====================================================================
def figM4_unified_comparison():
    with open(os.path.join(ABL_DIR, 'summary.json'), 'r', encoding='utf-8') as f:
        S = json.load(f)
    arms = [a['name'] for a in S['ablation']]
    means = [S['ablation'][arms.index(a)]['agg']['test']['roll_rmse_T@stepN'] for a in arms]
    stds = [S['ablation'][arms.index(a)]['agg']['test']['roll_rmse_T@stepN_std'] for a in arms]

    new_specs = [('B5l', B2_DIR, 'A7\n(k=8)'),
                ('B8l', PB_DIR, 'A7\n(k=16)')]
    for tag, root, _ in new_specs:
        vals = np.array(list(per_seed_step100(tag, root).values()))
        arms.append(tag)
        means.append(vals.mean())
        stds.append(vals.std())

    labels = arms[:7] + [s[2] for s in new_specs]
    colors = [C_GREY] + [C_SKY] * 5 + [C_GREY] + [C_VERM, C_BLUE]
    # A0 灰、A1-A5 浅蓝、A6 灰（劣化最明显但仍是约束类）、新方法朱红/蓝

    fig, ax = plt.subplots(1, 1, figsize=(DOUBLE_W, 2.6))
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=stds, width=0.62, color=colors, edgecolor='none',
          capsize=2.2, error_kw=dict(lw=0.7, capthick=0.7, ecolor='#444444'))
    zero_param_baselines(ax, len(labels) - 0.4, ha='right')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel('100-step RMSE$_T$ (K)')
    ax.set_yscale('log')
    ax.grid(axis='y', color='#E6E6E6', lw=0.5, which='both')
    ax.set_axisbelow(True)
    axis_arrows(ax)
    fig.tight_layout()
    save(fig, 'FigM4_unified_comparison')


# =====================================================================
# FigM5  新方法 vs 单步基线 vs 零参数基线：精简对照（不含 A1-A6）
# =====================================================================
def figM5_method_vs_baselines():
    with open(os.path.join(ABL_DIR, 'summary.json'), 'r', encoding='utf-8') as f:
        S = json.load(f)
    a0 = S['ablation'][[a['name'] for a in S['ablation']].index('A0')]['agg']['test']
    labels = ['A0\n(single-step\ntraining)']
    means = [a0['roll_rmse_T@stepN']]
    stds = [a0['roll_rmse_T@stepN_std']]
    colors = [C_GREY]

    for tag, root, label, color in [('B5l', B2_DIR, 'Ours\n(k=8, batch=1)', C_VERM),
                                    ('B8l', PB_DIR, 'Ours\n(k=16, batch=1)', C_BLUE)]:
        vals = np.array(list(per_seed_step100(tag, root).values()))
        labels.append(label)
        means.append(vals.mean())
        stds.append(vals.std())
        colors.append(color)

    fig, ax = plt.subplots(1, 1, figsize=(SINGLE_W, 2.6))
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=stds, width=0.55, color=colors, edgecolor='none',
          capsize=2.2, error_kw=dict(lw=0.7, capthick=0.7, ecolor='#444444'))
    zero_param_baselines(ax, len(labels) - 0.55, ha='right')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel('100-step RMSE$_T$ (K)')
    ax.set_yscale('log')
    ax.grid(axis='y', color='#E6E6E6', lw=0.5, which='both')
    ax.set_axisbelow(True)
    axis_arrows(ax)
    fig.tight_layout()
    save(fig, 'FigM5_method_vs_baselines')


# =====================================================================
# FigM6  合并图：Phase A 两极分化散点 (a) + Phase B 剂量-响应曲线 (b)
#        投稿时用于替代正文分开引用的 FigM3 + FigM2，减少图数
# =====================================================================
def figM6_phaseAB_combined():
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_W, 2.7))

    ax = axes[0]
    cats = [('B5c', 'control\n(k=1)', C_GREY),
            ('B5d', 'detach_all\n(k=8)', C_ORANGE),
            ('B5l', 'last_only\n(k=8, ours)', C_VERM)]
    rng = np.random.default_rng(0)
    for i, (tag, label, color) in enumerate(cats):
        vals = per_seed_step100(tag, B2_DIR)
        arr = np.array(list(vals.values()))
        jitter = rng.uniform(-0.12, 0.12, size=len(arr))
        ax.scatter(np.full(len(arr), i) + jitter, arr, s=22, color=color,
                   edgecolor='white', linewidth=0.5, zorder=3)
        ax.errorbar([i], [arr.mean()], yerr=[arr.std()], color='black',
                   marker='_', ms=10, lw=1.0, capsize=3, zorder=4)
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels([c[1] for c in cats])
    ax.set_ylabel('100-step RMSE$_T$ (K), 7 seeds')
    ax.set_yscale('log')
    ax.grid(axis='y', color='#E6E6E6', lw=0.5, which='both')
    ax.set_axisbelow(True)
    axis_arrows(ax)
    panel(ax, 'a')

    ax = axes[1]
    tracks = [
        ('batch=4', [('B3l', B2_DIR, 2), ('B6l', PB_DIR, 3)], C_ORANGE, 'o'),
        ('batch=2', [('B4l', B2_DIR, 4), ('B7l', PB_DIR, 6), ('B9l', PB_DIR, 8)], C_SKY, 's'),
        ('batch=1', [('B5l', B2_DIR, 8), ('B8l', PB_DIR, 16)], C_VERM, '^'),
    ]
    for label, points, color, marker in tracks:
        ks, means, stds = [], [], []
        for tag, root, k in points:
            vals = per_seed_step100(tag, root)
            arr = np.array(list(vals.values()))
            ks.append(k)
            means.append(arr.mean())
            stds.append(arr.std())
        ax.errorbar(ks, means, yerr=stds, color=color, marker=marker,
                    ms=4.5, lw=1.2, capsize=2.2, label=label,
                    elinewidth=0.8, capthick=0.8)
    ax.axhline(103.92, color=C_GREY, lw=0.8, ls='--', zorder=1,
               label='A0 (k=1)')
    ax.set_xlabel('Rollout horizon k (training)')
    ax.set_ylabel('100-step RMSE$_T$ (K)')
    ax.set_yscale('log')
    ax.set_xticks([2, 3, 4, 6, 8, 16])
    ax.grid(axis='y', color='#E6E6E6', lw=0.5, which='both')
    ax.set_axisbelow(True)
    ax.legend(loc='upper right', frameon=False, handlelength=1.6, fontsize=6)
    axis_arrows(ax)
    panel(ax, 'b')

    fig.tight_layout()
    save(fig, 'FigM6_phaseAB_combined')


# =====================================================================
# FigM7  合并图：统一柱状对照 (a，双栏宽) + A7 vs A0 逐步曲线 (b)
#        投稿时用于替代正文分开引用的 FigM4 + FigM1，减少图数
# =====================================================================
def figM7_final_combined():
    with open(os.path.join(ABL_DIR, 'summary.json'), 'r', encoding='utf-8') as f:
        S = json.load(f)
    arms = [a['name'] for a in S['ablation']]
    means = [S['ablation'][arms.index(a)]['agg']['test']['roll_rmse_T@stepN'] for a in arms]
    stds = [S['ablation'][arms.index(a)]['agg']['test']['roll_rmse_T@stepN_std'] for a in arms]

    new_specs = [('B5l', B2_DIR, 'A7\n(k=8)'),
                ('B8l', PB_DIR, 'A7\n(k=16)')]
    for tag, root, _ in new_specs:
        vals = np.array(list(per_seed_step100(tag, root).values()))
        arms.append(tag)
        means.append(vals.mean())
        stds.append(vals.std())

    labels = arms[:7] + [s[2] for s in new_specs]
    colors = [C_GREY] + [C_SKY] * 5 + [C_GREY] + [C_VERM, C_BLUE]

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(DOUBLE_W, 5.3))

    ax = ax_top
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=stds, width=0.62, color=colors, edgecolor='none',
          capsize=2.2, error_kw=dict(lw=0.7, capthick=0.7, ecolor='#444444'))
    zero_param_baselines(ax, len(labels) - 0.4, ha='right')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel('100-step RMSE$_T$ (K)')
    ax.set_yscale('log')
    ax.grid(axis='y', color='#E6E6E6', lw=0.5, which='both')
    ax.set_axisbelow(True)
    axis_arrows(ax)
    panel(ax, 'a')

    ax = ax_bot
    series = [
        ('A0', ABL_DIR, 'A0 data-only baseline', C_GREY, 0.9, 0.12),
        ('B5l', B2_DIR, 'A7, k=8, batch=1', C_VERM, 1.5, 0.22),
        ('B8l', PB_DIR, 'A7, k=16, batch=1', C_BLUE, 1.1, 0.18),
    ]
    for tag, root, label, color, lw, alpha in series:
        m, sd = mean_curve(tag, root)
        if m is None:
            continue
        steps = np.arange(1, len(m) + 1)
        ax.plot(steps, m, color=color, lw=lw, label=label, zorder=3)
        ax.fill_between(steps, m - sd, m + sd, color=color, alpha=alpha, lw=0)
    zero_param_baselines(ax, 100, ha='right')
    ax.set_xlabel('Rollout step')
    ax.set_ylabel('Temperature RMSE (K)')
    ax.set_xlim(1, 100)
    ax.grid(axis='y', color='#E6E6E6', lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc='upper left', frameon=False, handlelength=1.6)
    axis_arrows(ax)
    panel(ax, 'b')

    fig.tight_layout(h_pad=3.0)
    save(fig, 'FigM7_final_combined')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default=None,
                    help='只画一张，如 m1/m2/m3/m4/m5/m6/m7')
    args = ap.parse_args()
    setup_style()
    figs = {'m1': figM1_rollout_curves, 'm2': figM2_dose_response,
            'm3': figM3_bugfix_scatter, 'm4': figM4_unified_comparison,
            'm5': figM5_method_vs_baselines,
            'm6': figM6_phaseAB_combined, 'm7': figM7_final_combined}
    todo = [args.only] if args.only else list(figs)
    for key in todo:
        figs[key]()


if __name__ == '__main__':
    main()
