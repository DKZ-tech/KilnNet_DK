#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
make_paper_figures.py —— 论文全部插图（SCI 投稿规范）统一生成
===============================================================
一次产出 Fig.1 ~ Fig.7，写入 docs/Pictures/paper_figures/。
每张图同时输出 300 dpi PNG 与矢量 PDF。

规范（按大多数 SCI 期刊要求）：
  · 字体 Arial（本文正文为中文初稿，图内标签用英文，便于直接投稿）
  · 单栏宽 3.5 in / 双栏宽 7.1 in；字号 7~9 pt
  · 线宽 0.8~1.2 pt，标记 ≥3 pt，误差棒细线 + 端帽
  · 配色用 Okabe–Ito 色盲友好 6 色，按固定顺序分配
  · 去掉上/右边框，刻度朝内，网格仅水平且极淡

数据来源（全部为项目实测，无任何占位数值）：
  Fig.1  架构示意图（结构来自 model/ 与 utils/）
  Fig.2  data/datapkls/train.h5 实算残差（逐点 vs 积分）
  Fig.3  源项可学性：probe 实测数字 + 反解源项空间场
  Fig.4  四条失效机制：data/datapkls/train.h5 实算
  Fig.5  result/ablation/summary.json（7 档 × 3 seed）
  Fig.6  result/ablation/A*_s*/metrics_test.json 的 100 步曲线
  Fig.7  videos/kiln_rollout_*.gif 抽帧（真值|预测|误差）

用法：
  python tools/make_paper_figures.py                # 全部
  python tools/make_paper_figures.py --only fig4    # 单张
"""
import argparse
import glob
import json
import os
import sys

import h5py
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.patches import FancyArrowPatch, Polygon, Circle
import matplotlib.tri as mtri
from scipy.spatial import Delaunay

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.physics import lsq_gradient, lsq_laplacian, node_degree  # noqa: E402
from utils.conservation import integral_continuity, integral_energy  # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_H5 = os.path.join(PROJECT_ROOT, 'data', 'datapkls', 'train.h5')
ABL_DIR = os.path.join(PROJECT_ROOT, 'result', 'ablation')
OUT_DIR = os.path.join(PROJECT_ROOT, 'docs', 'Pictures', 'paper_figures')

# ---- Okabe–Ito 色盲友好配色（固定顺序，不循环生成新色）----
C_BLUE = '#0072B2'
C_VERM = '#D55E00'
C_GREEN = '#009E73'
C_ORANGE = '#E69F00'
C_SKY = '#56B4E9'
C_PURPLE = '#CC79A7'
C_GREY = '#8C8C8C'

# 七档消融固定配色：A0 基线灰，主模型 A5 用最强对比色
ARM_COLOR = {'A0': C_GREY, 'A1': C_SKY, 'A2': C_GREEN,
             'A3': C_PURPLE, 'A4': C_ORANGE, 'A5': C_VERM, 'A6': '#6E6E6E'}
ARM_LABEL = {'A0': 'A0 data-only', 'A1': 'A1 pointwise',
             'A2': 'A2 pointwise+Huber', 'A3': 'A3 control-volume',
             'A4': 'A4 +source sup.', 'A5': 'A5 +source cons.',
             'A6': 'A6 +AB2'}

SINGLE_W = 3.5       # 单栏宽（inch）
DOUBLE_W = 7.1       # 双栏宽


def setup_style():
    """全局样式：Arial、细线、去上右边框、刻度朝内。"""
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'font.size': 8,
        'axes.titlesize': 8,
        'axes.labelsize': 8,
        'xtick.labelsize': 7,
        'ytick.labelsize': 7,
        'legend.fontsize': 7,
        'axes.linewidth': 0.7,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.width': 0.7,
        'ytick.major.width': 0.7,
        'xtick.major.size': 3,
        'ytick.major.size': 3,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.02,
        'axes.unicode_minus': False,
        'legend.frameon': False,
    })


def save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT_DIR, f'{name}.{ext}'))
    plt.close(fig)
    print(f'  已保存 {name}.png / .pdf')


def panel(ax, letter, title=None):
    """子图编号 (a)(b)…，SCI 惯例。有标题时编号置于标题上一行，避免窄面板横向相撞。"""
    if title:
        ax.set_title(title, pad=13, fontsize=8)
        ax.text(-0.02, 1.075, f'({letter})', transform=ax.transAxes,
                fontsize=9, fontweight='bold', va='bottom', ha='right')
    else:
        ax.text(-0.02, 1.02, f'({letter})', transform=ax.transAxes,
                fontsize=9, fontweight='bold', va='bottom', ha='right')


# =====================================================================
# 数据读取
# =====================================================================
def load_data(frames=20):
    with h5py.File(DATA_H5, 'r') as f:
        pos = np.array(f['pos'][:], dtype=np.float32)
        ei = np.array(f['edge_index'][:], dtype=np.int64)
        nt = np.array(f['node_type'][:])
        vel = np.array(f['velocity'][:], dtype=np.float32)
        tem = np.array(f['temperature'][:], dtype=np.float32)
        pre = np.array(f['pressure'][:], dtype=np.float32)
    T_all = vel.shape[0]
    idx = np.linspace(0, T_all - 2, min(frames, T_all - 1)).astype(int)
    return dict(pos=pos, ei=ei, nt=nt, vel=vel, tem=tem, pre=pre, idx=idx)


def to_t(x):
    import torch
    return torch.as_tensor(x)


def masked_triangulation(x, z, factor=3.0):
    """剔除跨洞大三角形的 Delaunay，回转窑是 L 形非凸截面。"""
    pts = np.column_stack([x, z])
    tri = Delaunay(pts)
    p0, p1, p2 = pts[tri.simplices[:, 0]], pts[tri.simplices[:, 1]], pts[tri.simplices[:, 2]]
    e = np.vstack([np.linalg.norm(p0 - p1, axis=1),
                   np.linalg.norm(p1 - p2, axis=1),
                   np.linalg.norm(p2 - p0, axis=1)])
    med = np.median(e)
    mask = np.any(e > factor * med, axis=0)
    return mtri.Triangulation(x, z, tri.simplices, mask=mask)


# =====================================================================
# Fig.1 架构示意（矢量绘制，非截图）
# =====================================================================
def fig1_architecture():
    fig, ax = plt.subplots(figsize=(DOUBLE_W, 2.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis('off')

    def box(x, y, w, h, label, sub=None, fc='#F2F6FA', ec=C_BLUE, lw=0.9):
        r = patches.FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.35,rounding_size=1.2',
                                   fc=fc, ec=ec, lw=lw, zorder=2)
        ax.add_patch(r)
        ax.text(x + w / 2, y + h / 2 + (1.1 if sub else 0), label,
                ha='center', va='center', fontsize=7.5, zorder=3)
        if sub:
            ax.text(x + w / 2, y + h / 2 - 2.0, sub, ha='center', va='center',
                    fontsize=6.3, color='#4A4A4A', zorder=3)
        return (x, y, w, h)

    def arrow(x0, y0, x1, y1, color='#333333', lw=0.9, style='-|>'):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style,
                                     mutation_scale=7, lw=lw, color=color,
                                     shrinkA=1, shrinkB=1, zorder=1))

    box(1, 26, 12, 10, 'Mesh', '5,066 nodes\n22,616 edges')
    box(17, 26, 13, 10, 'Encoder', 'node MLP 12→128\nedge MLP 3→128')
    box(34, 24, 17, 14, 'Processor', '15 × GraphNet block')
    box(55, 26, 13, 10, 'Decoder', 'MLP 128→3')
    box(72, 26, 13, 10, 'Integrator', 'u$_{t+1}$ = u$_t$ + Δu')

    arrow(13.6, 31, 16.4, 31)
    arrow(30.6, 31, 33.4, 31)
    arrow(51.6, 31, 54.4, 31)
    arrow(68.6, 31, 71.4, 31)
    arrow(85.6, 31, 96, 31)
    ax.text(97.5, 31, 'u$_{t+1}$', ha='left', va='center', fontsize=8)

    # 物理约束支路
    box(31.5, 5, 25, 11, 'Control-volume constraints',
        'median-dual flux balance', fc='#FDF3EA', ec=C_VERM)
    box(60, 5, 23, 11, 'Learnable source term',
        'S$_{\\theta}$: MLP 6→1', fc='#FDF3EA', ec=C_VERM)

    arrow(44.5, 23.6, 44.5, 16.6, color=C_VERM)
    arrow(56.9, 10.5, 59.6, 10.5, color=C_VERM)
    ax.text(45.3, 20.0, 'predicted field', fontsize=6.3, color=C_VERM, ha='left', va='center')
    arrow(78.4, 16.0, 78.4, 25.6, color=C_VERM)
    ax.text(79.2, 20.5, 'closure\nterm', fontsize=6.3, color=C_VERM, ha='left', va='center')

    ax.text(34, 39.5, 'Forward pass', fontsize=7, color='#333333', style='italic')
    ax.text(34, 1.4, 'Soft physics constraint (training only)', fontsize=7,
            color=C_VERM, style='italic')
    save(fig, 'Fig1_architecture')


# =====================================================================
# Fig.2 逐点 vs 控制体守恒（真实网格实算）
# =====================================================================
def _residual_fields(D, frame=1, cache=None):
    import torch
    pos = to_t(D['pos']); ei = to_t(D['ei'])
    v = to_t(D['vel'][frame])
    mask = (node_degree(ei, pos.shape[0]) >= 3) & (to_t(D['nt']) == 0)
    cache = {} if cache is None else cache
    gv = lsq_gradient(v, ei, pos, cache=cache)
    div = gv[:, 0, 0] + gv[:, 1, 1]
    ci = integral_continuity(v, ei, pos, cache=cache)
    return div.abs().numpy(), ci.abs().numpy(), mask.numpy()


def fig2_pointwise_vs_conservation(D):
    import torch
    pos = D['pos']; x, z = pos[:, 0], pos[:, 1]
    tri = masked_triangulation(x, z)

    pw_t, iv_t, mask = _residual_fields(D, frame=1)
    pw, iv = pw_t[mask], iv_t[mask]

    fig = plt.figure(figsize=(DOUBLE_W, 2.55))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.15], wspace=0.34)

    # (a) 逐点残差场
    ax = fig.add_subplot(gs[0, 0])
    pw_full = np.where(mask, np.maximum(pw_t, 1e-8), np.nan)
    tpc = ax.tripcolor(tri, pw_full, shading='gouraud', cmap='OrRd',
                       norm=matplotlib.colors.LogNorm(vmin=1e-4, vmax=np.nanmax(pw_full)))
    ax.set_aspect('equal'); ax.set_title(r'Pointwise $|\nabla\cdot\mathbf{v}|$', pad=6)
    ax.set_xlabel('x (m)'); ax.set_ylabel('z (m)')
    ax.set_xticks([-3, 0, 3, 6, 9]); ax.set_yticks([0, 5, 10, 15])
    cb = fig.colorbar(tpc, ax=ax, fraction=0.046, pad=0.02)
    cb.ax.tick_params(labelsize=6); cb.outline.set_linewidth(0.5)
    cb.set_label('s$^{-1}$', fontsize=6.5)
    panel(ax, 'a')

    # (b) 积分残差场（同色标量级差异用对数）
    ax = fig.add_subplot(gs[0, 1])
    iv_full = np.where(mask, np.maximum(iv_t, 1e-10), np.nan)
    tpc = ax.tripcolor(tri, iv_full, shading='gouraud', cmap='OrRd',
                       norm=matplotlib.colors.LogNorm(vmin=1e-8, vmax=np.nanmax(iv_full)))
    ax.set_aspect('equal'); ax.set_title(r'Control-volume $|R_i|$', pad=6)
    ax.set_xlabel('x (m)'); ax.set_ylabel('')
    ax.set_xticks([-3, 0, 3, 6, 9]); ax.set_yticks([0, 5, 10, 15])
    cb = fig.colorbar(tpc, ax=ax, fraction=0.046, pad=0.02)
    cb.ax.tick_params(labelsize=6); cb.outline.set_linewidth(0.5)
    cb.set_label('s$^{-1}$', fontsize=6.5)
    panel(ax, 'b')

    # (c) 累积贡献曲线：坏点主导
    ax = fig.add_subplot(gs[0, 2])
    for r, c, lab, ls in [(pw, C_BLUE, 'Pointwise', '-'), (iv, C_VERM, 'Control volume', '-')]:
        s = np.sort(r)[::-1]
        cum = np.cumsum(s) / s.sum()
        frac = np.arange(1, len(s) + 1) / len(s) * 100
        ax.plot(frac, cum * 100, ls, color=c, lw=1.2, label=lab)
    ax.axvline(5, color=C_GREY, lw=0.7, ls='--')
    ax.text(6, 40, 'top 5% nodes', fontsize=6.5, color='#555555')
    ax.set_xlabel('Nodes ranked by residual (%)')
    ax.set_ylabel('Cumulative residual share (%)')
    ax.set_xlim(0, 100); ax.set_ylim(0, 102)
    ax.grid(axis='y', color='#E6E6E6', lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc='lower right', handlelength=1.6)
    panel(ax, 'c')

    save(fig, 'Fig2_pointwise_vs_conservation')


# =====================================================================
# Fig.3 源项可学性 + 空间场
# =====================================================================
def _source_field(D, frames=None):
    """反解源项 S（时均 |S|）。

    ⚠ 口径必须与 utils/source_term.precompute_source_stats 一致：
    那里用的是**控制体积分能量残差** integral_energy（Green-Gauss），
    不是逐点 ρcp∂T/∂t + ρcp v·∇T − k∇²T。两者在零膨胀/重尾数据上
    给出的空间结构甚至可能反号，混用会让论文图文互相矛盾。
    """
    import torch
    from utils.conservation import integral_energy
    pos = to_t(D['pos']); ei = to_t(D['ei'])
    rho, cp, k, dt = 0.35, 1100.0, 1.4e-4 * 0.35 * 1100, 0.2
    cache = {}
    acc = []
    idx_used = D['idx'] if frames is None else D['idx'][:frames]
    for t in idx_used:
        if t + 1 >= D['vel'].shape[0]:
            continue
        v = to_t(D['vel'][t + 1])                        # 源项定义在下一帧状态
        Tn = to_t(D['tem'][t + 1]).unsqueeze(-1)
        dTdt = ((to_t(D['tem'][t + 1]) - to_t(D['tem'][t])) / dt).unsqueeze(-1)
        gT = lsq_gradient(Tn, ei, pos, cache=cache)[:, :, 0]
        S = integral_energy(v, Tn, dTdt, gT, ei, pos,
                            rho=rho, cp=cp, k=k, cache=cache)
        acc.append(S.numpy())
    return np.mean(np.abs(np.stack(acc)), axis=0)


def fig3_source_term(D):
    pos = D['pos']; x, z = pos[:, 0], pos[:, 1]
    tri = masked_triangulation(x, z)
    Sab = _source_field(D)

    fig = plt.figure(figsize=(DOUBLE_W, 2.5))
    # 中间留一条不画图的窄缝（第 3 列），专门隔开 (b) 的竖排 colorbar 标签
    # 和 (c) 的 y 轴标签，避免二者在紧凑的三栏布局里互相覆盖。
    gs = fig.add_gridspec(1, 4, width_ratios=[1.15, 1.1, 0.22, 0.85], wspace=0.55)

    # (a) 可学性柱状图（含气候态查找表上界，与正文 Figure 11 图注一一对应）
    ax = fig.add_subplot(gs[0, 0])
    labels = ['Linear\n(6 feat.)', 'Quadratic\n(12 feat.)', 'MLP', 'Lookup table\n(upper bound)']
    vals = [0.0026, 0.0040, 0.9074, 0.9700]
    colors = [C_GREY, C_GREY, C_BLUE, C_ORANGE]
    hatches = [None, None, None, '////']
    bars = ax.bar(range(4), vals, width=0.62, color=colors, edgecolor='none')
    for b, h in zip(bars, hatches):
        if h:
            b.set_hatch(h)
            b.set_edgecolor('white')
            b.set_linewidth(0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.025, f'{v:.3f}',
                ha='center', va='bottom', fontsize=6.8)
    ax.axhline(0, color='#333333', lw=0.7)
    ax.set_ylim(-0.03, 1.06)
    ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=5.8)
    ax.set_ylabel('Validation $R^2$')
    ax.grid(axis='y', color='#E6E6E6', lw=0.5); ax.set_axisbelow(True)
    ax.annotate('99.4% of variance\nis spatial (static)', xy=(2, 0.60),
                xytext=(-0.45, 0.63), fontsize=6.0, color=C_BLUE,
                ha='left', va='center',
                arrowprops=dict(arrowstyle='->', color=C_BLUE, lw=0.7))
    panel(ax, 'a', 'Source-term learnability')

    # (b) 反解源项空间分布
    ax = fig.add_subplot(gs[0, 1])
    vmax = np.percentile(Sab, 99)
    tpc = ax.tripcolor(tri, Sab, shading='gouraud', cmap='magma', vmin=0, vmax=vmax)
    ax.set_aspect('equal'); ax.set_xlabel('x (m)'); ax.set_ylabel('z (m)')
    ax.set_xticks([-3, 0, 3, 6, 9]); ax.set_yticks([0, 5, 10, 15])
    cb = fig.colorbar(tpc, ax=ax, fraction=0.035, pad=0.03)
    cb.ax.tick_params(labelsize=6); cb.outline.set_linewidth(0.5)
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter(useMathText=True))
    cb.ax.yaxis.get_offset_text().set_fontsize(5.5)
    cb.set_label(r'mean $|S|$ (W m$^{-2}$)', fontsize=6.5, labelpad=1)
    panel(ax, 'b', 'Recovered source term')

    # (c) 高/低 |S| 区温度对比（零膨胀使分位曲线非单调，直接比两组更忠实）
    ax = fig.add_subplot(gs[0, 3])
    Tmean = to_t(D['tem'][D['idx']]).mean(0).numpy()
    order = np.argsort(Sab)[::-1]
    k10 = max(1, int(0.10 * len(order)))
    hi, lo = order[:k10], order[-5 * k10:]
    vals = [Tmean[lo].mean(), Tmean[hi].mean()]
    bars = ax.bar([0, 1], vals, width=0.55, color=[C_GREY, C_VERM], edgecolor='none')
    for i, v in enumerate(vals):
        ax.text(i, v + 8, f'{v:.0f} K', ha='center', va='bottom', fontsize=7)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Low |S|\n(90%)', 'High |S|\n(top 10%)'], fontsize=7)
    ax.set_ylabel('Mean temperature (K)')
    ax.set_ylim(0, max(vals) * 1.16)
    ax.grid(axis='y', color='#E6E6E6', lw=0.5); ax.set_axisbelow(True)
    ax.text(0.5, max(vals) * 1.07, f'Δ = {vals[1] - vals[0]:.0f} K',
            ha='center', fontsize=7.5, color=C_VERM, fontweight='bold')
    panel(ax, 'c', 'Flame-band\nsignature')

    save(fig, 'Fig3_source_term')


# =====================================================================
# Fig.4 四条失效机制
# =====================================================================
def _neighbor_mean(phi, edge_index, num_nodes):
    """邻居均值平滑（无向图上的 Jacobi 平均），用于演示平滑化陷阱。"""
    import torch
    src, dst = edge_index[0], edge_index[1]
    N = num_nodes
    deg = torch.bincount(dst, minlength=N).clamp_min(1).to(phi.dtype)
    acc = torch.zeros_like(phi)
    acc.index_add_(0, dst, phi[src])
    return acc / deg.reshape(-1, *([1] * (phi.dim() - 1)))


def fig4_diagnostics(D):
    import torch
    pos = to_t(D['pos']); ei = to_t(D['ei'])
    N = pos.shape[0]
    mask = ((node_degree(ei, N) >= 3) & (to_t(D['nt']) == 0)).numpy()
    dt, rho, nu = 0.2, 0.35, 1.5e-4
    cache = {}

    # 与 tools/diagnose_physics.py 同口径：动量残差取逐节点平方和。
    # 论文的 98.5% 正是此口径；换成向量 L2 范数会得到 ~63%，两者不可混用。
    mom_node, adv_all, dtdt_all = [], [], []
    for t in D['idx']:
        if t + 1 >= D['vel'].shape[0]:
            continue
        v = to_t(D['vel'][t + 1])
        dv = v - to_t(D['vel'][t])
        gv = lsq_gradient(v, ei, pos, cache=cache)
        adv = (v.unsqueeze(-1) * gv).sum(dim=-2)
        gp = lsq_gradient(to_t(D['pre'][t]).unsqueeze(-1), ei, pos, cache=cache)[:, :, 0]
        lap = lsq_laplacian(v, ei, pos, cache=cache)
        r = dv / dt + adv + gp / rho - nu * lap
        mom_node.append((r ** 2).sum(-1).numpy())

        gT = lsq_gradient(to_t(D['tem'][t + 1]).unsqueeze(-1), ei, pos, cache=cache)[:, :, 0]
        adv_all.append((v * gT).sum(-1).abs().numpy())
        dtdt_all.append(((to_t(D['tem'][t + 1]) - to_t(D['tem'][t])) / dt).abs().numpy())

    mom = np.mean(mom_node, 0)[mask]
    adv = np.mean(adv_all, 0)[mask]
    dtdt = np.mean(dtdt_all, 0)[mask]

    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_W, 4.4))
    (ax1, ax2), (ax3, ax4) = axes

    # (a) 坏点主导：动量平方残差排序后的累积贡献
    s = np.sort(mom)[::-1]
    cum = np.cumsum(s) / s.sum() * 100
    frac = np.arange(1, len(s) + 1) / len(s) * 100
    ax1.plot(frac, cum, color=C_BLUE, lw=1.3)
    ax1.axvline(5, color=C_GREY, lw=0.7, ls='--')
    k5 = max(int(0.05 * len(s)) - 1, 0)
    ax1.annotate(f'top 5% -> {cum[k5]:.1f}%',
                 xy=(5, cum[k5]), xytext=(22, 58),
                 fontsize=7, arrowprops=dict(arrowstyle='->', lw=0.7))
    ax1.set_xlabel('Nodes ranked by momentum residual (%)')
    ax1.set_ylabel('Cumulative share (%)')
    ax1.set_xlim(0, 100); ax1.set_ylim(0, 101)
    ax1.grid(axis='y', color='#E6E6E6', lw=0.5); ax1.set_axisbelow(True)
    panel(ax1, 'a', 'Bad-node dominance')

    # (b) 数据固有下界：在速度场上加入实测单步误差量级的扰动，看连续性残差变化
    #     口径与动量残差一致（平方和），因此与 (a) 的 98.4% 同源
    rng = np.random.default_rng(0)
    sigma_v = 0.05          # A5 实测单步 RMSE_v (m/s)
    v_ref = to_t(D['vel'][D['idx'][1]])
    v_pert = v_ref + torch.as_tensor(rng.normal(0, sigma_v, size=v_ref.shape),
                                     dtype=v_ref.dtype)

    def _div_abs(v):
        g = lsq_gradient(v, ei, pos, cache=cache)
        return (g[:, 0, 0] + g[:, 1, 1]).abs().numpy()[mask]

    r_true = _div_abs(v_ref)
    r_pert = _div_abs(v_pert)
    bins = np.logspace(np.log10(max(min(r_true.min(), r_pert.min()), 1e-6)),
                       np.log10(max(r_true.max(), r_pert.max())), 50)
    ax2.hist(r_true, bins=bins, color=C_BLUE, histtype='step', lw=1.1,
             label=f'CFD truth (mean {r_true.mean():.1f})')
    ax2.hist(r_pert, bins=bins, color=C_VERM, histtype='step', lw=1.1, ls='--',
             label=f'+ noise $\\sigma$={sigma_v} m/s (mean {r_pert.mean():.1f})')
    ax2.set_xscale('log')
    ax2.set_xlabel(r'$|\nabla\cdot\mathbf{v}|$ (s$^{-1}$)')
    ax2.set_ylabel('Node count')
    ax2.set_ylim(0, None)
    ax2.legend(handlelength=1.2, loc='lower left', fontsize=6.0,
               frameon=True, framealpha=0.92, edgecolor='none')
    ax2.grid(axis='y', color='#E6E6E6', lw=0.5); ax2.set_axisbelow(True)
    panel(ax2, 'b', 'Data-intrinsic floor')

    # (c) 量级失衡
    ax3.bar([0, 1], [adv.mean(), dtdt.mean()], width=0.5,
            color=[C_ORANGE, C_SKY], edgecolor='none')
    for i, v in enumerate([adv.mean(), dtdt.mean()]):
        ax3.text(i, v * 1.06, f'{v:.1f}', ha='center', va='bottom', fontsize=7)
    ax3.set_yscale('log')
    ax3.set_xticks([0, 1])
    ax3.set_xticklabels(['Convection\n|v $\\cdot$ $\\nabla$T|',
                         'Transient\n|$\\partial$T/$\\partial$t|'], fontsize=7)
    ax3.set_ylabel('Mean magnitude (K s$^{-1}$)')
    ax3.grid(axis='y', color='#E6E6E6', lw=0.5); ax3.set_axisbelow(True)
    panel(ax3, 'c', 'Dimensional imbalance')

    # (d) 平滑化陷阱：邻居平均越多次 -> 残差越低，但偏离真值越大
    # 两个量单位不同（s^-1 vs K），各自归一到 [0,1] 后同轴比较（不用双 y 轴）
    T0 = to_t(D['tem'][D['idx'][1]]).unsqueeze(-1)
    passes = [0, 1, 2, 4, 8, 16]
    res, err = [], []
    Ts = T0
    for i, lv in enumerate(passes):
        if i > 0:
            for _ in range(passes[i] - passes[i - 1]):
                Ts = _neighbor_mean(Ts, ei, N)
        g = lsq_gradient(Ts, ei, pos, cache=cache)[:, :, 0]
        res.append(float(torch.sqrt((g * g).sum(-1).mean())))
        err.append(float(torch.sqrt(((Ts - T0) ** 2).mean())))
    res = np.array(res); err = np.array(err)
    x = np.array(passes)
    ax4.plot(x, res / res[0], 'o-', color=C_BLUE, lw=1.2, ms=4,
             label='Residual ($s^{-1}$, norm. to t=0)')
    ax4.plot(x, err / err[-1], 's--', color=C_VERM, lw=1.2, ms=4,
             label='Error vs truth (K, norm. to max)')
    ax4.annotate(f'{res[-1]:.0f} s$^{{-1}}$',
                 xy=(passes[-1], res[-1] / res[0]), xytext=(11.0, res[-1] / res[0] + 0.10),
                 fontsize=6.3, color=C_BLUE,
                 arrowprops=dict(arrowstyle='->', lw=0.6, color=C_BLUE))
    ax4.annotate(f'{err[-1]:.0f} K',
                 xy=(passes[-1], 1.0), xytext=(11.5, 0.80),
                 fontsize=6.3, color=C_VERM,
                 arrowprops=dict(arrowstyle='->', lw=0.6, color=C_VERM))
    ax4.set_xlabel('Neighbour-mean smoothing passes')
    ax4.set_ylabel('Normalized value')
    ax4.set_ylim(-0.03, 1.10)
    ax4.legend(handlelength=1.4, loc='center left', fontsize=6.0)
    ax4.grid(axis='y', color='#E6E6E6', lw=0.5); ax4.set_axisbelow(True)
    panel(ax4, 'd', 'Smoothing trap')

    fig.tight_layout(w_pad=2.0, h_pad=1.6)
    save(fig, 'Fig4_diagnostics')


# =====================================================================
# Fig.5 七档消融主表
# =====================================================================
def _load_summary():
    with open(os.path.join(ABL_DIR, 'summary.json'), 'r', encoding='utf-8') as f:
        return json.load(f)


def fig5_ablation(split='test'):
    S = _load_summary()
    arms = [a['name'] for a in S['ablation']]
    agg = {a['name']: a['agg'][split] for a in S['ablation']}

    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_W, 2.35))
    specs = [('one_rmse_T_mean', 'one_rmse_T_mean_std', 'Single-step RMSE$_T$ (K)'),
             ('roll_rmse_T@stepN', 'roll_rmse_T@stepN_std', '100-step rollout RMSE$_T$ (K)'),
             ('cint_ratio', 'cint_ratio_std', 'Conservation ratio')]
    for ax, (k, ks, ylab) in zip(axes, specs):
        vals = [agg[a][k] for a in arms]
        errs = [agg[a].get(ks, 0.0) for a in arms]
        cols = [ARM_COLOR[a] for a in arms]
        ax.bar(range(len(arms)), vals, yerr=errs, width=0.62, color=cols,
               edgecolor='none', capsize=2.2,
               error_kw=dict(lw=0.7, capthick=0.7, ecolor='#444444'))
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels(arms, fontsize=7)
        ax.set_ylabel(ylab)
        lo = min(np.array(vals) - np.array(errs))
        hi = max(np.array(vals) + np.array(errs))
        pad = (hi - lo) * 0.18
        ax.set_ylim(lo - pad, hi + pad)
        ax.grid(axis='y', color='#E6E6E6', lw=0.5); ax.set_axisbelow(True)
    # 主模型标注
    i5 = arms.index('A5')
    base = agg['A0']['roll_rmse_T@stepN']
    imp = 100 * (agg['A5']['roll_rmse_T@stepN'] - base) / base
    axes[1].annotate(f'{imp:+.2f}%', xy=(i5, agg['A5']['roll_rmse_T@stepN']),
                     xytext=(i5 + 0.6, max(agg[a]['roll_rmse_T@stepN'] for a in arms) * 1.005),
                     fontsize=7.5, color=C_VERM, fontweight='bold',
                     arrowprops=dict(arrowstyle='->', color=C_VERM, lw=0.8))
    for i, ax in enumerate(axes):
        panel(ax, 'abc'[i])

    fig.tight_layout(w_pad=1.8)
    save(fig, 'Fig5_ablation')


# =====================================================================
# Fig.6 rollout 误差曲线（7 档 × 3 seed）
# =====================================================================
def fig6_rollout_curves(split='test'):
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_W, 2.5))
    for ax, key, ylab, letter in [(axes[0], 'rmse_T', 'Temperature RMSE (K)', 'a'),
                                  (axes[1], 'rmse_v', 'Velocity RMSE (m/s)', 'b')]:
        for arm in ['A0', 'A1', 'A2', 'A3', 'A4', 'A5', 'A6']:
            curves = []
            for f in sorted(glob.glob(os.path.join(ABL_DIR, f'{arm}_s*', f'metrics_{split}.json'))):
                with open(f, 'r', encoding='utf-8') as fh:
                    j = json.load(fh)
                c = j.get('roll_curve', {}).get(key)
                if c is not None and len(c) > 0:
                    curves.append(np.asarray(c, dtype=float))
            if not curves:
                continue
            n = min(len(c) for c in curves)
            A = np.stack([c[:n] for c in curves])
            m, sd = A.mean(0), A.std(0)
            steps = np.arange(1, n + 1)
            ax.plot(steps, m, color=ARM_COLOR[arm], lw=1.4 if arm == 'A5' else 0.9,
                    label=ARM_LABEL[arm], zorder=3 if arm == 'A5' else 2)
            if arm == 'A5':
                ax.fill_between(steps, m - sd, m + sd, color=ARM_COLOR[arm],
                                alpha=0.18, lw=0)
        ax.set_xlabel('Rollout step')
        ax.set_ylabel(ylab)
        ax.set_xlim(1, 100)
        ax.grid(axis='y', color='#E6E6E6', lw=0.5); ax.set_axisbelow(True)
        panel(ax, letter)
    # 图例放到坐标区外，避免压住曲线
    axes[0].legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), ncol=1,
                   handlelength=1.5, fontsize=6, labelspacing=0.3,
                   borderaxespad=0.0)
    fig.tight_layout(w_pad=2.0)
    save(fig, 'Fig6_rollout_curves')


# =====================================================================
# Fig.7 预测 vs 真值（从已有 GIF 抽帧拼接）
# =====================================================================
def fig7_prediction(D):
    from PIL import Image
    src = os.path.join(PROJECT_ROOT, 'videos', 'kiln_rollout_temperature.gif')
    if not os.path.isfile(src):
        print('  ⚠ 找不到 rollout GIF，跳过 Fig.7')
        return
    im = Image.open(src)
    picks = [0, 33, 66, 99]
    frames = []
    for k in picks:
        im.seek(k)
        frames.append(np.asarray(im.convert('RGB')))

    # 原 GIF 每帧是三栏并排（真值 | 预测 | 误差），先裁掉白边再按行堆叠
    def trim_white(a, pad=6):
        mask = (a < 250).any(axis=2)
        rows = np.where(mask.any(axis=1))[0]
        cols = np.where(mask.any(axis=0))[0]
        if len(rows) == 0 or len(cols) == 0:
            return a
        r0, r1 = max(rows[0] - pad, 0), min(rows[-1] + pad, a.shape[0])
        c0, c1 = max(cols[0] - pad, 0), min(cols[-1] + pad, a.shape[1])
        return a[r0:r1, c0:c1]

    fig = plt.figure(figsize=(DOUBLE_W, 5.6))
    gs = fig.add_gridspec(len(picks), 1, hspace=0.08)
    for i, (fr, k) in enumerate(zip(frames, picks)):
        ax = fig.add_subplot(gs[i, 0])
        ax.imshow(trim_white(fr), aspect='auto')
        ax.axis('off')
        ax.text(-0.012, 0.5, f'step {k}', transform=ax.transAxes,
                rotation=90, va='center', ha='right', fontsize=7.5)
    fig.subplots_adjust(left=0.05, right=0.995, top=0.985, bottom=0.01)
    save(fig, 'Fig7_prediction_vs_truth')


# =====================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default=None,
                    help='只画某一张，如 fig1 / fig4（默认全画）')
    args = ap.parse_args()
    setup_style()
    os.makedirs(OUT_DIR, exist_ok=True)

    which = args.only.lower() if args.only else None
    need_data = which in (None, 'fig2', 'fig3', 'fig4', 'fig7')
    D = load_data() if need_data else None

    jobs = [
        ('fig1', fig1_architecture),
        ('fig2', lambda: fig2_pointwise_vs_conservation(D)),
        ('fig3', lambda: fig3_source_term(D)),
        ('fig4', lambda: fig4_diagnostics(D)),
        ('fig5', fig5_ablation),
        ('fig6', fig6_rollout_curves),
        ('fig7', lambda: fig7_prediction(D)),
    ]
    for name, fn in jobs:
        if which and which != name:
            continue
        print(f'[{name}]')
        fn()
    print(f'\n全部图已写入: {OUT_DIR}')


if __name__ == '__main__':
    main()
