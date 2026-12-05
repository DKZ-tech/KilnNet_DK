# -*- coding: utf-8 -*-
"""
plot_source_term_figure.py —— 论文 Fig 3：源项可学性与物理意义（合并版）
================================================================================
把「源项可学性对比」与「源项空间分布」合并为一张图，两个 panel：

  (a) 源项可学性：线性 / 二次多项式 R² ≈ 0（源项不是状态特征的低阶函数）
      vs 气候态 R² = 0.9074（作为空间先验高度可学）。
  (b) 源项空间分布：真值积分能量残差反演出的 |S| 时均云图，
      高 |S| 区对应燃烧器火焰带（暖色高亮），证明源项对应真实物理结构。

数据口径（与 probe_source_learnability.py / diagnose_source_term.py 一致）：
  数据集 data/datapkls，train 60 帧。
  (a) 的 R² 为 probe 脚本实测：线性 0.0032 / 二次 0.0049 / 气候态 0.9074。
  (b) 的 |S| = 真值积分能量残差时均幅值（precompute_source_stats）。

用法：
  python plot_source_term_figure.py [--dataset data/datapkls] [--frames 60]
                                     [--out result/Fig3_source_term.png]
"""
import argparse
import os
import sys

import numpy as np
import h5py

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from scipy.spatial import Delaunay

from utils.source_term import precompute_source_stats

# 图 (a) 的 R² 数字（probe_source_learnability.py 实测，data/datapkls 60/20 帧）
R2_LINEAR = 0.0032
R2_QUADRATIC = 0.0049
R2_CLIMATOLOGICAL = 0.9074


def masked_triangulation(x, z, factor=3.0):
    """L 形非凸截面的安全三角剖分：剔除跨洞大三角形（与 diagnose_source_term.py 一致）。"""
    pts = np.column_stack([x, z])
    tri = Delaunay(pts)
    p0, p1, p2 = pts[tri.simplices[:, 0]], pts[tri.simplices[:, 1]], pts[tri.simplices[:, 2]]
    edges = np.vstack([np.linalg.norm(p0 - p1, axis=1),
                       np.linalg.norm(p1 - p2, axis=1),
                       np.linalg.norm(p2 - p0, axis=1)])
    med = np.median(edges)
    mask = np.any(edges > factor * med, axis=0)
    return mtri.Triangulation(x, z, tri.simplices, mask=mask)


def panel_learnability(ax):
    """(a) 源项可学性对比柱状图。"""
    models = ['Linear\n(6 features)', 'Quadratic\n(12 features)',
              'Climatological\n(spatial prior)']
    r2 = [R2_LINEAR, R2_QUADRATIC, R2_CLIMATOLOGICAL]
    colors = ['#9AA0A6', '#9AA0A6', '#0055D4']

    bars = ax.bar(models, r2, color=colors, width=0.55, edgecolor='none')
    ax.axhline(0, color='black', linewidth=0.8)
    ax.axhline(R2_CLIMATOLOGICAL, color='#0055D4', linewidth=0.8, linestyle='--', alpha=0.35)

    for b, v in zip(bars, r2):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f'{v:.3f}',
                ha='center', va='bottom', fontsize=9)

    ax.annotate('highly learnable\nas a spatial prior',
                xy=(2, R2_CLIMATOLOGICAL), xytext=(1.05, 0.62),
                arrowprops=dict(arrowstyle='->', color='#0055D4', lw=1.1),
                fontsize=8.5, color='#0055D4', ha='center')

    ax.set_ylabel('Validation $R^2$', fontsize=10)
    ax.set_ylim(0, 1.06)
    ax.set_xticks(range(3))
    ax.set_xticklabels(models, fontsize=8.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(labelsize=8.5)


def panel_field(ax, x, z, s_amp):
    """(b) 源项空间分布云图：|S| 时均幅值，inferno，高亮火焰带。"""
    tri = masked_triangulation(x, z, factor=3.0)
    cf = ax.tricontourf(tri, s_amp, levels=48, cmap='inferno')
    cb = plt.colorbar(cf, ax=ax, pad=0.02, fraction=0.046)
    cb.set_label(r'$|S|$ (W/m)', fontsize=9)
    cb.ax.tick_params(labelsize=8)

    # 标出高 |S| 区质心（火焰带）
    hi = s_amp >= np.percentile(s_amp, 90)
    cx, cz = x[hi].mean(), z[hi].mean()
    ax.scatter([cx], [cz], marker='o', s=140, facecolors='none',
               edgecolors='white', linewidths=1.6, zorder=5)
    ax.annotate('flame band\n(burner jet)', xy=(cx, cz), xytext=(cx - 0.6, cz + 2.0),
                fontsize=8.5, color='white',
                arrowprops=dict(arrowstyle='->', color='white', lw=1.1),
                ha='center', zorder=6)

    ax.set_xlabel('x — kiln axis (m)', fontsize=9)
    ax.set_ylabel('z — cross-section (m)', fontsize=9)
    ax.set_aspect('equal', adjustable='box')
    ax.tick_params(labelsize=8)


def main():
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default=os.path.join(PROJECT_ROOT, 'data', 'datapkls'))
    ap.add_argument('--split', default='train')
    ap.add_argument('--frames', type=int, default=60)
    ap.add_argument('--out', default=os.path.join(PROJECT_ROOT, 'result', 'Fig3_source_term.png'))
    ap.add_argument('--no_flip', action='store_true', help='不水平镜像（默认镜像，与 render 一致）')
    args = ap.parse_args()

    # ---- 计算真值 |S| 时均幅值 ----
    st = precompute_source_stats(args.dataset, split=args.split, max_frames=args.frames)
    S = st['S']                                   # (n, N)
    n = S.shape[0]
    with h5py.File(os.path.join(args.dataset, args.split + '.h5'), 'r') as f:
        pos = f['pos'][:]
    s_amp = np.abs(S).mean(axis=0)                # (N,) 时均 |S|

    x = pos[:, 0].copy()
    if not args.no_flip:
        x = -x                                    # 水平镜像（与 render/diagnose 一致）

    # ---- 画图：左 (a) 柱状图，右 (b) 云图 ----
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(11.2, 4.6), gridspec_kw={'width_ratios': [0.82, 1.18]})

    panel_learnability(ax_a)
    panel_field(ax_b, x, pos[:, 1], s_amp)

    # panel 标签
    ax_a.text(-0.28, 1.06, '(a)', transform=ax_a.transAxes,
              fontsize=13, fontweight='bold', va='top', ha='left')
    ax_b.text(-0.12, 1.06, '(b)', transform=ax_b.transAxes,
              fontsize=13, fontweight='bold', va='top', ha='left')

    fig.tight_layout(w_pad=1.6)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'图已保存: {args.out}')


if __name__ == '__main__':
    main()
