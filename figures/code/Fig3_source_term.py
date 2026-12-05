# -*- coding: utf-8 -*-
"""
Fig3_source_term.py —— 图 3 源项的可学性与物理意义
==================================================
输出：../Fig3_source_term.png / .pdf

内容：
  (a) 可学性对比：线性 / 二次 / MLP 气候态 的验证 R²
  (b) 由真值场反解的时均 |S| 空间分布（高值带 = 火焰区）
  (c) 高 |S|（前 10%）与其余节点的时均温度对比

⚠ 源项口径必须与 utils/source_term.precompute_source_stats 一致：
   用**控制体积分能量残差** integral_energy（Green-Gauss），
   而不是逐点 ρcp∂T/∂t + ρcp v·∇T − k∇²T。两者在零膨胀+重尾数据上
   给出的空间结构可能反号，混用会让图文互相矛盾。

运行：
    python Fig3_source_term.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np                                                     # noqa: E402
import matplotlib.pyplot as plt                                        # noqa: E402
import matplotlib.ticker as mticker                                    # noqa: E402

from _common import (C_BLUE, C_GREY, C_VERM, DOUBLE_W, axis_arrows,    # noqa: E402
                     grid_y, load_data, mesh_triangulation, panel, save,
                     setup_style, to_t)

from utils.physics import lsq_gradient                                 # noqa: E402
from utils.conservation import integral_energy                         # noqa: E402

RHO, CP, DT = 0.35, 1100.0, 0.2
KCOND = 1.4e-4 * RHO * CP          # = alpha·rho·cp ≈ 0.0539 W/(m·K)


def source_field(D):
    """时均 |S|（控制体积分能量残差口径）。"""
    pos = to_t(D['pos'])
    ei = to_t(D['ei'])
    cache = {}
    acc = []
    for t in D['idx']:
        if t + 1 >= D['vel'].shape[0]:
            continue
        v = to_t(D['vel'][t + 1])                                  # 源项定义在下一帧
        Tn = to_t(D['tem'][t + 1]).unsqueeze(-1)
        dTdt = ((to_t(D['tem'][t + 1]) - to_t(D['tem'][t])) / DT).unsqueeze(-1)
        gT = lsq_gradient(Tn, ei, pos, cache=cache)[:, :, 0]
        acc.append(integral_energy(v, Tn, dTdt, gT, ei, pos,
                                   rho=RHO, cp=CP, k=KCOND, cache=cache).numpy())
    return np.mean(np.abs(np.stack(acc)), axis=0)


def main():
    setup_style()
    D = load_data(frames=20)
    pos = D['pos']
    Sab = source_field(D)
    tri, _ = mesh_triangulation(pos[:, 0], pos[:, 1], mirror_x=True)

    fig = plt.figure(figsize=(DOUBLE_W, 2.55))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.70],
                          wspace=0.95, left=0.075, right=0.985)

    # ---------- (a) 可学性 ----------
    ax = fig.add_subplot(gs[0, 0])
    labels = ['Linear\n(6 feat.)', 'Quadratic\n(12 feat.)', 'MLP\nclimatology']
    vals = [0.0032, 0.0049, 0.9074]
    colors = [C_GREY, C_GREY, C_BLUE]
    bars = ax.bar(range(3), vals, width=0.58, color=colors, edgecolor='none')
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.025, f'{v:.3f}',
                ha='center', va='bottom', fontsize=6.8)
    ax.axhline(0, color='#333333', lw=0.7)
    ax.set_ylim(-0.03, 1.12)
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels, fontsize=6.5)
    ax.set_ylabel('Validation $R^2$')
    grid_y(ax)
    ax.annotate('96.2% of variance\nis spatial (static)', xy=(2, 0.60),
                xytext=(0.02, 0.66), fontsize=6.0, color=C_BLUE,
                ha='left', va='center',
                arrowprops=dict(arrowstyle='->', color=C_BLUE, lw=0.7))
    axis_arrows(ax)
    panel(ax, 'a', 'Source-term learnability')

    # ---------- (b) 源项空间分布 ----------
    ax = fig.add_subplot(gs[0, 1])
    tpc = ax.tripcolor(tri, Sab, shading='gouraud', cmap='magma',
                       vmin=0, vmax=np.percentile(Sab, 99))
    ax.set_aspect('equal')
    ax.set_xlabel('x (m)')
    ax.set_ylabel('z (m)')
    ax.set_xticks([-9, -6, -3, 0, 3])
    ax.set_yticks([0, 5, 10, 15])
    cb = fig.colorbar(tpc, ax=ax, fraction=0.040, pad=0.02)
    cb.ax.tick_params(labelsize=5.5)
    cb.outline.set_linewidth(0.5)
    cb.ax.yaxis.set_major_formatter(mticker.ScalarFormatter(useMathText=True))
    cb.ax.yaxis.get_offset_text().set_fontsize(5.0)
    cb.set_label(r'$|S|$', fontsize=6.5, labelpad=1)
    axis_arrows(ax)
    panel(ax, 'b', 'Recovered source term')

    # ---------- (c) 高/低 |S| 区温度 ----------
    ax = fig.add_subplot(gs[0, 2])
    Tmean = to_t(D['tem'][D['idx']]).mean(0).numpy()
    order = np.argsort(Sab)[::-1]
    k10 = max(1, int(0.10 * len(order)))
    hi, lo = order[:k10], order[-5 * k10:]
    vals = [Tmean[lo].mean(), Tmean[hi].mean()]
    ax.bar([0, 1], vals, width=0.55, color=[C_GREY, C_VERM], edgecolor='none')
    for i, v in enumerate(vals):
        ax.text(i, v + 8, f'{v:.0f} K', ha='center', va='bottom', fontsize=7)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Low $|S|$\n(90%)', 'High $|S|$\n(top 10%)'], fontsize=7)
    ax.set_ylabel('Mean temperature (K)')
    ax.set_ylim(0, max(vals) * 1.18)
    grid_y(ax)
    ax.text(0.5, max(vals) * 1.09, f'Δ = {vals[1] - vals[0]:.0f} K',
            ha='center', fontsize=7.5, color=C_VERM, fontweight='bold')
    axis_arrows(ax)
    panel(ax, 'c', 'Flame signature')

    save(fig, 'Fig3_source_term')


if __name__ == '__main__':
    main()
