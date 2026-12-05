# -*- coding: utf-8 -*-
"""
Fig9_gradient_field.py —— 图 9 梯度偏差的空间分布
=================================================
输出：../Fig9_gradient_field.png / .pdf

命题：
  图 8 说明 rollout 中预测场的梯度被**放大**而非抹平。本图回答"放大发生在哪"。

  (a) A0（基线）第 99 步的逐节点 |∇T|_pred / |∇T|_true
  (b) A6（AB2，误差最高）同一指标

  两图共用对数色标。若梯度偏差是弥散的，整幅图应均匀偏红；
  若集中在特定结构，则应在该处出现局部热点。

数据：result/smoothness_fields/<arm>_s42_step099.npz
      （由 diagnose_smoothness.py --dump_dir 生成）

运行：
    python Fig9_gradient_field.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np                                                     # noqa: E402
import matplotlib.pyplot as plt                                        # noqa: E402
import matplotlib.tri as mtri                                          # noqa: E402
from matplotlib.colors import LogNorm                                  # noqa: E402

from _common import (DOUBLE_W, PROJECT_ROOT, axis_arrows, cell_values,  # noqa: E402
                     draw_cells, kiln_cells, panel, save, setup_style)

FIELD_DIR = os.path.join(PROJECT_ROOT, 'result', 'smoothness_fields')


def _cmap():
    """RdYlBu_r 的变体：把中段的近白色换成浅灰。

    原色标在 ratio≈1（值约 1）处接近纯白，与画布背景同色，看起来像
    "数据缺失的断带"。实际上那里是为数不少的单元真的取值为 1。
    改成浅灰后，读者能一眼分辨"值为 1"与"没有数据"。
    """
    from matplotlib.colors import LinearSegmentedColormap
    import matplotlib as mpl
    base = mpl.colormaps['RdYlBu_r']
    xs = np.linspace(0, 1, 256)
    rgb = base(xs)[:, :3]
    lum = rgb.mean(axis=1)
    rgb[lum > 0.93] = np.array([0.78, 0.79, 0.80])
    return LinearSegmentedColormap.from_list('rdylbu_nogrey_white', rgb)


def _load(arm, step=99):
    f = os.path.join(FIELD_DIR, f'{arm}_s42_step{step:03d}.npz')
    d = np.load(f)
    pos = d['pos'].reshape(-1, 2)
    ratio = d['grad_pred'] / np.maximum(d['grad_true'], 1e-9)
    return pos[:, 0], pos[:, 1], ratio, d['inner']


def main():
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_W, 2.9),
                             gridspec_kw={'wspace': 0.16})

    norm = LogNorm(vmin=0.3, vmax=30.0)
    im = None
    for ax, arm, letter, title in [(axes[0], 'A0', 'a', 'A0 (data-only)'),
                                   (axes[1], 'A6', 'b', 'A6 (AB2)')]:
        x, z, ratio, inner = _load(arm, 99)
        # 直接画 CFD 的真实单元（不是 Delaunay）：边界严格等于真实截面，
        # 既不外溢也不留白缝。逐单元取内部节点均值，避免边界那一圈
        # （比值恒为 1）把外轮廓染成淡色。
        rings, (xd, zd) = kiln_cells(x, z)
        cval = cell_values(rings, ratio, inner, xd, zd)
        im = draw_cells(ax, rings, xd, zd, cval, cmap=_cmap(), norm=norm,
                        zorder=1)

        ax.set_aspect('equal')
        ax.set_xlabel('$x$ (m)')
        if ax is axes[0]:
            ax.set_ylabel('$z$ (m)')
        else:
            ax.set_yticks([])
        ax.tick_params(labelsize=6.5)
        ax.set_title(title, fontsize=7.5, pad=3)
        for s in ('top', 'right', 'left', 'bottom'):
            ax.spines[s].set_visible(False)
        panel(ax, letter)

    cax = fig.add_axes([0.92, 0.18, 0.014, 0.68])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r'$|\nabla T|_{\mathrm{pred}}\ /\ |\nabla T|_{\mathrm{true}}$'
                 '   at step 99', fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    cb.outline.set_linewidth(0.4)

    fig.subplots_adjust(left=0.07, right=0.90, top=0.88, bottom=0.16)
    save(fig, 'Fig9_gradient_field')


if __name__ == '__main__':
    main()
