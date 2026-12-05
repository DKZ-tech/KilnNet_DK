# -*- coding: utf-8 -*-
"""
Fig1_architecture.py —— 图 1：三面板方法框架示意（v2 重绘）
================================================================
输出：../Fig1_architecture.{png,pdf,svg}（600 dpi PNG）
      + 同步复制为 ../Fig01_architecture.{png,pdf,svg}（正文引用的文件名）

三面板，严格依据 manuscript_en.md 最新版 Methods 与实际代码绘制：

(a) CFD-to-graph surrogate
    真实回转窑温度场（来自 data/datapkls/train.h5 的真实一帧）+ 真实非结构
    网格局部放大（真实 pos/edge_index，非示意连线）→ Encoder → 15×Processor
    → Decoder → Integrator（u_{t+1}=u_t+Δu；A6 用 AB2）。

(b) Single-step physics-informed training (A0–A6)
    GNN backbone 产生原始增量 Δû → Integrator 得到"预测下一帧场" û_{t+1}；
    data loss 在 Δû（归一化空间）上比较；物理残差分支（A1–A3 的逐点/控制体
    残差）与有效源项分支（A4–A6 的 S_θ）都取 Integrator 之后的 û_{t+1} 作为
    输入 —— 物理分支只产生训练损失，不回写 Integrator、不参与推理。
    对应代码：train_kiln_full.py 的 compute_loss()（pred_phys_eff =
    integrator.advance(...) 之后才喂给 PhysicsResidual / SourceTerm）。

(c) Multi-step rollout training (A7)
    detach_all 与 last_only 的梯度截断位置对比；每一步的监督目标是
    "真值下一帧 − 该步实际输入状态"（而非真值减真值），噪声通过实际输入
    状态进入速度通道的目标；对应 train_kiln_full.py:277-308。

配色：三个面板各用一种低饱和度主色（蓝/橙/青绿）区分方法模块，白底细线，
避免大矩形 PPT 风格的流程图。

运行：
    python Fig1_architecture.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np                                                     # noqa: E402
import matplotlib.pyplot as plt                                        # noqa: E402
from matplotlib import patches                                         # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch         # noqa: E402
from matplotlib.collections import LineCollection                      # noqa: E402

from _common import (DOUBLE_W, FIG_DIR, setup_style, load_data,        # noqa: E402
                      kiln_cells, draw_field)

# --------------------------------------------------------- muted palette
BLUE = '#5B7FA6'    # panel (a) — CFD-to-graph surrogate
ORANGE = '#C97B4A'  # panel (b) — single-step physics-informed training
TEAL = '#4F9A8B'    # panel (c) — multi-step rollout training
INK = '#2B2B2B'
GREY = '#8C8C8C'
FAINT = '#9A9A9A'


def tint(hexcolor, alpha=0.10):
    return hexcolor, alpha


def box(ax, x, y, w, h, label, sub=None, color=BLUE, fc_alpha=0.09,
        lw=0.9, fs=6.6, sub_fs=5.6, zorder=3, ls='-'):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle='round,pad=0.28,rounding_size=0.9',
        fc=(*_hex_to_rgb(color), fc_alpha), ec=color, lw=lw, ls=ls,
        zorder=zorder))
    if sub:
        ax.text(x + w / 2, y + h / 2 + 0.9 * h / 4 + 0.15, label, ha='center',
                va='center', fontsize=fs, color=INK, zorder=zorder + 1)
        ax.text(x + w / 2, y + h / 2 - 0.45 * h, sub, ha='center', va='center',
                fontsize=sub_fs, color='#555555', zorder=zorder + 1)
    else:
        ax.text(x + w / 2, y + h / 2, label, ha='center', va='center',
                fontsize=fs, color=INK, zorder=zorder + 1)
    return (x, y, w, h)


def _hex_to_rgb(h):
    h = h.lstrip('#')
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def arrow(ax, p0, p1, color=INK, lw=0.85, style='-|>', ls='-', mscale=6.5,
          zorder=2, connectionstyle=None):
    kw = dict(arrowstyle=style, mutation_scale=mscale, lw=lw, color=color,
              shrinkA=1, shrinkB=1, zorder=zorder, linestyle=ls)
    if connectionstyle:
        kw['connectionstyle'] = connectionstyle
    ax.add_patch(FancyArrowPatch(p0, p1, **kw))


def scissors(ax, x, y, color=INK, size=1.6):
    """梯度截断标记：一个简化的 X / 断开符号，代替剪刀图标。"""
    ax.plot([x - size * 0.4, x + size * 0.4], [y - size * 0.4, y + size * 0.4],
             color=color, lw=1.3, zorder=5, solid_capstyle='round')
    ax.plot([x - size * 0.4, x + size * 0.4], [y + size * 0.4, y - size * 0.4],
             color=color, lw=1.3, zorder=5, solid_capstyle='round')
    ax.add_patch(patches.Circle((x, y), size * 0.62, fc='white', ec=color,
                                 lw=0.9, zorder=4))


# =====================================================================
# Panel (a)
# =====================================================================
def panel_a(fig, rect):
    ax = fig.add_axes(rect)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    ax.axis('off')
    ax.text(-0.012, 1.06, '(a)', transform=ax.transAxes, fontsize=10,
             fontweight='bold', va='bottom', ha='right')
    ax.text(0, 1.06, 'CFD-to-graph surrogate', transform=ax.transAxes,
             fontsize=8.3, va='bottom', ha='left', color=INK)

    # ---- real CFD temperature field on the real unstructured mesh ----
    d = load_data(frames=1)
    pos, ei, nt = d['pos'], d['ei'], d['nt']
    tem = d['tem'][0]

    mesh_ax = fig.add_axes([rect[0] + 0.012, rect[1] + 0.02,
                             rect[2] * 0.235, rect[3] * 0.92])
    mesh_ax.axis('off')
    mesh_ax.set_aspect('equal')
    mappable = draw_field(mesh_ax, pos[:, 0], pos[:, 1], tem,
                           cmap='inferno', zorder=1)
    mesh_ax.set_title('real CFD field\n(T, one frame)', fontsize=5.8,
                        color='#555555', pad=2)

    # local zoom box on the real mesh (axes-fraction box over mesh_ax)
    zoom_rect = patches.Rectangle((0.08, 0.30), 0.30, 0.26, transform=mesh_ax.transAxes,
                                   fc='none', ec=BLUE, lw=0.8, zorder=5)
    mesh_ax.add_patch(zoom_rect)

    # ---- zoomed-in REAL local graph patch (actual pos / edge_index) ----
    xr = pos[:, 0].min() + 0.08 * (pos[:, 0].max() - pos[:, 0].min())
    xr2 = pos[:, 0].min() + 0.38 * (pos[:, 0].max() - pos[:, 0].min())
    yr = pos[:, 1].min() + 0.30 * (pos[:, 1].max() - pos[:, 1].min())
    yr2 = pos[:, 1].min() + 0.56 * (pos[:, 1].max() - pos[:, 1].min())
    sel = (pos[:, 0] >= xr) & (pos[:, 0] <= xr2) & (pos[:, 1] >= yr) & (pos[:, 1] <= yr2)
    sel_idx = set(np.flatnonzero(sel).tolist())
    segs = []
    for u, v in zip(ei[0], ei[1]):
        if int(u) in sel_idx and int(v) in sel_idx:
            segs.append([pos[u], pos[v]])

    zoom_ax = fig.add_axes([rect[0] + 0.012 + rect[2] * 0.235 + 0.008, rect[1] + 0.02,
                             rect[2] * 0.14, rect[3] * 0.92])
    zoom_ax.axis('off')
    zoom_ax.set_aspect('equal')
    if segs:
        zoom_ax.add_collection(LineCollection(segs, colors=BLUE, linewidths=0.7,
                                               zorder=1, alpha=0.85))
    sub_pos = pos[sel]
    sub_nt = nt[sel]
    for is_b in (0, 1):
        m = sub_nt == is_b
        zoom_ax.scatter(sub_pos[m, 0], sub_pos[m, 1],
                         s=5.5 if is_b == 0 else 7.5,
                         c='#F2A65A' if is_b == 1 else BLUE,
                         ec='white', lw=0.25, zorder=3)
    zoom_ax.set_title('real mesh graph\n(node = cell, edge = shared face)',
                        fontsize=5.6, color='#555555', pad=2)

    arrow(ax, (25.2, 18), (29.6, 18), color=BLUE, lw=0.8)

    # ---- schematic pipeline ----
    x0 = 31.0
    bw, bh, gap = 10.4, 9.0, 1.9
    xs = [x0 + i * (bw + gap) for i in range(5)]
    labels = [('Graph', '5,066 nodes\n22,616 edges'),
              ('Encoder', 'node 12→128\nedge 3→128'),
              ('Processor', '×15 message\npassing blocks'),
              ('Decoder', 'MLP\n128→3'),
              ('Integrator', r'$u_{t+1}=u_t+\Delta u$' + '\n(AB2 for A6)')]
    for xi, (lab, sub) in zip(xs, labels):
        box(ax, xi, 10, bw, bh, lab, sub, color=BLUE)
    for i in range(4):
        arrow(ax, (xs[i] + bw + 0.15, 14.5), (xs[i + 1] - 0.15, 14.5), color=BLUE)
    arrow(ax, (xs[-1] + bw + 0.15, 14.5), (xs[-1] + bw + 4.0, 14.5), color=BLUE)
    ax.text(xs[-1] + bw + 4.6, 14.5, r'$\hat u_{t+1}$' + '\n(predicted\nnext frame)',
             ha='left', va='center', fontsize=6.3, color=INK)

    ax.text(x0, 21.3, 'forward pass (shared by inference and training)',
             fontsize=6.4, color='#555555', style='italic')


# =====================================================================
# Panel (b)
# =====================================================================
def panel_b(fig, rect):
    ax = fig.add_axes(rect)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    ax.axis('off')
    ax.text(-0.012, 1.06, '(b)', transform=ax.transAxes, fontsize=10,
             fontweight='bold', va='bottom', ha='right')
    ax.text(0, 1.06, 'Single-step physics-informed training (A0–A6)',
             transform=ax.transAxes, fontsize=8.3, va='bottom', ha='left', color=INK)

    # backbone (condensed; full detail already in panel a)
    box(ax, 2, 21, 17, 7.5, 'GNN backbone', 'Encoder→Processor×15\n→Decoder',
        color=ORANGE)
    arrow(ax, (19.3, 24.75), (23.0, 24.75), color=ORANGE)
    box(ax, 23.3, 21, 13, 7.5, r'$\Delta\hat u_t$', 'raw single-step\nincrement',
        color=ORANGE)
    arrow(ax, (36.6, 24.75), (40.3, 24.75), color=ORANGE)
    box(ax, 40.6, 21, 15, 7.5, 'Integrator', r'$\hat u_{t+1}=\hat u_t+\Delta\hat u_t$',
        color=ORANGE)

    # branch down to predicted next frame
    arrow(ax, (48.1, 20.7), (48.1, 17.2), color=ORANGE)
    ax.text(49.0, 18.8, r'$\hat u_{t+1}$ (predicted next frame)', fontsize=6.0,
             color='#555555', ha='left', va='center')

    # data loss branch (left)
    arrow(ax, (45, 16.0), (22, 11.6), color=GREY, connectionstyle='arc3,rad=-0.12')
    box(ax, 4, 7.6, 20, 7.0, 'Data loss', r'$L_{\mathrm{data}}$ vs. true $u_{t+1}$',
        color=GREY, fc_alpha=0.07)

    # physics branch (right) — sourced AFTER the Integrator, never before it
    arrow(ax, (51, 16.0), (62, 11.6), color=ORANGE, connectionstyle='arc3,rad=0.12')
    box(ax, 56, 7.6, 20, 7.0, 'Pointwise / control-volume\nresidual (A1–A3)', None,
        color=ORANGE, fs=6.0)
    box(ax, 78, 7.6, 20, 7.0, 'Effective source term\n' + r'$S_\theta$ (A4–A6)', None,
        color=ORANGE, fs=6.0)
    arrow(ax, (76, 11.1), (77.6, 11.1), color=ORANGE, lw=0.7)

    # merge into total loss
    arrow(ax, (14, 7.5), (38, 3.6), color=GREY, connectionstyle='arc3,rad=-0.1')
    arrow(ax, (66, 7.5), (46, 3.6), color=ORANGE, connectionstyle='arc3,rad=0.12')
    arrow(ax, (88, 7.5), (54, 3.6), color=ORANGE, connectionstyle='arc3,rad=0.18')
    box(ax, 38, 0.6, 24, 4.6, 'Total loss', 'EMA-normalized weighted sum',
        color=INK, fc_alpha=0.05, fs=6.3, sub_fs=5.4)

    # backprop-only feedback — explicitly does NOT touch the Integrator
    arrow(ax, (50, 5.3), (10.6, 20.8), color=INK, lw=0.9, ls=(0, (3, 2)),
          connectionstyle='arc3,rad=0.35')
    ax.text(14.5, 16.0, 'backprop: gradient only\n(never fed to Integrator\nor used at inference)',
             fontsize=5.6, color=INK, ha='left', va='center', style='italic')

    ax.text(2, 29.2,
             'physics branch reads the post-Integrator field $\\hat u_{t+1}$, not $\\Delta\\hat u_t$ or the Processor output',
             fontsize=6.0, color=ORANGE, style='italic')


# =====================================================================
# Panel (c)
# =====================================================================
def panel_c(fig, rect):
    ax = fig.add_axes(rect)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    ax.axis('off')
    ax.text(-0.012, 1.06, '(c)', transform=ax.transAxes, fontsize=10,
             fontweight='bold', va='bottom', ha='right')
    ax.text(0, 1.06, 'Multi-step rollout training (A7)', transform=ax.transAxes,
             fontsize=8.3, va='bottom', ha='left', color=INK)

    k = 4
    x0, dx = 10, 20
    xs = [x0 + j * dx for j in range(k)]
    row_y = {'detach_all': 20.5, 'last_only': 7.5}

    for row_name, y in row_y.items():
        ax.text(1.0, y, row_name, fontsize=6.6, color=TEAL, fontweight='bold',
                 ha='left', va='center')
        for j, x in enumerate(xs):
            ax.add_patch(patches.Circle((x, y), 2.1, fc=(*_hex_to_rgb(TEAL), 0.12),
                                         ec=TEAL, lw=0.9, zorder=3))
            ax.text(x, y, r'$\hat u_{%d}$' % j, fontsize=6.0, ha='center',
                     va='center', zorder=4, color=INK)
            ax.text(x, y + 3.3, 'boundary\n← reference', fontsize=4.9,
                     color='#777777', ha='center', va='center')
            if j < k - 1:
                grad = (row_name == 'detach_all') or (j == k - 2)
                arrow(ax, (x + 2.1, y), (xs[j + 1] - 2.1, y), color=TEAL,
                      lw=0.9 if grad else 0.8,
                      ls='-' if grad else (0, (2, 1.6)))
                if not grad:
                    scissors(ax, (x + xs[j + 1]) / 2, y, color=TEAL, size=1.3)
            # per-step loss marker
            show_loss = (row_name == 'detach_all') or (j == k - 1)
            if show_loss:
                ax.add_patch(patches.RegularPolygon((x, y - 4.6), 4, radius=1.5,
                                                       orientation=np.pi / 4,
                                                       fc=(*_hex_to_rgb(TEAL), 0.22),
                                                       ec=TEAL, lw=0.8, zorder=3))
                ax.text(x, y - 4.6, r'$l_%d$' % j, fontsize=5.3, ha='center',
                         va='center', zorder=4, color=INK)
                arrow(ax, (x, y - 2.1), (x, y - 3.3), color=TEAL, lw=0.7)

    # backward-gradient arrows to illustrate the actual difference
    ax.add_patch(FancyArrowPatch((xs[-1] - 1.4, 7.5 - 3.1), (xs[0] + 1.4, 7.5 - 3.1),
                                  arrowstyle='-|>', mutation_scale=6.5, lw=1.0,
                                  color=TEAL, connectionstyle='arc3,rad=-0.35',
                                  zorder=2))
    ax.text((xs[0] + xs[-1]) / 2, 7.5 - 7.2,
             'last\\_only: gradient flows back through the final step only',
             fontsize=5.4, color=TEAL, ha='center', va='center', style='italic')
    ax.text((xs[0] + xs[-1]) / 2, 20.5 + 6.6,
             'detach\\_all: every step’s loss uses only its own local gradient',
             fontsize=5.4, color=TEAL, ha='center', va='center', style='italic')

    # target-construction callout
    ax.text(x0 + (k - 1) * dx + 6.0, 7.5 - 4.6,
             r'$\Delta q_j^{\mathrm{target}}=(v^{\mathrm{true}}_{j+1}-v_{\mathrm{in},j},\ T^{\mathrm{true}}_{j+1}-T_{\mathrm{in},j})$' + '\n'
             r'$v_{\mathrm{in},j}=v_j+\epsilon_j$ (actual, possibly self-generated, input)',
             fontsize=5.6, color=INK, ha='left', va='center')


def main():
    setup_style()
    plt.rcParams['savefig.dpi'] = 600

    fig = plt.figure(figsize=(DOUBLE_W, 8.6))
    panel_a(fig, [0.055, 0.700, 0.93, 0.255])
    panel_b(fig, [0.055, 0.370, 0.93, 0.270])
    panel_c(fig, [0.055, 0.045, 0.93, 0.270])

    os.makedirs(FIG_DIR, exist_ok=True)
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(os.path.join(FIG_DIR, f'Fig1_architecture.{ext}'))
    plt.close(fig)
    print('  saved Fig1_architecture.png / .pdf / .svg')


if __name__ == '__main__':
    main()
