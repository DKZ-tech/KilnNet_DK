# -*- coding: utf-8 -*-
"""
FigB3_training_dynamics.py -- B 系列展开训练的验证损失曲线
(a) B3(k=2, batch=4) 与同批大小对照 B3c；(b) B5(k=8, batch=1) 与对照 B5c。
B5 按最优 checkpoint 是否出现在 300 轮前自动分组，不手写种子编号。
注意：k>1 时训练/验证损失为 k 步平均，不可与 k=1 的损失数值直接比较，
本图只比较曲线形状与停止轮次。
数据：result/b_curves.csv（由 ~/hpc/logs/kiln-bser-*.out 解析而来）。
"""
import csv
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import *  # noqa: F401,F403
from matplotlib.lines import Line2D

CSV = os.path.join(PROJECT_ROOT, 'result', 'b_curves.csv')
SEEDS = [42, 43, 44, 45, 46, 47, 48]
EARLY_CUT = 300


def load():
    d = defaultdict(lambda: ([], []))
    with open(CSV, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['val_loss'] == '':
                continue
            k = (r['arm'], int(r['seed']))
            d[k][0].append(int(r['epoch']))
            d[k][1].append(float(r['val_loss']))
    return d


def draw_ctrl(ax, d, arm):
    for s in SEEDS:
        if (arm, s) in d:
            ax.plot(*d[(arm, s)], color=C_GREY, lw=0.6, alpha=0.6, zorder=1)


def main():
    setup_style()
    d = load()
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_W, 2.9), sharey=True)

    ax = axes[0]
    draw_ctrl(ax, d, 'B3c')
    for s in SEEDS:
        ax.plot(*d[('B3', s)], color=C_VERM, lw=1.0, alpha=0.85, zorder=2)
    ax.set_xlim(0, 330)
    panel(ax, 'a', 'B3 (k=2, batch=4) vs B3c')
    ax.legend(handles=[Line2D([0], [0], color=C_VERM, lw=1.2, label='B3 (k=2)'),
                       Line2D([0], [0], color=C_GREY, lw=1.0, label='B3c (k=1)')],
              loc='center right', bbox_to_anchor=(1.0, 0.45))

    ax = axes[1]
    draw_ctrl(ax, d, 'B5c')
    groups = {'early': [], 'long': []}
    for s in SEEDS:
        ep, vl = d[('B5', s)]
        best_ep = ep[vl.index(min(vl))]
        g = 'early' if best_ep < EARLY_CUT else 'long'
        groups[g].append(s)
        ax.plot(ep, vl, color=C_BLUE if g == 'early' else C_VERM,
                lw=1.0, alpha=0.85, zorder=2)
    ax.set_xlim(0, 620)
    panel(ax, 'b', 'B5 (k=8, batch=1) vs B5c')
    ax.legend(handles=[
        Line2D([0], [0], color=C_BLUE, lw=1.2,
               label='B5 early best (n=%d)' % len(groups['early'])),
        Line2D([0], [0], color=C_VERM, lw=1.2,
               label='B5 late best (n=%d)' % len(groups['long'])),
        Line2D([0], [0], color=C_GREY, lw=1.0, label='B5c (k=1)')],
        loc='upper right')

    for ax in axes:
        ax.set_yscale('log')
        ax.set_ylim(0.1, 100)
        ax.set_xlabel('Epoch')
        grid_y(ax)
        axis_arrows(ax)
    axes[0].set_ylabel('Validation loss')
    fig.tight_layout(w_pad=1.5)
    save(fig, 'FigB3_training_dynamics')
    print('B5 groups:', groups)
    for s in SEEDS:
        print('B3 seed', s, 'last val epoch', max(d[('B3', s)][0]))


if __name__ == '__main__':
    main()
