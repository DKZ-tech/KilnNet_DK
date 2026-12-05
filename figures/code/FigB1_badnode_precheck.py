# -*- coding: utf-8 -*-
"""
FigB1_badnode_precheck.py —— 坏点主导假设的否证（附录 B 图 B1）
=============================================================
数据来源：result/bad_nodes/precheck_summary.json
（HPC 作业 6331204，A0/A1/A2 × 7 种子，100 步真实自回归 rollout，
 末 10 步平均；坏点集由**真值场**动量残差定义，top 5% = 217/4343 内部节点）

三个面板回答三个递进的问题：
  (a) 坏点上的误差比好点上**更大**吗？—— 不，反而更小
  (b) 坏点承担的平方误差**超过**其 5% 的节点份额吗？—— 没有，只有 2.1–2.6%
  (c) 物理约束引入的**劣化**有多少落在坏点上？—— A1 约 6%，A2 约 3%

输出：docs/Pictures/paper_figures/FigB1_badnode_precheck.{png,pdf}
运行：python FigB1_badnode_precheck.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import matplotlib.pyplot as plt                                       # noqa: E402
from _common import (C_BLUE, C_GREY, C_VERM, GRID, INK, DOUBLE_W,      # noqa: E402
                     PROJECT_ROOT, axis_arrows, grid_y, panel, save, setup_style)

SUMMARY = os.path.join(PROJECT_ROOT, 'result', 'bad_nodes', 'precheck_summary.json')

ARMS = ['A0', 'A1', 'A2']
C_BAD, C_GOOD = C_VERM, C_BLUE


def main():
    with open(SUMMARY, encoding='utf-8') as f:
        S = json.load(f)

    setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_W, 2.35),
                             gridspec_kw=dict(width_ratios=[1.15, 1.0, 1.05]))

    # ------------------------------------------------ (a) 坏点 vs 好点绝对误差
    ax = axes[0]
    x = np.arange(len(ARMS))
    w = 0.36
    bad = np.array([S[a]['rmse_bad5'] for a in ARMS])
    good = np.array([S[a]['rmse_good5'] for a in ARMS])

    b1 = ax.bar(x - w / 2, bad[:, 0], w, yerr=bad[:, 1], capsize=2.2,
                color=C_BAD, edgecolor='white', linewidth=1.2,
                error_kw=dict(lw=0.7, capthick=0.7, ecolor=INK),
                label='bad nodes (top 5%)', zorder=3)
    b2 = ax.bar(x + w / 2, good[:, 0], w, yerr=good[:, 1], capsize=2.2,
                color=C_GOOD, edgecolor='white', linewidth=1.2,
                error_kw=dict(lw=0.7, capthick=0.7, ecolor=INK),
                label='good nodes (95%)', zorder=3)

    for bars, vals in ((b1, bad[:, 0]), (b2, good[:, 0])):
        for bb, v in zip(bars, vals):
            ax.text(bb.get_x() + bb.get_width() / 2, v + 4, f'{v:.0f}',
                    ha='center', va='bottom', fontsize=6.5, color=INK)

    ax.set_xticks(x, ARMS)
    ax.set_ylabel(r'Rollout RMSE$_T$ at step 100 (K)')
    ax.set_ylim(0, 132)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=2,
              handlelength=1.0, columnspacing=1.2, borderaxespad=0.0,
              fontsize=6.5)
    grid_y(ax)
    axis_arrows(ax)
    panel(ax, 'a', 'Bad vs. good node error')

    # --------------------------------- (b) 坏点承担的平方误差 vs 其节点份额
    ax = axes[1]
    share = np.array([S[a]['share_bad5'] for a in ARMS])
    node_share = S['_node_share_pct']
    ax.axhline(node_share, color=C_BAD, ls=(0, (3, 1.6)), lw=1.0, zorder=2)
    ax.text(2.42, node_share, f'{node_share:.1f}% (= node share)',
            ha='right', va='bottom', fontsize=6.5, color=C_BAD)

    ax.errorbar(x, share[:, 0], yerr=share[:, 1], fmt='o', ms=5.5,
                mfc=C_GOOD, mec='white', mew=1.0, ecolor=INK, elinewidth=0.7,
                capsize=2.2, capthick=0.7, zorder=4)
    for xi, s in zip(x, share):
        ax.text(xi, s[0] + s[1] + 0.35, f'{s[0]:.1f}', ha='center',
                va='bottom', fontsize=6.5, color=INK)
    ax.set_xticks(x, ARMS)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0, 6.6)
    ax.set_ylabel('Share of squared error (%)')
    grid_y(ax)
    axis_arrows(ax)
    panel(ax, 'b', 'Bad-node share of error')

    # ---------------------------------------- (c) 劣化归因（对照 A0，汇总口径）
    ax = axes[2]
    arms_c = ['A1', 'A2']
    y = np.arange(len(arms_c))[::-1]
    bad_c = np.array([S['attrib'][a]['share_bad_pct'] for a in arms_c])
    good_c = np.array([S['attrib'][a]['share_good_pct'] for a in arms_c])

    ax.barh(y, bad_c, height=0.5, color=C_BAD, edgecolor='white',
            linewidth=1.5, label='bad nodes (5%)', zorder=3)
    ax.barh(y, good_c, left=bad_c, height=0.5, color=C_GOOD,
            edgecolor='white', linewidth=1.5, label='good nodes (95%)', zorder=3)

    for yi, b, g in zip(y, bad_c, good_c):
        # 坏点段只有 3–6 个百分点宽，白字放不进去；改为段上方标注
        ax.text(b / 2, yi + 0.34, f'{b:.1f}%', ha='center', va='bottom',
                fontsize=6.5, color=C_BAD, fontweight='bold')
        ax.text(b + g / 2, yi, f'{g:.1f}%', ha='center', va='center',
                fontsize=7.0, color='white', fontweight='bold')

    ax.set_yticks(y, [f'{a} vs A0' for a in arms_c])
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.55, 1.55)
    ax.set_xlabel('Share of DEGRADATION relative to A0 (%)')
    # legend 放在两根条形之间的空白行（y in (0.25, 0.75)），避开标题与面板字母
    ax.legend(loc='center', bbox_to_anchor=(0.62, 0.5), ncol=2,
              handlelength=1.0, columnspacing=1.0, borderaxespad=0.0,
              fontsize=6.3)
    ax.grid(axis='x', color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0, pad=4)
    panel(ax, 'c', 'Where the loss falls')

    fig.subplots_adjust(wspace=0.42)
    save(fig, 'FigB1_badnode_precheck')


if __name__ == '__main__':
    main()
