# -*- coding: utf-8 -*-
"""
Fig5_ablation.py —— 图 5 七档消融关键指标对比
==============================================
输出：../Fig5_ablation.png / .pdf

内容（test 划分，mean ± std，n = 7 seed）：
  (a) 单步温度 RMSE
  (b) 100 步 rollout 温度 RMSE（主模型 A5 相对基线改善标注）
  (c) 守恒残差比（预测场残差 / 真值场残差）

数据：result/ablation/summary.json（由 run_ablation.py 汇总生成）。

运行：
    python Fig5_ablation.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np                                                     # noqa: E402
import matplotlib.pyplot as plt                                        # noqa: E402

from _common import (ABL_DIR, ARM_COLOR, C_VERM, DOUBLE_W,             # noqa: E402
                     axis_arrows, grid_y, panel, save, setup_style)


SPECS = [
    ('one_rmse_T_mean', 'one_rmse_T_mean_std',
     'Single-step RMSE$_T$ (K)'),
    ('roll_rmse_T@stepN', 'roll_rmse_T@stepN_std',
     '100-step rollout RMSE$_T$ (K)'),
    ('cint_ratio', 'cint_ratio_std', 'Conservation ratio'),
]


def main(split='test'):
    setup_style()
    with open(os.path.join(ABL_DIR, 'summary.json'), 'r', encoding='utf-8') as f:
        S = json.load(f)
    arms = [a['name'] for a in S['ablation']]
    agg = {a['name']: a['agg'][split] for a in S['ablation']}

    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_W, 2.4))
    for ax, (k, ks, ylab) in zip(axes, SPECS):
        vals = np.array([agg[a][k] for a in arms])
        errs = np.array([agg[a].get(ks, 0.0) for a in arms])
        ax.bar(range(len(arms)), vals, yerr=errs, width=0.62,
               color=[ARM_COLOR[a] for a in arms], edgecolor='none',
               capsize=2.2,
               error_kw=dict(lw=0.7, capthick=0.7, ecolor='#444444'))
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels(arms, fontsize=7)
        ax.set_ylabel(ylab)
        lo = (vals - errs).min()
        hi = (vals + errs).max()
        pad = (hi - lo) * 0.20
        ax.set_ylim(lo - pad, hi + pad)
        grid_y(ax)
        axis_arrows(ax)

    # 主模型相对基线的改善
    i5 = arms.index('A5')
    base = agg['A0']['roll_rmse_T@stepN']
    imp = 100 * (agg['A5']['roll_rmse_T@stepN'] - base) / base
    axes[1].annotate(
        f'{imp:+.2f}%',
        xy=(i5, agg['A5']['roll_rmse_T@stepN'] + agg['A5']['roll_rmse_T@stepN_std']),
        xytext=(i5 + 0.75, max(agg[a]['roll_rmse_T@stepN'] for a in arms) * 1.02),
        fontsize=7.5, color=C_VERM, fontweight='bold',
        arrowprops=dict(arrowstyle='->', color=C_VERM, lw=0.8))

    for i, ax in enumerate(axes):
        panel(ax, 'abc'[i])

    fig.tight_layout(w_pad=2.0)
    save(fig, 'Fig5_ablation')


if __name__ == '__main__':
    main()
