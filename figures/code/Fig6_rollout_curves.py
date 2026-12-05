# -*- coding: utf-8 -*-
"""
Fig6_rollout_curves.py —— 图 6 自回归 rollout 误差随步数的演化
==============================================================
输出：../Fig6_rollout_curves.png / .pdf

内容：
  (a) 温度 RMSE  vs rollout 步数（7 档 × 7 seed，阴影 ±1 std）
  (b) 速度 RMSE  vs rollout 步数

数据：result/ablation/A*_s*/metrics_{split}.json 的 roll_curve。

⚠ 图例放在画布右侧外部，不压曲线（曲线占满整个图幅）。

运行：
    python Fig6_rollout_curves.py
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np                                                     # noqa: E402
import matplotlib.pyplot as plt                                        # noqa: E402

from _common import (ABL_DIR, ARM_COLOR, ARM_LABEL, ARM_LS, DOUBLE_W,  # noqa: E402
                     axis_arrows, grid_y, panel, save, setup_style)

ARMS = ['A0', 'A1', 'A2', 'A3', 'A4', 'A5', 'A6']


def main(split='test'):
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_W, 2.6))

    for ax, key, ylab, letter in [
            (axes[0], 'rmse_T', 'Temperature RMSE (K)', 'a'),
            (axes[1], 'rmse_v', 'Velocity RMSE (m/s)', 'b')]:
        for arm in ARMS:
            curves = []
            pattern = os.path.join(ABL_DIR, f'{arm}_s*', f'metrics_{split}.json')
            for f in sorted(glob.glob(pattern)):
                with open(f, 'r', encoding='utf-8') as fh:
                    c = json.load(fh).get('roll_curve', {}).get(key)
                if c:
                    curves.append(np.asarray(c, dtype=float))
            if not curves:
                continue
            n = min(len(c) for c in curves)
            A = np.stack([c[:n] for c in curves])
            m, sd = A.mean(0), A.std(0)
            steps = np.arange(1, n + 1)
            main_arm = (arm == 'A5')
            ax.plot(steps, m, color=ARM_COLOR[arm], ls=ARM_LS[arm],
                    lw=1.6 if main_arm else 0.9,
                    zorder=3 if main_arm else 2,
                    label=ARM_LABEL[arm])
            if main_arm:
                ax.fill_between(steps, m - sd, m + sd, color=ARM_COLOR[arm],
                                alpha=0.18, lw=0)
        ax.set_xlabel('Rollout step')
        ax.set_ylabel(ylab)
        ax.set_xlim(1, 100)
        grid_y(ax)
        axis_arrows(ax)
        panel(ax, letter)

    # 图例置于 (b) 右侧画布外，避免遮挡
    axes[1].legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), ncol=1,
                   handlelength=1.5, fontsize=6.5, labelspacing=0.32,
                   borderaxespad=0.0)

    fig.tight_layout(w_pad=2.6)
    save(fig, 'Fig6_rollout_curves')


if __name__ == '__main__':
    main()
