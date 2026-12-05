# -*- coding: utf-8 -*-
"""
Fig8_gradient_diagnosis.py —— 图 8 rollout 期间梯度保持度与误差的关系
=====================================================================
输出：../Fig8_gradient_diagnosis.png / .pdf

命题：
  本文最初的机制假说是"物理约束把预测推得过平滑"。本图直接检验它，
  结论相反——预测场梯度始终**高于**真值（比值 > 1），且随 rollout 单调放大。

  (a) |∇T|_pred / |∇T|_true 随 rollout 步数的演化（7 档 × 7 seed，阴影 ±1 std）
      → 全部在 1 以上，第 100 步约 1.8–2.2
  (b) 第 40–60 步的平均梯度比 vs 第 90–100 步的 RMSE
      → 单点 r = 0.64（n=49），档位均值 r = 0.93；同批同口径的单步 RMSE 只有 r = 0.23

数据：result/smoothness/A*_s*.json（由 diagnose_smoothness.py 生成）

运行：
    python Fig8_gradient_diagnosis.py
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np                                                     # noqa: E402
import matplotlib.pyplot as plt                                        # noqa: E402

from _common import (ARM_COLOR, ARM_LABEL, ARM_LS, DOUBLE_W,          # noqa: E402
                     PROJECT_ROOT, axis_arrows, grid_y, panel, save,
                     setup_style)

ARMS = ['A0', 'A1', 'A2', 'A3', 'A4', 'A5', 'A6']
SMOOTH_DIR = os.path.join(PROJECT_ROOT, 'result', 'smoothness')
ABL_DIR = os.path.join(PROJECT_ROOT, 'result', 'ablation')


def _load_runs():
    """返回 {tag: {'ratio': ndarray, 'rmse': ndarray, 'step1': float}}"""
    runs = {}
    for f in sorted(glob.glob(os.path.join(SMOOTH_DIR, '*.json'))):
        with open(f, 'r', encoding='utf-8') as fh:
            d = json.load(fh)
        rows = d.get('rows') or []
        if not rows:
            continue
        runs[d['tag']] = {
            'arm': d['tag'].split('_')[0],
            'ratio': np.array([r['ratio'] for r in rows], dtype=float),
            'rmse': np.array([r['rmse_T'] for r in rows], dtype=float),
        }
    return runs


def _pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.std() == 0 or y.std() == 0:
        return float('nan')
    return float(np.corrcoef(x, y)[0, 1])


def main():
    setup_style()
    runs = _load_runs()
    if not runs:
        print('未找到 result/smoothness/*.json，请先跑 diagnose_smoothness.py')
        return

    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_W, 2.7))

    # ---------------- (a) 梯度比随步数演化 ----------------
    ax = axes[0]
    for arm in ARMS:
        sel = [r['ratio'] for r in runs.values() if r['arm'] == arm]
        if not sel:
            continue
        n = min(len(x) for x in sel)
        A = np.stack([x[:n] for x in sel])
        m, sd = A.mean(0), A.std(0)
        steps = np.arange(1, n + 1)
        hi = (arm == 'A0')
        ax.plot(steps, m, color=ARM_COLOR[arm], lw=1.8 if hi else 0.9,
                ls=ARM_LS[arm], zorder=3 if hi else 2, label=ARM_LABEL[arm])
        ax.fill_between(steps, m - sd, m + sd, color=ARM_COLOR[arm],
                        alpha=0.16 if hi else 0.0, lw=0)
    ax.axhline(1.0, color='#444444', lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.annotate('no change in gradient', xy=(52, 1.0), xytext=(52, 1.06),
                fontsize=6.2, color='#444444', ha='center',
                arrowprops=dict(arrowstyle='-', lw=0.5, color='#444444'))
    ax.set_xlabel('Rollout step')
    ax.set_ylabel(r'$|\nabla T|_{\mathrm{pred}}\ /\ |\nabla T|_{\mathrm{true}}$')
    ax.set_xlim(1, 100)
    ax.set_ylim(0.95, 2.35)
    grid_y(ax)
    axis_arrows(ax)
    panel(ax, 'a')

    # ---------------- (b) 梯度比 vs 最终误差 ----------------
    ax = axes[1]
    for arm in ARMS:
        pts = [(r['ratio'][39:60].mean(), r['rmse'][89:].mean())
               for r in runs.values() if r['arm'] == arm]
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.scatter(xs, ys, s=22, color=ARM_COLOR[arm], edgecolor='white',
                   linewidth=0.5, zorder=3, label=ARM_LABEL[arm])
        ax.scatter([np.mean(xs)], [np.mean(ys)], s=52, marker='D',
                   color=ARM_COLOR[arm], edgecolor='white', linewidth=0.7,
                   zorder=4)

    allx = [r['ratio'][39:60].mean() for r in runs.values()]
    ally = [r['rmse'][89:].mean() for r in runs.values()]
    r_pt = _pearson(allx, ally)

    arm_x = [np.mean([r['ratio'][39:60].mean() for r in runs.values()
                      if r['arm'] == a]) for a in ARMS if any(
        r['arm'] == a for r in runs.values())]
    arm_y = [np.mean([r['rmse'][89:].mean() for r in runs.values()
                      if r['arm'] == a]) for a in ARMS if any(
        r['arm'] == a for r in runs.values())]
    r_arm = _pearson(arm_x, arm_y)

    # 图内标注相关系数（不用图例里的文字，避免与散点混淆）
    ax.text(0.03, 0.96,
            f'per-run $r$ = {r_pt:+.2f}\nper-arm $r$ = {r_arm:+.2f}\n(n = {len(allx)})',
            transform=ax.transAxes, va='top', ha='left', fontsize=6.6,
            bbox=dict(boxstyle='round,pad=0.35', fc='white', ec='#BBBBBB',
                      lw=0.5, alpha=0.95))
    ax.set_xlabel(r'Mean $|\nabla T|$ ratio, steps 40–60')
    ax.set_ylabel('Temperature RMSE at step 90–100 (K)')
    ax.tick_params(labelsize=7)
    grid_y(ax)
    axis_arrows(ax)
    panel(ax, 'b')

    axes[1].legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), ncol=1,
                   handlelength=1.2, fontsize=6.4, labelspacing=0.30,
                   borderaxespad=0.0, scatterpoints=1)

    fig.tight_layout(w_pad=2.6)
    save(fig, 'Fig8_gradient_diagnosis')


if __name__ == '__main__':
    main()
