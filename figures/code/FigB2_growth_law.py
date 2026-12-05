# -*- coding: utf-8 -*-
"""
FigB2_growth_law.py —— 误差增长律与可预测时长（附录 B 图 B2）
=============================================================
数据来源：result/ablation/{ARM}_s{SEED}/metrics_test.json 的 roll_curve['rmse_T']，
         以及 result/analysis/predictive_horizon.json

四个面板：
  (a) 七档误差曲线（对数-对数），若指数发散则应为直线且上扬；实测为
      幂律 p<1 的下弯，即亚线性漂移
  (b) 分段斜率：第 1–20 / 21–60 / 61–100 步的平均 K/步，斜率递减即增速放缓
  (c) 可预测时长：误差首次超过 20 K / 50 K 的步数（换算物理秒）
  (d) 四种增长模型的决定系数对比，说明指数模型被排除

作者口径：全部数字来自 7 种子均值，不涉及单种子特例。

输出：docs/Pictures/paper_figures/FigB2_growth_law.{png,pdf}
运行：python FigB2_growth_law.py
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import curve_fit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import matplotlib.pyplot as plt                                       # noqa: E402
from _common import (ARM_COLOR, ARM_LS, ARM_LABEL, C_GREY, C_VERM,    # noqa: E402
                     DOUBLE_W, GRID, INK, PROJECT_ROOT, axis_arrows,
                     grid_y, panel, save, setup_style)

ABL = os.path.join(PROJECT_ROOT, 'result', 'ablation')
SUMJ = os.path.join(PROJECT_ROOT, 'result', 'analysis', 'predictive_horizon.json')
ARMS = ['A0', 'A1', 'A2', 'A3', 'A4', 'A5', 'A6']
SEEDS = list(range(42, 49))
DT = 0.2
WINDOWS = [(1, 20), (21, 60), (61, 100)]


def load_curve(arm):
    cs = []
    for s in SEEDS:
        p = os.path.join(ABL, f'{arm}_s{s}', 'metrics_test.json')
        if os.path.isfile(p):
            with open(p, encoding='utf-8') as f:
                cs.append(np.asarray(json.load(f)['roll_curve']['rmse_T'],
                                     dtype=float))
    return np.mean(cs, axis=0), np.std(cs, axis=0, ddof=1)


def r2(y, f):
    return 1 - float(((y - f) ** 2).sum()) / float(((y - y.mean()) ** 2).sum())


def fit_models(y):
    n = np.arange(1, len(y) + 1, dtype=float)
    A = np.column_stack([np.ones_like(n), n])
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    out = {'线性': r2(y, A @ c)}
    A2 = np.column_stack([np.ones_like(n), np.log(n)])
    c2, *_ = np.linalg.lstsq(A2, y, rcond=None)
    out['对数'] = r2(y, A2 @ c2)
    A3 = np.column_stack([np.ones_like(n), n])
    cl, *_ = np.linalg.lstsq(A3, np.log(y), rcond=None)
    out['指数'] = r2(y, np.exp(A3 @ cl))
    try:
        f = lambda x, a, p, cc: a * x ** p + cc
        pf, _ = curve_fit(f, n, y, p0=[1.0, 1.0, 0.0], maxfev=20000)
        out['幂律'] = r2(y, f(n, *pf))
    except Exception:
        out['幂律'] = float('nan')
    return out


def main():
    curves = {a: load_curve(a) for a in ARMS}
    with open(SUMJ, encoding='utf-8') as f:
        S = json.load(f)['horizon']

    setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_W, 4.4))
    fig.subplots_adjust(hspace=0.52, wspace=0.30)

    # ------------------------------------------------ (a) log-log 曲线
    ax = axes[0, 0]
    for arm in ARMS:
        m, sd = curves[arm]
        ax.plot(np.arange(1, 101), m, color=ARM_COLOR[arm], ls=ARM_LS[arm],
                lw=1.1, label=ARM_LABEL[arm], zorder=3)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Rollout step $n$')
    ax.set_ylabel(r'RMSE$_T$ (K)')
    ax.set_xlim(1, 100)
    ax.legend(loc='upper left', fontsize=6.0, handlelength=1.4,
              labelspacing=0.22, borderaxespad=0.2)
    grid_y(ax)
    axis_arrows(ax)
    panel(ax, 'a', 'Log–log error growth')

    # ------------------------------------------------ (b) 分段斜率
    ax = axes[0, 1]
    x = np.arange(len(WINDOWS))
    mk = ['o', 's', '^']
    for arm in ARMS:
        m, _ = curves[arm]
        sl = []
        for lo, hi in WINDOWS:
            nn = np.arange(lo, hi + 1, dtype=float)
            A = np.column_stack([np.ones_like(nn), nn])
            c, *_ = np.linalg.lstsq(A, m[lo - 1:hi], rcond=None)
            sl.append(c[1])
        ax.plot(x, sl, color=ARM_COLOR[arm], ls=ARM_LS[arm], lw=1.1,
                marker=mk[ARMS.index(arm) % 3], ms=4, mfc='white', mew=1.0)
    ax.set_xticks(x, [f'{lo}–{hi}' for lo, hi in WINDOWS])
    ax.set_xlabel('Rollout window (steps)')
    ax.set_ylabel('Mean slope (K / step)')
    ax.set_ylim(0, 2.1)
    grid_y(ax)
    axis_arrows(ax)
    panel(ax, 'b', 'Slope decreases with step')

    # ------------------------------------------------ (c) 可预测时长
    ax = axes[1, 0]
    wid = 0.38
    t20 = np.array([S[a]['t20'][0] for a in ARMS])
    t20e = np.array([S[a]['t20'][1] for a in ARMS])
    t50 = np.array([S[a]['t50'][0] for a in ARMS])
    t50e = np.array([S[a]['t50'][1] for a in ARMS])
    xa = np.arange(len(ARMS))
    ax.bar(xa - wid / 2, t20, wid, yerr=t20e, capsize=2.0, color=C_GREY,
           edgecolor='white', linewidth=1.2, zorder=3,
           error_kw=dict(lw=0.7, capthick=0.7, ecolor=INK), label='20 K')
    ax.bar(xa + wid / 2, t50, wid, yerr=t50e, capsize=2.0, color=C_VERM,
           edgecolor='white', linewidth=1.2, zorder=3,
           error_kw=dict(lw=0.7, capthick=0.7, ecolor=INK), label='50 K')
    ax.set_xticks(xa, ARMS)
    ax.set_ylabel('Steps to threshold')
    ax.set_ylim(0, 46)
    ax.legend(loc='upper right', ncol=2, handlelength=1.0, fontsize=6.3,
              columnspacing=1.0, borderaxespad=0.2)
    grid_y(ax)
    axis_arrows(ax)
    panel(ax, 'c', 'Predictable horizon')

    # ------------------------------------------------ (d) 模型决定系数
    ax = axes[1, 1]
    names = ['幂律', '对数', '线性', '指数']
    labels = ['Power $n^p$', 'Log', 'Linear', 'Exponential']
    mat = np.array([[fit_models(curves[a][0])[nm] for nm in names]
                    for a in ARMS])
    w = 0.19
    cols = [C_VERM, '#009E73', '#56B4E9', C_GREY]
    for j, nm in enumerate(names):
        ax.bar(np.arange(len(ARMS)) + (j - 1.5) * w, mat[:, j], w,
               color=cols[j], edgecolor='white', linewidth=0.9,
               label=labels[j], zorder=3)
    ax.set_xticks(np.arange(len(ARMS)), ARMS)
    ax.set_ylabel('$R^2$ of growth model')
    ax.set_ylim(0.55, 1.16)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=4,
              handlelength=0.9, fontsize=6.2, columnspacing=1.1,
              borderaxespad=0.0)
    grid_y(ax)
    axis_arrows(ax)
    panel(ax, 'd', 'Exponential model is rejected')

    save(fig, 'FigB2_growth_law')


if __name__ == '__main__':
    main()
