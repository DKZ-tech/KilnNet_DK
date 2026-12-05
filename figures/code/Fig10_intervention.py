# -*- coding: utf-8 -*-
"""
Fig10_intervention.py —— 干预实验：定向抑制高梯度区并不优于等量随机扰动
=====================================================================
输出：../Fig10_intervention.png / .pdf

命题：
  3.3 节报告梯度比与末段误差相关（r = +0.64），但相关不等于因果。
  本图给出干预检验：在 rollout 中对选定节点施加局部阻尼（平滑），
  比较三种选点策略——高梯度节点、低梯度节点、随机节点。

  结论（对本图要说明的事）：若梯度放大处于因果路径上，则 high 组
  应显著优于另两组；实测 random 组在 9/9 组配置中均优于 high 组，
  平均领先 7.8（A0）与 13.7（A6）个百分点。因此梯度放大更可能是
  伴随现象，而非可被定向抑制的因果驱动量。

  (a) A0：三种策略 × 九组（frac, alpha）的末段误差相对变化
  (b) A6：同 (a)
  (c) 匹配对照：同一 (frac, alpha) 下三策略并列，直接看排序

数据：result/intervention/{A0,A6}_s42.json（intervene_gradient.py 生成）

运行：
    python Fig10_intervention.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np                                                     # noqa: E402
import matplotlib.pyplot as plt                                        # noqa: E402

from _common import (C_BLUE, C_GREY, C_GREEN, C_VERM, DOUBLE_W,       # noqa: E402
                     PROJECT_ROOT, axis_arrows, grid_y, panel, save,
                     setup_style)

INT_DIR = os.path.join(PROJECT_ROOT, 'result', 'intervention')
POLICIES = ['high', 'low', 'random']
POL_LABEL = {'high': 'high-gradient nodes', 'low': 'low-gradient nodes',
             'random': 'random nodes (equal count)'}
POL_COLOR = {'high': C_VERM, 'low': C_BLUE, 'random': C_GREEN}
FRACS = [0.05, 0.10, 0.20]
ALPHAS = [0.2, 0.5, 0.8]


def _load(arm):
    """读入某档全部已完成的种子，返回 (均值, 标准差, 基线均值, 种子列表)。

    逐 (策略, frac, alpha) 单元在种子上取均值；标准差用于误差棒。
    若只有 seed 42，行为与旧版一致（标准差为 0）。
    """
    import glob
    paths = sorted(glob.glob(os.path.join(INT_DIR, f'{arm}_s*.json')))
    paths = [p for p in paths if not p.endswith('summary.json')]
    if not paths:
        raise FileNotFoundError(f'{INT_DIR} 下没有 {arm}_s*.json；'
                                f'请先跑 hpc/intervention_multiseed.sbatch')

    acc, bases = [], []
    for p in paths:
        with open(p, 'r', encoding='utf-8') as f:
            d = json.load(f)
        if 'interventions' not in d:
            continue
        rows = d['interventions']
        bases.append(float(d['baseline']['late']))
        cells = {}
        for pol in POLICIES:
            cells[pol] = np.array([
                [next(r['delta_pct'] for r in rows
                      if r['policy'] == pol and abs(r['frac'] - fr) < 1e-6
                      and abs(r['alpha'] - al) < 1e-6)
                 for al in ALPHAS] for fr in FRACS])
        acc.append(cells)

    if not acc:
        raise FileNotFoundError(f'{arm} 的 JSON 均不含 interventions 字段')
    mean = {pol: np.mean([c[pol] for c in acc], axis=0) for pol in POLICIES}
    sd = {pol: np.std([c[pol] for c in acc], axis=0, ddof=1)
          if len(acc) > 1 else np.zeros_like(mean[pol]) for pol in POLICIES}
    # 逐种子的配对差值，供 (c) 面板精确计数（不能对均值计数再乘种子数）
    per_seed = [[c['random'] - c['high'] for c in acc]]
    return mean, sd, float(np.mean(bases)), len(acc), np.stack(per_seed[0])


def main():
    setup_style()
    data = {}
    for arm in ('A0', 'A6'):
        data[arm] = _load(arm)

    fig = plt.figure(figsize=(DOUBLE_W, 2.85))
    gs = fig.add_gridspec(1, 3, wspace=0.30, width_ratios=[1, 1, 1.25],
                          left=0.068, right=0.985, top=0.855, bottom=0.175)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]

    xloc = np.arange(len(FRACS) * len(ALPHAS))
    xlabels = [f'{fr:.2f}\n{al:.1f}' for fr in FRACS for al in ALPHAS]
    w = 0.26

    # ---------------- (a)(b) 分档柱状图 ----------------
    for ax, arm, letter in [(axes[0], 'A0', 'a'), (axes[1], 'A6', 'b')]:
        d, sd, base, nseed, _ = data[arm]
        for k, pol in enumerate(POLICIES):
            v = d[pol].reshape(-1)
            e = sd[pol].reshape(-1)
            ax.bar(xloc + (k - 1) * w, v, width=w, color=POL_COLOR[pol],
                   yerr=e if nseed > 1 else None, capsize=1.4,
                   error_kw=dict(lw=0.6, capthick=0.6, ecolor='#333333'),
                   edgecolor='none', label=POL_LABEL[pol], zorder=3)
        ax.axhline(0, color='#333333', lw=0.8)
        ax.set_xticks(xloc)
        ax.set_xticklabels(xlabels, fontsize=5.4)
        ax.set_xlabel('damped fraction / strength $\\alpha$', fontsize=7)
        ax.set_ylabel('$\\Delta$ late RMSE (%)' if arm == 'A0' else '',
                      fontsize=7)
        sub = f'n={nseed}' if nseed > 1 else 'seed 42'
        ax.set_title(f'{ARM_TITLE[arm]} ({base:.0f} K, {sub})',
                     fontsize=7.0, pad=11)
        ax.tick_params(axis='y', labelsize=6.5)
        grid_y(ax)
        axis_arrows(ax)
        panel(ax, letter)

    axes[0].legend(fontsize=6.0, loc='lower left', handlelength=1.1,
                   labelspacing=0.25, borderpad=0.2, framealpha=0.9,
                   frameon=True, edgecolor='#CCCCCC')

    # ---------------- (c) 匹配对照：random 减 high ----------------
    ax = axes[2]
    n_pairs = 0
    n_win = 0
    for arm, mk, col, lbl in [('A0', 'o', C_GREY, 'A0'),
                              ('A6', 's', C_VERM, 'A6')]:
        d, sd, _, nseed, per_seed = data[arm]
        diff = (d['random'] - d['high']).reshape(-1)
        # 差值的不确定度：两策略各自标准差的方和根（保守，忽略相关性）
        diff_sd = np.sqrt((sd['random'] ** 2 + sd['high'] ** 2)).reshape(-1)
        ax.errorbar(xloc, diff, yerr=diff_sd if nseed > 1 else None,
                    marker=mk, ls='none', ms=3.8, color=col, label=lbl,
                    elinewidth=0.6, capsize=1.4, zorder=3)
        # 逐种子计数：per_seed 形状 (n_seed, 3, 3)，负数代表 random 更优
        n_pairs += int(per_seed.size)
        n_win += int((per_seed < 0).sum())
    ax.axhline(0, color='#333333', lw=0.8)
    ax.fill_between([xloc.min() - 0.6, xloc.max() + 0.6], -40, 0,
                    color=C_GREEN, alpha=0.07, lw=0)
    ax.set_xticks(xloc)
    ax.set_xticklabels(xlabels, fontsize=5.4)
    ax.set_xlim(xloc.min() - 0.6, xloc.max() + 0.6)
    ax.set_xlabel('damped fraction / strength $\\alpha$', fontsize=7)
    ax.set_ylabel('$\\Delta$RMSE (random) $-$ (high)  [%]', fontsize=7)
    ax.set_title(f'random beats high: {n_win}/{n_pairs}', fontsize=7.0,
                 pad=11)
    ax.tick_params(axis='y', labelsize=6.5)
    grid_y(ax)
    axis_arrows(ax)
    panel(ax, 'c')
    ax.legend(fontsize=6.4, loc='lower left', handlelength=1.0,
              labelspacing=0.3, borderpad=0.25)
    ax.text(0.97, 0.94, 'negative = random smoothing\nreduces error more',
            transform=ax.transAxes, fontsize=5.9, ha='right', va='top',
            color='#444444')

    save(fig, 'Fig06_intervention')


ARM_TITLE = {'A0': 'A0 data-only', 'A6': 'A6 +AB2'}

if __name__ == '__main__':
    main()
