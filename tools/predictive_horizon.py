#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
predictive_horizon.py —— 可预测时长、误差增长律与多重比较校正
================================================================
只用已有 49 次运行（7 档 × 7 种子）的 roll_curve，不训练任何模型。

回答三个问题：
  1. **可预测时长**：误差首次超过 20 K / 50 K 是第几步？（换算成物理秒）
     这是把"100 步误差 100 K"翻译成工程可用指标的关键一步。
  2. **增长律**：误差随步数是指数发散还是线性漂移？分别拟合线性与指数
     模型并比较 R²。若线性胜出，说明失效模式是稳定漂移而非发散——
     这直接影响第 4.1 节"维度错配"的论证方式。
  3. **多重比较**：表 1 只对 A4/A6 报了 p 值，且未做校正。这里对六档
     分别做配对检验（vs A0，跨 7 种子），并给出 Holm 校正后的 p 与效应量。

输出：result/analysis/predictive_horizon.json

运行：python tools/predictive_horizon.py
"""
import json
import os

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ABL_DIR = os.path.join(ROOT, 'result', 'ablation')
OUT_DIR = os.path.join(ROOT, 'result', 'analysis')

ARMS = ['A0', 'A1', 'A2', 'A3', 'A4', 'A5', 'A6']
SEEDS = list(range(42, 49))
THRESH = (20.0, 50.0)
DT = 0.2                       # 每步 0.2 s
METRIC = 'roll_rmse_T@stepN'


# ------------------------------------------------------------------ 数据
def load(arm):
    """返回 (curves[n_seed,100], stepN[n_seed])；缺文件的种子跳过。"""
    curves, stepn, used = [], [], []
    for s in SEEDS:
        p = os.path.join(ABL_DIR, f'{arm}_s{s}', 'metrics_test.json')
        if not os.path.isfile(p):
            continue
        with open(p, encoding='utf-8') as f:
            d = json.load(f)
        curves.append(np.asarray(d['roll_curve']['rmse_T'], dtype=float))
        stepn.append(float(d[METRIC]))
        used.append(s)
    return np.array(curves), np.array(stepn), used


# ------------------------------------------------------------------ 拟合
def _r2(y, pred):
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float('nan')


def fit_linear(n, e):
    A = np.column_stack([np.ones_like(n), n])
    coef, *_ = np.linalg.lstsq(A, e, rcond=None)
    return float(coef[1]), _r2(e, A @ coef)


def fit_exp(n, e):
    """e = exp(a + b n)，在 log 空间最小二乘，R² 回到原尺度计算以便与线性可比。"""
    m = e > 0
    if m.sum() < 3:
        return float('nan'), float('nan')
    A = np.column_stack([np.ones_like(n), n])
    coef, *_ = np.linalg.lstsq(A[m], np.log(e[m]), rcond=None)
    return float(np.exp(coef[1])), _r2(e, np.exp(A @ coef))


def crossing(e, thr):
    idx = np.nonzero(e >= thr)[0]
    return float(idx[0] + 1) if idx.size else float('nan')


# ---------------------------------------------------------------- 统计量
def holm(pvals):
    """Holm–Bonferroni 校正，返回校正后的 p（保序）。"""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def paired_stats(a, b):
    """配对检验（对数尺度）+ Cohen's d。a、b 为同种子的两档指标。"""
    la, lb = np.log(a), np.log(b)
    t, p = stats.ttest_rel(la, lb)
    diff = la - lb
    d = float(diff.mean() / diff.std(ddof=1)) if diff.std(ddof=1) > 0 else 0.0
    return float(p), d


# ------------------------------------------------------------------ 主流程
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    data, res = {}, {}

    for arm in ARMS:
        curves, stepn, seeds = load(arm)
        if len(seeds) == 0:
            print(f'⚠ {arm} 无数据，跳过')
            continue
        data[arm] = (curves, stepn, seeds)

        n = np.arange(1, curves.shape[1] + 1, dtype=float)
        rows = []
        for c in curves:
            slope, r2_lin = fit_linear(n, c)
            lam, r2_exp = fit_exp(n, c)
            rows.append(dict(
                slope=slope, r2_lin=r2_lin, lam=lam, r2_exp=r2_exp,
                t20=crossing(c, THRESH[0]), t50=crossing(c, THRESH[1]),
                e100=float(c[-1])))

        def agg(k):
            v = np.array([r[k] for r in rows], dtype=float)
            return [float(np.nanmean(v)), float(np.nanstd(v, ddof=1))]

        res[arm] = {k: agg(k) for k in
                    ('slope', 'r2_lin', 'lam', 'r2_exp', 't20', 't50', 'e100')}
        res[arm]['n_seeds'] = len(seeds)
        res[arm]['seeds'] = seeds

    # ---------------- 打印：可预测时长与增长律 ----------------
    print('=' * 96)
    print('一、可预测时长（误差首次超过阈值的步数与对应物理时间）')
    print('=' * 96)
    print(f'{"档":<4}{"t20(步)":>12}{"t20(s)":>10}{"t50(步)":>12}{"t50(s)":>10}'
          f'{"末步RMSE(K)":>14}')
    for arm in ARMS:
        if arm not in res:
            continue
        r = res[arm]
        print(f'{arm:<4}'
              f'{r["t20"][0]:>7.1f}±{r["t20"][1]:<4.1f}'
              f'{r["t20"][0] * DT:>10.1f}'
              f'{r["t50"][0]:>7.1f}±{r["t50"][1]:<4.1f}'
              f'{r["t50"][0] * DT:>10.1f}'
              f'{r["e100"][0]:>9.1f}±{r["e100"][1]:<4.1f}')

    print()
    print('=' * 96)
    print('二、误差增长律：线性 vs 指数（谁的解释力更高）')
    print('=' * 96)
    print(f'{"档":<4}{"线性斜率K/步":>16}{"线性R²":>10}{"指数λ":>10}'
          f'{"指数R²":>10}{"胜者":>8}')
    for arm in ARMS:
        if arm not in res:
            continue
        r = res[arm]
        win = '线性' if r['r2_lin'][0] >= r['r2_exp'][0] else '指数'
        print(f'{arm:<4}'
              f'{r["slope"][0]:>10.3f}±{r["slope"][1]:<5.3f}'
              f'{r["r2_lin"][0]:>10.4f}'
              f'{r["lam"][0]:>10.4f}'
              f'{r["r2_exp"][0]:>10.4f}'
              f'{win:>8}')

    # ---------------- 三、多重比较校正 ----------------
    print()
    print('=' * 96)
    print('三、相对 A0 的配对检验（对数尺度，7 种子配对）与 Holm 校正')
    print('=' * 96)
    base = data['A0'][1]
    ps, ds, desc = [], [], []
    for arm in ARMS[1:]:
        if arm not in data:
            continue
        v = data[arm][1]
        if len(v) != len(base):
            print(f'⚠ {arm} 种子数不一致，跳过检验')
            continue
        p, d = paired_stats(v, base)
        ps.append(p)
        ds.append(d)
        desc.append((arm, p, d))

    adj = holm(np.array(ps)) if ps else np.array([])
    sig = {}
    print(f'{"档":<4}{"均值差":>10}{"原始p":>10}{"Holm p":>10}'
          f'{"Cohen d":>10}{"判定":>10}')
    for (arm, p, d), pa in zip(desc, adj):
        v = data[arm][1]
        rel = 100 * (v.mean() - base.mean()) / abs(base.mean())
        verdict = '显著' if pa < 0.05 else '不显著'
        sig[arm] = dict(p_raw=float(p), p_holm=float(pa), cohen_d=float(d),
                        delta_pct=float(rel), significant=bool(pa < 0.05))
        print(f'{arm:<4}{rel:>+9.2f}%{p:>10.4f}{pa:>10.4f}'
              f'{d:>10.2f}{verdict:>10}')

    n_sig_raw = sum(1 for _, p, _ in desc if p < 0.05)
    n_sig_holm = sum(1 for s in sig.values() if s['significant'])
    print(f'\n未校正时 {n_sig_raw}/6 档显著；Holm 校正后 {n_sig_holm}/6 档显著。')

    payload = dict(thresholds=list(THRESH), dt=DT, horizon=res,
                   significance=sig, n_sig_raw=n_sig_raw,
                   n_sig_holm=n_sig_holm)
    out = os.path.join(OUT_DIR, 'predictive_horizon.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f'\n已写入 {out}')


if __name__ == '__main__':
    main()
