#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
spatial_coherence.py —— 多种子空间相干性（补齐单种子遗留）
==========================================================
正文 3.5 节此前报的"梯度比空间相干性 0.47（A0）/ 0.39（A6）"取自单一种子 42，
因其需要逐节点邻接运算。现已有 A0/A6 各 7 个种子的逐节点场（56 个 npz），
本脚本把它补齐为均值 ± 标准差。

定义（与正文一致）：梯度比的**相邻节点相关系数**，即对每条无向边取
(γ_u − γ̄, γ_v − γ̄) 的乘积，再以该边的权重求和归一：

    C = Σ_e (γ_u − γ̄)(γ_v − γ̄) / Σ_e (γ_u − γ̄)²

之所以分母也用边求和（而非节点方差），是为了让分子分母同量纲、且对
节点度数差异不敏感：高度数节点贡献更多边，天然获得更大权重。

同时给出真值场自身梯度模长的同一相干性作为上界参照（正文提及的 0.80）。

输出：result/analysis/spatial_coherence.json
运行：python tools/spatial_coherence.py
"""
import glob
import json
import os
import re

import h5py
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIELDS = os.path.join(ROOT, 'result', 'smoothness_fields')
OUT = os.path.join(ROOT, 'result', 'analysis')
DATA_H5 = os.path.join(ROOT, 'data', 'datapkls', 'train.h5')
ARMS = ['A0', 'A6']


def undirected_edges(ei):
    """去重、去自环的无向边 (2,M)。"""
    u, v = ei[0].astype(np.int64), ei[1].astype(np.int64)
    m = u != v
    u, v = u[m], v[m]
    key = np.minimum(u, v) * 10_000_000 + np.maximum(u, v)
    _, idx = np.unique(key, return_index=True)
    a, b = u[idx], v[idx]
    return np.stack([np.concatenate([a, b]), np.concatenate([b, a])])


def coherence(values, edges, valid):
    """只在两端都有效的边上计算相邻节点相关系数。"""
    u, v = edges
    keep = valid[u] & valid[v]
    if keep.sum() < 10:
        return float('nan')
    pu, pv = values[u[keep]], values[v[keep]]
    num = float(((pu - pu.mean()) * (pv - pv.mean())).sum())
    den = float(((pu - pu.mean()) ** 2).sum())
    return num / den if den > 0 else float('nan')


def main():
    os.makedirs(OUT, exist_ok=True)
    with h5py.File(DATA_H5, 'r') as f:
        ei = np.array(f['edge_index'][:], dtype=np.int64)
    edges = undirected_edges(ei)

    files = sorted(glob.glob(os.path.join(FIELDS, '*_step099.npz')))
    if not files:
        raise SystemExit(f'未找到第 99 步场文件：{FIELDS}')

    rows = []
    for p in files:
        m = re.match(r'(A\d)_s(\d+)_step099\.npz', os.path.basename(p))
        if not m:
            continue
        arm, seed = m.group(1), int(m.group(2))
        d = np.load(p)
        inner = d['inner'].astype(bool)
        gp = d['grad_pred'].astype(float)
        gt = d['grad_true'].astype(float)

        # 梯度比：真值梯度接近零处比值发散，剔除这些节点（与正文口径一致）
        valid = inner & (gt > 1e-3)
        gamma = np.where(valid, gp / np.maximum(gt, 1e-12), np.nan)

        rows.append(dict(
            arm=arm, seed=seed,
            coherence_ratio=coherence(gamma, edges, valid),
            coherence_grad_true=coherence(gt, edges, valid),
            n_valid=int(valid.sum())))

    print(f'{"档":<4}{"seed":>6}{"n_valid":>10}{"coh(γ)":>10}{"coh(|∇T|)":>12}')
    for r in rows:
        print(f'{r["arm"]:<4}{r["seed"]:>6}{r["n_valid"]:>10}'
              f'{r["coherence_ratio"]:>10.3f}{r["coherence_grad_true"]:>12.3f}')

    summary = {}
    for arm in ARMS:
        sub = [r for r in rows if r['arm'] == arm]
        if not sub:
            continue
        c = np.array([r['coherence_ratio'] for r in sub], dtype=float)
        g = np.array([r['coherence_grad_true'] for r in sub], dtype=float)
        summary[arm] = dict(
            n_seeds=len(sub),
            coh_ratio=[float(np.nanmean(c)), float(np.nanstd(c, ddof=1))],
            coh_grad_true=[float(np.nanmean(g)), float(np.nanstd(g, ddof=1))],
            seeds=[r['seed'] for r in sub])
        print(f'{arm}: coh(γ) = {summary[arm]["coh_ratio"][0]:.3f} ± '
              f'{summary[arm]["coh_ratio"][1]:.3f}   '
              f'coh(|∇T|) = {summary[arm]["coh_grad_true"][0]:.3f} ± '
              f'{summary[arm]["coh_grad_true"][1]:.3f}   (n={len(sub)})')

    out = os.path.join(OUT, 'spatial_coherence.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump({'rows': rows, 'summary': summary}, f, indent=2,
                  ensure_ascii=False)
    print(f'\n已写入 {out}')


if __name__ == '__main__':
    main()
