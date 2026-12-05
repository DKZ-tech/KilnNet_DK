#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
spectral_ab2.py —— 检验"AB2 生成高频结构导致不稳定"这一解释
=============================================================
背景
----
第 4.3 节用"AB2 的绝对稳定域比欧拉窄（[-1,0] vs [-2,0]），而预测场在
rollout 中不断生成高频结构"来解释 A6 为何反而最差。但该解释目前只是
断言——没有证据表明 A6 的预测场**真的**比 A0 含更多高频成分。

本脚本给出直接检验。非结构网格上不能用 FFT，改用**图拉普拉斯高频能量**：

    H(T) = mean_{i∈inner} | T_i − mean_{j∈N(i)} T_j |

它度量逐节点相对邻居的平均偏离，即场在网格尺度上的振荡强度。对同一
网格、同一时刻，用真值场的同一量归一：

    h = H(T_pred) / H(T_true)

h > 1 表示预测场比真值更"毛糙"，即生成了网格尺度的高频结构。

判据：若 AB2 解释成立，A6 的 h 应随 rollout 单调上升，且末步显著高于 A0；
若两者相当，则该解释不成立，第 4.3 节的相关表述必须改为推测语气。

输入：result/smoothness_fields/{ARM}_s{SEED}_step{NNN}.npz
      （A0/A6 × 7 种子 × 4 个里程碑步）
输出：result/analysis/spectral_ab2.json

运行：python tools/spectral_ab2.py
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


def build_nbr(ei, n):
    """邻接表（去重、去自环），返回 sum 与 count 数组以便向量化求均值。"""
    u, v = ei[0], ei[1]
    m = u != v
    u, v = u[m], v[m]
    key = np.minimum(u, v).astype(np.int64) * n + np.maximum(u, v)
    _, idx = np.unique(key, return_index=True)
    u, v = u[idx], v[idx]
    src = np.concatenate([u, v])
    dst = np.concatenate([v, u])
    cnt = np.bincount(dst, minlength=n).astype(float)
    cnt[cnt == 0] = 1.0
    return src, dst, cnt


def hf_energy(T, src, dst, cnt, inner):
    """图拉普拉斯高频能量：内部节点相对邻居均值的平均绝对偏离。"""
    s = np.bincount(dst, weights=T[src], minlength=T.size)
    nb = s / cnt
    dev = np.abs(T - nb)
    return float(dev[inner].mean())


def main():
    os.makedirs(OUT, exist_ok=True)

    with h5py.File(DATA_H5, 'r') as f:
        ei = np.array(f['edge_index'][:], dtype=np.int64)
    files = sorted(glob.glob(os.path.join(FIELDS, '*_step*.npz')))
    if not files:
        raise SystemExit(f'未找到场文件：{FIELDS}')
    n = np.load(files[0])['T_pred'].size
    src, dst, cnt = build_nbr(ei, n)
    print(f'节点 {n}，无向边 {src.size // 2}，场文件 {len(files)} 个')

    rows = []
    for p in files:
        m = re.match(r'(A\d)_s(\d+)_step(\d+)\.npz', os.path.basename(p))
        if not m:
            continue
        arm, seed, step = m.group(1), int(m.group(2)), int(m.group(3))
        d = np.load(p)
        inner = d['inner'].astype(bool)
        Tp, Tt = d['T_pred'].astype(float), d['T_true'].astype(float)

        hp = hf_energy(Tp, src, dst, cnt, inner)
        ht = hf_energy(Tt, src, dst, cnt, inner)
        rows.append(dict(arm=arm, seed=seed, step=step,
                         hf_pred=hp, hf_true=ht,
                         ratio=hp / ht if ht > 0 else float('nan'),
                         rmse=float(np.sqrt(np.mean((Tp[inner] - Tt[inner]) ** 2)))))
        print(f'  {arm} s{seed} step{step:3d}  '
              f'H_pred={hp:7.3f}  H_true={ht:7.3f}  h={hp / ht:6.3f}')

    with open(os.path.join(OUT, 'spectral_ab2.json'), 'w', encoding='utf-8') as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    print('\n=== 按档与步长汇总（7 种子均值 ± 标准差）===')
    print(f'{"档":<4}{"步":>6}{"h = H_pred/H_true":>24}{"相对真值":>12}')
    by = {}
    for r in rows:
        by.setdefault((r['arm'], r['step']), []).append(r['ratio'])
    for arm in ARMS:
        steps = sorted(s for a, s in by if a == arm)
        for st in steps:
            v = np.array(by[(arm, st)])
            tag = '更毛糙' if v.mean() > 1 else '更平滑'
            print(f'{arm:<4}{st:>6}{v.mean():>16.3f} ± {v.std(ddof=1):<5.3f}{tag:>12}')
        print()

    # 末步 A0 vs A6 的配对比较
    a0 = {r['seed']: r['ratio'] for r in rows if r['arm'] == 'A0'
          and r['step'] == max(s for a, s in by if a == 'A0')}
    a6 = {r['seed']: r['ratio'] for r in rows if r['arm'] == 'A6'
          and r['step'] == max(s for a, s in by if a == 'A6')}
    common = sorted(set(a0) & set(a6))
    if common:
        d = np.array([a6[s] - a0[s] for s in common])
        from scipy import stats
        t, p = stats.ttest_rel([a6[s] for s in common], [a0[s] for s in common])
        print(f'末步配对比较（n={len(common)}）: A6 − A0 的 h 差 = '
              f'{d.mean():+.3f} ± {d.std(ddof=1):.3f}，配对 t 检验 p = {p:.4f}')
        verdict = ('A6 确实生成更多高频结构，AB2 解释成立'
                   if p < 0.05 and d.mean() > 0 else
                   'A6 并未生成更多高频结构，AB2 解释不成立')
        print(f'判定：{verdict}')


if __name__ == '__main__':
    main()
