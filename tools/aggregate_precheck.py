#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
aggregate_precheck.py —— 汇总坏点预检结果（A0/A1/A2 × 7 种子）

只做事后统计，不改模型。产出：
  1) 控制台表格：各档全场 / 坏点5% / 好点95% 的 rollout RMSE_T，
     以及坏点承担的平方误差占比
  2) 劣化归因：A1、A2 相对 A0 的逐节点平方误差增量中，坏点与好点各占多少
     （必须在**平方误差**上做差，RMSE 是平方平均后再开方，不能直接相减分配）

输出 result/bad_nodes/precheck_summary.json 供绘图脚本读取。
"""
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BD = os.path.join(ROOT, 'result', 'bad_nodes')
ARMS = ['A0', 'A1', 'A2']


def load(arm):
    rows = []
    for p in sorted(glob.glob(os.path.join(BD, f'precheck_{arm}_s*.json'))):
        with open(p, encoding='utf-8') as f:
            rows.append(json.load(f))
    return rows


def agg(vals):
    v = np.asarray(vals, dtype=float)
    return float(v.mean()), float(v.std(ddof=1))


def main():
    S = {}

    # ---- 各档绝对水平 ----
    for arm in ARMS:
        rows = load(arm)
        late = [r['late'] for r in rows]
        S[arm] = {
            'n_seeds': len(rows),
            'rmse_all': agg([d['rmse_all'] for d in late]),
            'rmse_bad5': agg([d['rmse_bad5'] for d in late]),
            'rmse_good5': agg([d['rmse_good5'] for d in late]),
            'share_bad5': agg([d['share_bad5_pct'] for d in late]),
            'n_inner': late[0]['n_inner'],
            'n_bad5': late[0]['n_bad5'],
        }

    n_in = S['A0']['n_inner']
    nbad = S['A0']['n_bad5']
    ngood = n_in - nbad
    S['_node_share_pct'] = nbad / n_in * 100

    # ---- 劣化归因（逐种子配对，在平方误差上做差）----
    base = {r['seed']: r['late'] for r in load('A0')}
    S['attrib'] = {}
    for arm in ('A1', 'A2'):
        bad_l, good_l, tot_l = [], [], []
        for r in load(arm):
            a = base[r['seed']]
            b = r['late']
            d_bad = (b['rmse_bad5'] ** 2 - a['rmse_bad5'] ** 2) * nbad
            d_good = (b['rmse_good5'] ** 2 - a['rmse_good5'] ** 2) * ngood
            tot = d_bad + d_good
            bad_l.append(d_bad)
            good_l.append(d_good)
            tot_l.append(tot)
        d_bad, d_good, tot = np.array(bad_l), np.array(good_l), np.array(tot_l)
        pooled_bad, pooled_good, pooled_tot = d_bad.sum(), d_good.sum(), tot.sum()
        # 口径说明：占比必须是"7 个种子先求和、再算占比"（汇总口径）。
        # 逐种子先算占比再对 7 个数取平均在统计上不成立——A2 方差很大，
        # 个别种子的 tot 接近 0 甚至变负，比值会炸裂或变号，极少数种子就能
        # 把均值完全带偏（旧版算出 A1 坏点贡献 43.3±102.2%，标准差比均值还
        # 大，就是这个问题；汇总口径下会回落到与单种子 s42 一致的量级）。
        S['attrib'][arm] = {
            'delta_sq_total': agg(tot),
            'share_bad_pct': float(pooled_bad / pooled_tot * 100),
            'share_good_pct': float(pooled_good / pooled_tot * 100),
            'n_seeds_tot_negative': int((tot < 0).sum()),
            'delta_per_node_bad_K2': float((d_bad / nbad).mean()),
            'delta_per_node_good_K2': float((d_good / ngood).mean()),
            # 若坏点完全修好，全场 RMSE 最多能回到多少（乐观上界）
            'ceiling_rmse_if_bad_fixed': agg([
                float(np.sqrt(max(a['rmse_bad5'] ** 2 * nbad + b['rmse_good5'] ** 2 * ngood,
                                 0.0) / n_in))
                for a, b in ((base[r['seed']], r['late']) for r in load(arm))]),
        }

    # ---- 打印 ----
    print('=== 末 10 步平均 rollout RMSE_T (K)，内部节点 ' + str(n_in) + ' 个 ===')
    print(f'{"档":3s} {"全场":>16s} {"坏点5%":>16s} {"好点95%":>16s} {"坏点平方误差占比":>14s}')
    for arm in ARMS:
        s = S[arm]
        print(f'{arm:3s} {s["rmse_all"][0]:8.2f}±{s["rmse_all"][1]:<7.2f} '
              f'{s["rmse_bad5"][0]:8.2f}±{s["rmse_bad5"][1]:<7.2f} '
              f'{s["rmse_good5"][0]:8.2f}±{s["rmse_good5"][1]:<7.2f} '
              f'{s["share_bad5"][0]:12.2f}±{s["share_bad5"][1]:<4.2f}%')
    print(f'（坏点占内部节点 {S["_node_share_pct"]:.2f}%：'
          f'{nbad}/{n_in}，若均匀分布应承担同比例平方误差）')

    print('\n=== 相对 A0 的劣化归因（平方误差增量，7 种子配对）===')
    for arm in ('A1', 'A2'):
        a = S['attrib'][arm]
        print(f'{arm}: ΔE²={a["delta_sq_total"][0]:8.0f} K²  '
              f'坏点贡献(汇总口径) {a["share_bad_pct"]:5.1f}% '
              f'| 好点贡献 {a["share_good_pct"]:5.1f}% '
              f'[{a["n_seeds_tot_negative"]}/7 种子 ΔE²<0]')
        print(f'     单节点增量：坏点 {a["delta_per_node_bad_K2"]:+.2f} K² '
              f'vs 好点 {a["delta_per_node_good_K2"]:+.2f} K²')
        print(f'     若坏点完全修好，{arm} 全场 RMSE 上界 '
              f'{a["ceiling_rmse_if_bad_fixed"][0]:.2f} K '
              f'(A0 为 {S["A0"]["rmse_all"][0]:.2f} K)')

    with open(os.path.join(BD, 'precheck_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(S, f, indent=2, ensure_ascii=False)
    print('\n已写入 result/bad_nodes/precheck_summary.json')


if __name__ == '__main__':
    main()
