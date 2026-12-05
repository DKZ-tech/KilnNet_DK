#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
aggregate_intervention.py —— 干预实验多种子汇总
================================================
单个 (档, 种子) 的 JSON 含 baseline 与 27 个干预组合（3 策略 × 3 比例 × 3 强度）。
本脚本把各档的各种子汇总，回答两个问题：

  1. 每一档内，哪些 (比例, 强度) 组合下"随机策略优于高梯度策略"？
     单种子时是 18/18 全胜；多种子后应给出总胜率与逐组合的差值分布。
  2. 三策略的**平均**末段误差相对基线变化，是否呈现
     high < random 的一致性？

判据（与正文 3.4 节一致）：
  · 若随机策略在所有种子、所有匹配组合上都优于高梯度策略，则"定向抑制
    高梯度可改善精度"这一强因果命题被否定；
  · 若高梯度策略在多种子上开始出现优势，则需重新审视单种子结论。

输出：result/intervention/summary.json
运行：python tools/aggregate_intervention.py
"""
import glob
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INT = os.path.join(ROOT, 'result', 'intervention')
ARMS = ['A0', 'A6']
POL = ('high', 'low', 'random')


def load():
    """返回 {arm: [(seed, baseline_late, { (dict key): late }), ...]}"""
    out = {}
    for p in sorted(glob.glob(os.path.join(INT, '*.json'))):
        m = re.match(r'(A\d)_s(\d+)\.json$', os.path.basename(p))
        if not m:
            continue
        arm, seed = m.group(1), int(m.group(2))
        with open(p, encoding='utf-8') as f:
            d = json.load(f)
        if 'interventions' not in d:
            continue                       # 跳过汇总文件自身
        rows = []
        for r in d['interventions']:
            rows.append((r['policy'], round(float(r['frac']), 4),
                         round(float(r['alpha']), 4), float(r['late'])))
        out.setdefault(arm, []).append((seed, float(d['baseline']['late']), rows))
    return out


def main():
    data = load()
    summary = {}
    for arm in ARMS:
        if arm not in data:
            print(f'⚠ {arm} 无数据')
            continue
        runs = data[arm]
        print(f'\n=== {arm}（{len(runs)} 个种子: '
              f'{", ".join(str(s) for s, _, _ in runs)}）===')
        base = np.array([b for _, b, _ in runs])
        print(f'基线末 10 步均值: {base.mean():.2f} ± {base.std(ddof=1):.2f} K')

        # 索引 → 相对基线的百分比变化
        rel = {}
        for seed, b, rows in runs:
            for pol, fr, al, late in rows:
                rel.setdefault((pol, fr, al), []).append(100 * (late - b) / b)

        # 每策略在全部组合上的平均变化
        pol_mean = {}
        for pol in POL:
            v = np.array([np.mean(rel[k]) for k in rel if k[0] == pol])
            pol_mean[pol] = [float(v.mean()), float(v.std(ddof=1)),
                             float(v.max())]
            print(f'  {pol:7s} 平均 {v.mean():+7.2f}%   '
                  f'最差 {v.max():+7.2f}%   （{len(v)} 个组合）')

        # 匹配对照：同一 (frac, alpha) 下 random − high，逐种子
        keys = sorted({(k[1], k[2]) for k in rel})
        diffs, wins_fixed = [], 0
        for fr, al in keys:
            h = rel.get(('high', fr, al))
            r = rel.get(('random', fr, al))
            if not h or not r:
                continue
            d = np.array(r) - np.array(h)      # 负值 = random 更好
            diffs.extend(d.tolist())
            wins_fixed += int((d < 0).sum())
        diffs = np.array(diffs)
        n_tot = diffs.size
        print(f'  匹配对照（random − high，{len(keys)} 组合 × {len(runs)} 种子 '
              f'= {n_tot} 对）:')
        print(f'    均值 {diffs.mean():+.2f} 个百分点，'
              f'random 更优 {wins_fixed}/{n_tot} '
              f'({100 * wins_fixed / n_tot:.0f}%)')

        summary[arm] = dict(
            n_seeds=len(runs), seeds=[s for s, _, _ in runs],
            baseline_late=[float(base.mean()), float(base.std(ddof=1))],
            policy_mean=pol_mean, n_pairs=int(n_tot),
            wins_random=int(wins_fixed),
            win_rate=float(wins_fixed / n_tot),
            diff_mean=float(diffs.mean()), diff_sd=float(diffs.std(ddof=1)))

    with open(os.path.join(INT, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print('\n已写入 result/intervention/summary.json')


if __name__ == '__main__':
    main()
