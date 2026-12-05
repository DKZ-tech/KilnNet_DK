#!/usr/bin/env python
"""汇总 result/b_series_v2/<tag>_s<seed>/metrics_test.json，按档位统计均值±std。

对比口径：roll_rmse_T @ step10/50/100（真实自回归外推，内部节点），
与 result/b_series/（原始实现）、零参数基线并列，供阶段 A 的 M3 判读。
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

STEP_INDEX = {10: 10, 50: 50, 100: -1}  # roll_curve.rmse_T 下标；100 用最后一个


def load_one(path: Path):
    with open(path) as f:
        d = json.load(f)
    curve = d["roll_curve"]["rmse_T"]
    out = {}
    for step, idx in STEP_INDEX.items():
        out[step] = curve[idx]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="result/b_series_v2")
    args = ap.parse_args()

    root = Path(args.dir)
    by_tag = defaultdict(list)
    for p in sorted(root.glob("*/metrics_test.json")):
        tag_seed = p.parent.name  # e.g. B5d_s42
        tag = tag_seed.rsplit("_s", 1)[0]
        seed = tag_seed.rsplit("_s", 1)[1]
        by_tag[tag].append((seed, load_one(p)))

    print(f"{'档':<8}{'n':>3}  {'step10':>16}  {'step50':>16}  {'step100':>16}")
    for tag in sorted(by_tag):
        entries = by_tag[tag]
        n = len(entries)
        row = [tag, n]
        for step in (10, 50, 100):
            vals = np.array([e[1][step] for e in entries])
            row.append(f"{vals.mean():.2f} ± {vals.std():.2f}")
        print(f"{row[0]:<8}{row[1]:>3}  {row[2]:>16}  {row[3]:>16}  {row[4]:>16}")

    missing = [t for t in by_tag if len(by_tag[t]) < 7]
    if missing:
        print(f"\n未满 7 种子（尚在跑/缺失）：{missing}")


if __name__ == "__main__":
    main()
