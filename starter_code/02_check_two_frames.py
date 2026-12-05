#!/usr/bin/env python3
import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.spatial import cKDTree


def read_table(path, cfg):
    delimiter = cfg.get("delimiter", "auto")
    sep = None if delimiter == "auto" else delimiter
    df = pd.read_csv(path, sep=sep, engine="python", comment="#", skiprows=cfg.get("skiprows", 0))
    df.columns = [str(c).strip().strip('"').strip("'") for c in df.columns]
    return df


def coord_array(df, columns):
    keys = [columns["x"], columns["y"], columns["z"]]
    missing = [k for k in keys if k not in df.columns]
    if missing:
        raise KeyError(f"坐标列不存在: {missing}; 实际列名: {list(df.columns)}")
    return df[keys].to_numpy(float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    files = sorted(glob.glob(cfg["input_glob"]))
    if len(files) != 2:
        raise SystemExit(f"本检查必须恰好匹配 2 个文件，目前匹配到 {len(files)} 个: {files}")

    a, b = (read_table(f, cfg) for f in files)
    xa, xb = coord_array(a, cfg["columns"]), coord_array(b, cfg["columns"])
    scale = max(np.linalg.norm(np.ptp(xa, axis=0)), np.finfo(float).eps)
    tol = cfg.get("coordinate_tolerance_relative", 1e-7) * scale

    tree = cKDTree(xb)
    distance, match = tree.query(xa, k=1)
    unique = len(np.unique(match)) == len(match)
    passed = len(xa) == len(xb) and unique and float(distance.max()) <= tol

    report = {
        "files": files,
        "rows": [len(a), len(b)],
        "domain_scale": scale,
        "tolerance": tol,
        "max_nearest_distance": float(distance.max()),
        "mean_nearest_distance": float(distance.mean()),
        "one_to_one_match": bool(unique),
        "passed": bool(passed),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not passed:
        raise SystemExit("检查未通过：不要开始批量导出或训练。请核对截面、Location、输出精度和网格设置。")
    print("检查通过：两个时间步拥有可一一对应的固定坐标集合。")


if __name__ == "__main__":
    main()

