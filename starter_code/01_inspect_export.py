#!/usr/bin/env python3
import argparse
from pathlib import Path
import pandas as pd


def read_table(path: Path):
    attempts = [
        dict(sep=None, engine="python", comment="#"),
        dict(sep=",", engine="python", comment="#"),
        dict(sep=r"\s+", engine="python", comment="#"),
    ]
    errors = []
    for kwargs in attempts:
        try:
            df = pd.read_csv(path, **kwargs)
            if df.shape[1] >= 2:
                df.columns = [str(c).strip().strip('"').strip("'") for c in df.columns]
                return df
        except Exception as exc:
            errors.append(str(exc))
    raise RuntimeError("无法识别文件格式：" + " | ".join(errors))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", type=Path)
    args = ap.parse_args()
    df = read_table(args.file)
    print(f"文件: {args.file}")
    print(f"行数: {len(df)}, 列数: {df.shape[1]}")
    print("列名:")
    for i, col in enumerate(df.columns):
        print(f"  {i:02d}: {col}")
    print("\n前 3 行:")
    print(df.head(3).to_string(index=False))
    print("\n缺失值数量:")
    print(df.isna().sum().to_string())


if __name__ == "__main__":
    main()

