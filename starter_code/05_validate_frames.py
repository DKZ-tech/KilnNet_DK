#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
05_validate_frames.py
=====================
校验 EnSight Case Gold 导出的多时间步截面数据，确认所有帧共享同一套网格拓扑。

背景：
  回转窑 plane-zx 中心截面，不同时间步的网格应该完全一致（节点坐标、单元连接表
  都不变），只有物理量（压力/速度/温度）随时间变。如果某帧的节点数、Y 坐标或
  拓扑与其他帧不一致，说明 Fluent 里截面定义出了问题（最常见是 Iso-Value 的 y
  值不是精确的 0），必须重导。

用法：
  python 05_validate_frames.py --base <基准EnSight目录或encas> --frames <多帧目录列表>

说明：
  每帧可以是：
    - 未合并的 EnSight 目录（含 CNODE_* 子目录），脚本自动合并对比
    - 已合并的 .geo 文件

示例：
  python 05_validate_frames.py \
    --base  D:/Github_projects/meshGraphNets_pytorch/fluent_case/CASE1ENSIGHT \
    --frames D:/Github_projects/meshGraphNets_pytorch/fluent_case/CASE1_TRANS-1-0.20
"""

import os
import sys
import glob
import argparse


def read_geo(path):
    """解析 EnSight Gold .geo 文件，返回完整网格拓扑。"""
    with open(path) as f:
        lines = f.readlines()

    idx = 0
    idx += 2  # "Fluent ..." + "EnSight ..."
    idx += 2  # "node id assign" + "element id assign"

    assert lines[idx].strip() == 'part', f"期望 part, 实际 {lines[idx].strip()!r}"
    idx += 1
    idx += 1  # part id
    idx += 1  # part name

    assert lines[idx].strip() == 'coordinates', '期望 coordinates'
    idx += 1
    n = int(lines[idx].strip()); idx += 1

    xs, ys, zs = [], [], []
    for _ in range(n):
        xs.append(float(lines[idx].strip())); idx += 1
    for _ in range(n):
        ys.append(float(lines[idx].strip())); idx += 1
    for _ in range(n):
        zs.append(float(lines[idx].strip())); idx += 1

    assert lines[idx].strip() == 'nsided', '期望 nsided'
    idx += 1
    ne = int(lines[idx].strip()); idx += 1

    counts = []
    for _ in range(ne):
        counts.append(int(lines[idx].strip())); idx += 1

    ids = []
    while idx < len(lines):
        for v in lines[idx].strip().split():
            if v:
                ids.append(int(v))
        idx += 1

    return {'n': n, 'xs': xs, 'ys': ys, 'zs': zs,
            'ne': ne, 'counts': counts, 'ids': ids}


def load_frame(path):
    """加载一帧的完整网格。支持单 .geo 文件或含 CNODE_* 的目录（自动合并）。"""
    if os.path.isfile(path) and path.endswith('.geo'):
        return read_geo(path)

    # 目录：合并所有 CNODE_* 分区
    dirs = sorted(
        [d for d in glob.glob(os.path.join(path, 'CNODE_*')) if os.path.isdir(d)],
        key=lambda p: int(os.path.basename(p).split('_')[1])
    )
    if not dirs:
        raise RuntimeError(f"{path} 中未找到 CNODE_* 分区或 .geo 文件")

    merged = {'n': 0, 'xs': [], 'ys': [], 'zs': [],
              'ne': 0, 'counts': [], 'ids': []}
    offset = 0
    for d in dirs:
        geo_file = glob.glob(os.path.join(d, '*.geo'))[0]
        g = read_geo(geo_file)
        merged['xs'].extend(g['xs'])
        merged['ys'].extend(g['ys'])
        merged['zs'].extend(g['zs'])
        merged['counts'].extend(g['counts'])
        merged['ids'].extend([i + offset for i in g['ids']])
        merged['n'] += g['n']
        merged['ne'] += g['ne']
        offset += g['n']
    return merged


def compare(base, frame, label):
    """对比基准帧和当前帧的网格拓扑，返回是否一致。"""
    b, f = base, frame
    ok = True
    print(f"\n{'=' * 60}")
    print(f"对比: 基准 vs [{label}]")
    print(f"{'=' * 60}")

    # 节点数
    if b['n'] != f['n']:
        print(f"  ❌ 节点数: {b['n']} vs {f['n']}  -> 不一致")
        ok = False
    else:
        print(f"  ✅ 节点数: {b['n']} vs {f['n']}")

    # 单元数
    if b['ne'] != f['ne']:
        print(f"  ❌ 单元数: {b['ne']} vs {f['ne']}  -> 不一致")
        ok = False
    else:
        print(f"  ✅ 单元数: {b['ne']} vs {f['ne']}")

    if b['n'] != f['n'] or b['ne'] != f['ne']:
        return False

    # 坐标范围
    by_range = (min(b['ys']), max(b['ys']))
    fy_range = (min(f['ys']), max(f['ys']))
    print(f"  Y 范围: 基准 {by_range[0]:.6f}~{by_range[1]:.6f}  |  "
          f"当前 {fy_range[0]:.6f}~{fy_range[1]:.6f}")
    if abs(by_range[0] - fy_range[0]) > 1e-6 or abs(by_range[1] - fy_range[1]) > 1e-6:
        print("  ❌ Y 坐标范围不一致（截面位置不同！）")
        ok = False

    # 坐标逐点偏差
    max_dx = max(abs(a - b_) for a, b_ in zip(b['xs'], f['xs']))
    max_dy = max(abs(a - b_) for a, b_ in zip(b['ys'], f['ys']))
    max_dz = max(abs(a - b_) for a, b_ in zip(b['zs'], f['zs']))
    print(f"  坐标最大偏差 X/Y/Z: {max_dx:.2e} / {max_dy:.2e} / {max_dz:.2e}")
    if max(max_dx, max_dy, max_dz) > 1e-5:
        print("  ❌ 坐标偏差过大（网格不一致）")
        ok = False

    # 单元节点数序列
    if b['counts'] != f['counts']:
        print("  ❌ 单元节点数序列不一致")
        ok = False

    # 连接表
    if b['ids'] != f['ids']:
        print("  ❌ 单元连接表（节点编号）不一致")
        ok = False

    if b['counts'] == f['counts'] and b['ids'] == f['ids']:
        print("  ✅ 单元拓扑（节点数序列 + 连接表）完全一致")

    return ok


def main():
    parser = argparse.ArgumentParser(
        description='校验多时间步 EnSight 截面的网格一致性'
    )
    parser.add_argument('--base', '-b', required=True,
                        help='基准帧（t=0）的 EnSight 目录或 .geo 文件')
    parser.add_argument('--frames', '-f', nargs='+', required=True,
                        help='待校验的帧（目录或 .geo 文件，可多个）')
    args = parser.parse_args()

    print(f"加载基准帧: {args.base}")
    base = load_frame(args.base)
    print(f"  基准帧: {base['n']} 节点, {base['ne']} 单元")

    all_ok = True
    for fpath in args.frames:
        label = os.path.basename(os.path.normpath(fpath))
        print(f"\n加载帧: {fpath}")
        frame = load_frame(fpath)
        print(f"  {label}: {frame['n']} 节点, {frame['ne']} 单元")
        if not compare(base, frame, label):
            all_ok = False

    print(f"\n{'=' * 60}")
    if all_ok:
        print("✅ 全部帧网格拓扑一致，可以用于 GNN 时序训练")
    else:
        print("❌ 存在网格不一致的帧，请检查 Fluent 截面定义（尤其是 Iso-Value 的 y 值）")
    print(f"{'=' * 60}")
    sys.exit(0 if all_ok else 1)


if __name__ == '__main__':
    main()
