#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
06_validate_all_frames.py
=========================
批量校验 fluent_case 下所有多时间步 EnSight 截面帧的网格一致性。

自动扫描 `fluent_case/` 目录，找出所有 CASE1_TRANS-* 帧（含 CNODE_* 分区），
逐帧与基准帧（t=0）对比网格拓扑，输出汇总表。

用法：
  python 06_validate_all_frames.py --base <基准.geo> --dir <fluent_case目录>

示例：
  python 06_validate_all_frames.py \
    --base fluent_case/CASE1ENSIGHT_MERGED/plane_zx.geo \
    --dir  fluent_case
"""

import os
import sys
import glob
import argparse
import re

# 复用 05_validate_frames.py 的解析函数（文件名带数字前缀，无法直接 import，
# 用 importlib 按文件路径动态加载）
import importlib.util

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    'validate_frames', os.path.join(_here, '05_validate_frames.py')
)
_vf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_vf)
read_geo = _vf.read_geo
load_frame = _vf.load_frame
compare = _vf.compare


def find_frame_dirs(scan_dir):
    """扫描目录下所有 CASE1_TRANS-* 帧目录，按时间步排序。"""
    matches = []
    for name in os.listdir(scan_dir):
        full = os.path.join(scan_dir, name)
        if not os.path.isdir(full):
            continue
        # 匹配 "CASE1_TRANS-1-0.20" 这种名字，提取末尾的数值（时间步）
        m = re.match(r'^(.+?)-(\d+\.\d+)$', name)
        if m:
            matches.append((float(m.group(2)), full, name))
    matches.sort(key=lambda x: x[0])
    return matches


def main():
    parser = argparse.ArgumentParser(
        description='批量校验所有时间步帧的网格一致性'
    )
    # 项目标准路径（PyCharm 直接点运行时不传参数，自动用这些默认值）
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_base = os.path.join(
        project_root, 'fluent_case', 'CASE1ENSIGHT_MERGED', 'plane_zx.geo')
    default_dir = os.path.join(project_root, 'fluent_case')

    parser.add_argument('--base', '-b', default=default_base,
                        help='基准帧（t=0）的 .geo 文件或 EnSight 目录（默认用项目标准路径）')
    parser.add_argument('--dir', '-d', default=default_dir,
                        help='要扫描的 fluent_case 目录（默认用项目标准路径）')
    args = parser.parse_args()

    print(f"加载基准帧: {args.base}")
    base = load_frame(args.base)
    print(f"  基准帧: {base['n']} 节点, {base['ne']} 单元\n")

    frames = find_frame_dirs(args.dir)
    if not frames:
        print(f"在 {args.dir} 中未找到任何 CASE1_TRANS-* 帧目录")
        sys.exit(1)

    print(f"找到 {len(frames)} 个时间步帧:\n")

    results = []
    for t, full, name in frames:
        try:
            frame = load_frame(full)
            # 快速比对（不打印每帧详细日志，只记录结果）
            ok = (base['n'] == frame['n']
                  and base['ne'] == frame['ne']
                  and abs(min(base['ys']) - min(frame['ys'])) < 1e-6
                  and abs(max(base['ys']) - max(frame['ys'])) < 1e-6
                  and base['counts'] == frame['counts']
                  and base['ids'] == frame['ids'])
            results.append((t, name, frame['n'], frame['ne'], ok))
        except Exception as e:
            results.append((t, name, None, None, None))
            print(f"  ⚠️ {name}: 读取失败 ({e})")

    # 打印汇总表
    print(f"{'时间步':>8}  {'帧目录':<28} {'节点':>7} {'单元':>7}  状态")
    print('-' * 70)
    all_ok = True
    for t, name, n, ne, ok in results:
        if ok is None:
            status = '❌ 读取失败'
            all_ok = False
        elif ok:
            status = '✅ 一致'
        else:
            status = '❌ 不一致'
            all_ok = False
        print(f"{t:>8.2f}  {name:<28} {n:>7} {ne:>7}  {status}")

    print('-' * 70)
    ok_count = sum(1 for r in results if r[4] is True)
    bad_count = sum(1 for r in results if r[4] is False or r[4] is None)
    print(f"\n汇总: {ok_count} 帧一致, {bad_count} 帧有问题, 共 {len(results)} 帧")

    if all_ok:
        print("✅ 所有帧网格拓扑一致，可放心用于 GNN 时序训练")
    else:
        print("❌ 存在网格不一致的帧，请检查对应帧的 Fluent 截面定义（尤其 Iso-Value 的 y 值）")
    sys.exit(0 if all_ok else 1)


if __name__ == '__main__':
    main()
