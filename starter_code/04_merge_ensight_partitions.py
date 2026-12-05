#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
04_merge_ensight_partitions.py
==============================
合并 EnSight Parallel 导出的多个 CNODE 分区为一个完整的 EnSight Case Gold 文件。

背景：
  Fluent 勾选 EnSight Parallel 导出时，会按内部分区将数据拆分到
  CNODE_0/ ~ CNODE_N/ 子目录，每个分区各自一套 .geo/.vel/.scl 文件。
  本脚本将这些分区合并为统一的单套文件，便于后续 Python 解析和
  MeshGraphNets 训练数据构建。

用法：
  python 04_merge_ensight_partitions.py --input <EnSight导出目录> --output <输出目录>

示例：
  python 04_merge_ensight_partitions.py \
    --input  D:/Github_projects/meshGraphNets_pytorch/fluent_case/CASE1ENSIGHT \
    --output D:/Github_projects/meshGraphNets_pytorch/fluent_case/CASE1ENSIGHT_MERGED
"""

import os
import sys
import glob
import argparse


# ============================================================
#  解析函数
# ============================================================

def parse_geo(filepath):
    """解析 EnSight Gold .geo 文件。

    返回 dict:
      part_id, part_name,
      num_nodes, xs, ys, zs (list[float]),
      num_elems, elem_node_counts (list[int]), elem_nodes (list[list[int]])
    """
    with open(filepath, 'r') as f:
        lines = f.readlines()

    idx = 0
    # --- 头部（2 行描述行） ---
    idx += 2  # 跳过 "Fluent ..." 和 "EnSight 10.2"

    # --- node id / element id 模式 ---
    idx += 2  # 跳过 "node id assign" 和 "element id assign"

    # --- part ---
    assert lines[idx].strip() == 'part', \
        f"期望 'part'，实际 '{lines[idx].strip()}'"
    idx += 1
    part_id = int(lines[idx].strip()); idx += 1
    part_name = lines[idx].strip(); idx += 1

    # --- coordinates ---
    assert lines[idx].strip() == 'coordinates', \
        f"期望 'coordinates'，实际 '{lines[idx].strip()}'"
    idx += 1
    num_nodes = int(lines[idx].strip()); idx += 1

    # 读取 x、y、z 坐标（各 num_nodes 行，每行一个浮点数）
    xs, ys, zs = [], [], []
    for _ in range(num_nodes):
        xs.append(float(lines[idx].strip())); idx += 1
    for _ in range(num_nodes):
        ys.append(float(lines[idx].strip())); idx += 1
    for _ in range(num_nodes):
        zs.append(float(lines[idx].strip())); idx += 1

    # --- nsided 单元连接表 ---
    assert lines[idx].strip() == 'nsided', \
        f"期望 'nsided'，实际 '{lines[idx].strip()}'"
    idx += 1
    num_elems = int(lines[idx].strip()); idx += 1

    # 每个单元的节点数（num_elems 行，每行一个整数）
    elem_node_counts = []
    for _ in range(num_elems):
        elem_node_counts.append(int(lines[idx].strip())); idx += 1

    # 节点编号（剩余所有行，每行可能有多个值，空格分隔）
    all_node_ids = []
    while idx < len(lines):
        vals = lines[idx].strip().split()
        for v in vals:
            if v:
                all_node_ids.append(int(v))
        idx += 1

    # 按每个单元的节点数切分节点编号
    elem_nodes = []
    pos = 0
    for n in elem_node_counts:
        elem_nodes.append(all_node_ids[pos:pos + n])
        pos += n

    # 校验：节点编号总数应等于所有单元节点数之和
    total_expected = sum(elem_node_counts)
    if len(all_node_ids) != total_expected:
        print(f"  ⚠️ 警告: 节点编号数 {len(all_node_ids)} != 预期 {total_expected}")

    return {
        'part_id': part_id,
        'part_name': part_name,
        'num_nodes': num_nodes,
        'xs': xs, 'ys': ys, 'zs': zs,
        'num_elems': num_elems,
        'elem_node_counts': elem_node_counts,
        'elem_nodes': elem_nodes,
    }


def parse_scalar(filepath):
    """解析 EnSight Gold 标量文件（.scl1~4），返回 (变量名, 值列表)。"""
    with open(filepath, 'r') as f:
        lines = f.readlines()

    idx = 0
    var_name = lines[idx].strip(); idx += 1
    assert lines[idx].strip() == 'part'; idx += 1
    part_id = int(lines[idx].strip()); idx += 1
    assert lines[idx].strip() == 'nsided'; idx += 1

    values = []
    while idx < len(lines):
        val = lines[idx].strip()
        if val:
            values.append(float(val))
        idx += 1

    return var_name, values


def parse_vector(filepath):
    """解析 EnSight Gold 向量文件（.vel），返回 (变量名, 扁平值列表)。

    扁平值列表格式: [u1, v1, w1, u2, v2, w2, ...]（每个单元 3 个值）
    """
    with open(filepath, 'r') as f:
        lines = f.readlines()

    idx = 0
    var_name = lines[idx].strip(); idx += 1
    assert lines[idx].strip() == 'part'; idx += 1
    part_id = int(lines[idx].strip()); idx += 1
    assert lines[idx].strip() == 'nsided'; idx += 1

    values = []
    while idx < len(lines):
        val = lines[idx].strip()
        if val:
            values.append(float(val))
        idx += 1

    return var_name, values


# ============================================================
#  写入函数
# ============================================================

def write_geo(filepath, part_name, xs, ys, zs, elem_node_counts, elem_nodes):
    """写入合并后的 .geo 文件（EnSight Gold ASCII 格式）。"""
    num_nodes = len(xs)
    num_elems = len(elem_node_counts)

    with open(filepath, 'w') as f:
        # 头部
        f.write("Fluent Merged EnSight Model Geometry File\n")
        f.write("EnSight 10.2\n")
        f.write("node id assign\n")
        f.write("element id assign\n")
        # part（合并后只有一个 part，id 设为 1）
        f.write("part\n")
        f.write(f"{1:10d}\n")
        f.write(f"{part_name}\n")
        # coordinates
        f.write("coordinates\n")
        f.write(f"{num_nodes:10d}\n")
        for x in xs:
            f.write(f"{x:12.5e}\n")
        for y in ys:
            f.write(f"{y:12.5e}\n")
        for z in zs:
            f.write(f"{z:12.5e}\n")
        # nsided 单元连接表
        f.write("nsided\n")
        f.write(f"{num_elems:10d}\n")
        # 每个单元的节点数
        for n in elem_node_counts:
            f.write(f"{n:10d}\n")
        # 节点编号（每个单元一行，空格分隔）
        for nodes in elem_nodes:
            f.write(' '.join(f'{n:10d}' for n in nodes) + '\n')


def write_scalar(filepath, var_name, values):
    """写入合并后的标量文件。"""
    with open(filepath, 'w') as f:
        f.write(f"{var_name}\n")
        f.write("part\n")
        f.write(f"{1:10d}\n")
        f.write("nsided\n")
        for v in values:
            f.write(f"{v:12.5e}\n")


def write_vector(filepath, var_name, values):
    """写入合并后的向量文件。"""
    with open(filepath, 'w') as f:
        f.write(f"{var_name}\n")
        f.write("part\n")
        f.write(f"{1:10d}\n")
        f.write("nsided\n")
        for v in values:
            f.write(f"{v:12.5e}\n")


def write_encas(filepath, prefix, var_info):
    """写入合并后的 .encas（EnSight Case）文件。

    var_info: list of (type, name, extension) 元组
      type: 'scalar per element' 或 'vector per element'
      name: 变量名（如 'pressure'）
      extension: 文件扩展名（如 'scl1'）
    """
    with open(filepath, 'w') as f:
        f.write("FORMAT\n")
        f.write("type:  ensight gold\n")
        f.write("GEOMETRY\n")
        f.write(f'model: ".\\{prefix}.geo"\n')
        f.write("VARIABLE\n")
        for vtype, vname, vext in var_info:
            f.write(f'{vtype}: {vname:<40s} ".\\{prefix}.{vext}"\n')


# ============================================================
#  主合并逻辑
# ============================================================

def merge(input_dir, output_dir, prefix='merged'):
    """合并所有 CNODE 分区为一个完整的 EnSight Case Gold 文件集。"""

    # --- 查找所有 CNODE 目录 ---
    # Windows 下 glob 不区分大小写，会同时匹配 CNODE_0/ 目录和 cnode_0.encas 文件
    # 需要过滤出目录，并按编号排序
    all_matches = glob.glob(os.path.join(input_dir, 'CNODE_*'))
    cnode_dirs = sorted(
        [p for p in all_matches if os.path.isdir(p)],
        key=lambda p: int(os.path.basename(p).split('_')[1])
    )
    if not cnode_dirs:
        print(f"错误: 在 {input_dir} 中未找到 CNODE_* 目录")
        sys.exit(1)

    print(f"找到 {len(cnode_dirs)} 个 CNODE 分区:\n")

    # --- 解析所有分区 ---
    all_geos = []
    # 标量: scl_id -> 拼接后的值列表
    all_scls = {1: [], 2: [], 3: [], 4: []}
    var_names_scl = {}  # scl_id -> 变量名
    all_vels = []       # 拼接后的向量值列表
    var_name_vel = None

    for cdir in cnode_dirs:
        idx = int(os.path.basename(cdir).split('_')[1])

        # .geo
        geo_files = glob.glob(os.path.join(cdir, '*.geo'))
        if not geo_files:
            print(f"  跳过 CNODE_{idx}: 无 .geo 文件")
            continue
        geo = parse_geo(geo_files[0])
        all_geos.append(geo)
        print(f"  CNODE_{idx}: {geo['num_nodes']:>6d} 节点, "
              f"{geo['num_elems']:>6d} 单元")

        # 标量 .scl1~4
        for scl_id in [1, 2, 3, 4]:
            scl_files = glob.glob(os.path.join(cdir, f'*.scl{scl_id}'))
            if scl_files:
                name, values = parse_scalar(scl_files[0])
                all_scls[scl_id].extend(values)
                var_names_scl[scl_id] = name

        # 向量 .vel
        vel_files = glob.glob(os.path.join(cdir, '*.vel'))
        if vel_files:
            name, values = parse_vector(vel_files[0])
            all_vels.extend(values)
            var_name_vel = name

    # --- 合并节点坐标和单元连接表 ---
    merged_xs, merged_ys, merged_zs = [], [], []
    merged_elem_node_counts = []
    merged_elem_nodes = []
    node_offset = 0  # 节点编号偏移（每个分区从 1 开始，合并后需要连续编号）

    for geo in all_geos:
        n = geo['num_nodes']

        # 拼接坐标
        merged_xs.extend(geo['xs'])
        merged_ys.extend(geo['ys'])
        merged_zs.extend(geo['zs'])

        # 单元连接表：节点编号 + offset
        for i, nodes in enumerate(geo['elem_nodes']):
            shifted = [nid + node_offset for nid in nodes]
            merged_elem_nodes.append(shifted)
            merged_elem_node_counts.append(geo['elem_node_counts'][i])

        node_offset += n

    total_nodes = len(merged_xs)
    total_elems = len(merged_elem_node_counts)
    print(f"\n合并后: {total_nodes} 节点, {total_elems} 单元")

    # --- 创建输出目录并写入文件 ---
    os.makedirs(output_dir, exist_ok=True)
    part_name = all_geos[0]['part_name']  # 如 "plane-zx"

    # .geo
    geo_path = os.path.join(output_dir, f'{prefix}.geo')
    write_geo(geo_path, part_name, merged_xs, merged_ys, merged_zs,
              merged_elem_node_counts, merged_elem_nodes)
    print(f"写入: {geo_path}")

    # .scl1~4
    var_info = []
    for scl_id in [1, 2, 3, 4]:
        if all_scls[scl_id]:
            scl_path = os.path.join(output_dir, f'{prefix}.scl{scl_id}')
            write_scalar(scl_path, var_names_scl[scl_id], all_scls[scl_id])
            print(f"写入: {scl_path}  ({var_names_scl[scl_id]}, "
                  f"{len(all_scls[scl_id])} 值)")
            var_info.append(('scalar per element',
                             var_names_scl[scl_id], f'scl{scl_id}'))

    # .vel
    if all_vels:
        vel_path = os.path.join(output_dir, f'{prefix}.vel')
        write_vector(vel_path, var_name_vel, all_vels)
        print(f"写入: {vel_path}  ({var_name_vel}, "
              f"{len(all_vels)} 值 = {len(all_vels) // 3} 单元 × 3)")
        var_info.append(('vector per element', var_name_vel, 'vel'))

    # .encas
    encas_path = os.path.join(output_dir, f'{prefix}.encas')
    write_encas(encas_path, prefix, var_info)
    print(f"写入: {encas_path}")

    # --- 校验 ---
    print(f"\n{'=' * 50}")
    print(f"合并完成")
    print(f"  总节点: {total_nodes}")
    print(f"  总单元: {total_elems}")
    print(f"  输出目录: {output_dir}")
    print(f"{'=' * 50}")

    # 校验变量值数与单元数匹配
    ok = True
    for scl_id in [1, 2, 3, 4]:
        if all_scls[scl_id]:
            if len(all_scls[scl_id]) != total_elems:
                print(f"  ❌ scl{scl_id} 值数 {len(all_scls[scl_id])} "
                      f"!= 单元数 {total_elems}")
                ok = False
    if all_vels:
        if len(all_vels) != total_elems * 3:
            print(f"  ❌ vel 值数 {len(all_vels)} "
                  f"!= 单元数×3 {total_elems * 3}")
            ok = False
    if ok:
        print("  ✅ 校验通过: 所有变量值数与单元数匹配")


# ============================================================
#  命令行入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description='合并 EnSight Parallel 导出的多个 CNODE 分区'
    )
    parser.add_argument('--input', '-i', required=True,
                        help='EnSight 导出目录（含 CNODE_* 子目录）')
    parser.add_argument('--output', '-o', required=True,
                        help='输出目录')
    parser.add_argument('--prefix', '-p', default='merged',
                        help='输出文件前缀（默认: merged）')
    args = parser.parse_args()

    merge(args.input, args.output, args.prefix)


if __name__ == '__main__':
    main()
