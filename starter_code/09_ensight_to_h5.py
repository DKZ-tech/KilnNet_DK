#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
09_ensight_to_h5.py
===================
把 EnSight Case Gold 导出的回转窑 plane-zx 截面数据，转换成 GNN 训练用的 H5 数据集。

数据流（本项目「唯一正确链路」的关键一环）：
  EnSight .geo(网格) + .scl(场数据)  →  H5(pos/velocity/pressure/node_type/edge_index)

核心设计（已与项目文档对齐，勿改）：
  - 节点 = 单元中心（EnSight 导出的变量是 per element 单元中心值，
    网格 .geo 里存的是顶点坐标 + nsided 多边形单元连接表）
  - 节点坐标 = 该单元所有顶点的平均（多边形质心近似），取 x/z 二维（截面 y≈0）
  - 边 = 共享一条棱（≥2 个共同顶点）的相邻单元对，双向边，符合「用真实网格拓扑」
  - 速度 = 2 维（x_velocity, z_velocity）；y 向速度在 z-x 截面不预测
  - node_type = 全 0（阶段一简化，边界类型后续从 Fluent 补导出）
  - 温度这阶段不参与（已在 .scl4 里，暂不写入 H5，后续【可完善】再接入）

用法：
  # 小数据集（前 30 帧，流程验证用）
  python 09_ensight_to_h5.py --frames 30 --out data/datapkls_small

  # 全量（517 帧）
  python 09_ensight_to_h5.py --frames 517 --out data/datapkls
"""

import os
import re
import glob
import argparse
import numpy as np
import h5py


# ============================================================
#  解析 EnSight Gold .geo 文件
# ============================================================

def read_geo(path):
    """解析 .geo 文件，返回 (节点坐标 xyz, 单元节点数列表, 单元节点连接表)."""
    with open(path) as f:
        lines = f.readlines()

    idx = 0
    idx += 2  # header "Fluent..." + "EnSight..."
    # 跳过可能的 "node id assign" / "element id assign"
    while idx < len(lines) and lines[idx].strip() not in ('part',):
        idx += 1

    assert lines[idx].strip() == 'part', f"期望 part, 实际 {lines[idx].strip()!r}"
    idx += 1
    part_id = lines[idx].strip(); idx += 1
    part_name = lines[idx].strip(); idx += 1

    assert lines[idx].strip() == 'coordinates', '期望 coordinates'
    idx += 1
    n_nodes = int(lines[idx].strip()); idx += 1

    xs, ys, zs = [], [], []
    for _ in range(n_nodes):
        xs.append(float(lines[idx].strip())); idx += 1
    for _ in range(n_nodes):
        ys.append(float(lines[idx].strip())); idx += 1
    for _ in range(n_nodes):
        zs.append(float(lines[idx].strip())); idx += 1

    xyz = np.column_stack([xs, ys, zs])  # (n_nodes, 3)

    assert lines[idx].strip() == 'nsided', '期望 nsided'
    idx += 1
    n_elems = int(lines[idx].strip()); idx += 1

    # 每个单元的顶点数
    counts = []
    for _ in range(n_elems):
        counts.append(int(lines[idx].strip())); idx += 1

    # 顶点编号（剩余所有行）
    all_ids = []
    while idx < len(lines):
        for v in lines[idx].strip().split():
            if v:
                all_ids.append(int(v) - 1)  # EnSight 从 1 开始，转 0 基
        idx += 1

    # 按 counts 切分
    cells = []
    pos = 0
    for c in counts:
        cells.append(all_ids[pos:pos + c])
        pos += c

    assert len(all_ids) == sum(counts), "顶点编号数 != 单元顶点数之和"
    return xyz, counts, cells


# ============================================================
#  解析标量文件 .scl（单元中心值）
# ============================================================

def read_scalar(path):
    """解析 .scl 文件，返回一维数组（每个单元一个值）。"""
    with open(path) as f:
        lines = f.readlines()
    # 跳过前 4 行：变量名 / part / part id / nsided
    vals = []
    for l in lines[4:]:
        v = l.strip()
        if v:
            vals.append(float(v))
    return np.asarray(vals, dtype=np.float32)


# ============================================================
#  单元中心坐标
# ============================================================

def cell_centers(xyz, cells):
    """每个单元的中心 = 其顶点坐标的平均。返回 (n_cells, 3)。"""
    centers = np.zeros((len(cells), 3), dtype=np.float32)
    for i, c in enumerate(cells):
        centers[i] = xyz[c].mean(axis=0)
    return centers


# ============================================================
#  单元邻接建边（真实网格拓扑）
# ============================================================

def build_adjacency(cells):
    """两个单元共享 ≥2 个顶点（共享一条棱）→ 相邻 → 连一条边。

    返回 edge_index (2, E)，双向边，int64。
    """
    n = len(cells)
    # 顶点 -> 包含该顶点的单元列表
    from collections import defaultdict
    vertex_to_cells = defaultdict(list)
    for ci, c in enumerate(cells):
        for v in c:
            vertex_to_cells[v].append(ci)

    # 通过共享顶点找相邻单元
    adj = defaultdict(set)
    for ci, c in enumerate(cells):
        neighbor_counts = defaultdict(int)
        for v in c:
            for cj in vertex_to_cells[v]:
                if cj != ci:
                    neighbor_counts[cj] += 1
        # 共享 ≥2 顶点 = 共享一条棱
        for cj, cnt in neighbor_counts.items():
            if cnt >= 2:
                adj[ci].add(cj)

    # 去重成边的列表（对称去重）
    edges = set()
    for ci in adj:
        for cj in adj[ci]:
            if ci < cj:
                edges.add((ci, cj))
    edges = sorted(edges)

    # 双向边
    src = []
    dst = []
    for a, b in edges:
        src.append(a); dst.append(b)
        src.append(b); dst.append(a)

    edge_index = np.asarray([src, dst], dtype=np.int64)
    return edge_index


# ============================================================
#  边界单元检测（真实网格拓扑：不共享的棱 = 外边界）
# ============================================================

def detect_boundary(cells):
    """检测边界单元：某单元至少有一条棱不与其他单元共享 → 边界单元。

    基于真实网格拓扑，无需几何假设。返回 (n_cells,) 的 bool 数组。
    node_type 约定：0=流体(内部)，1=边界。
    """
    from collections import defaultdict
    edge_to_cells = defaultdict(list)
    for ci, c in enumerate(cells):
        nv = len(c)
        for k in range(nv):
            e = tuple(sorted((int(c[k]), int(c[(k + 1) % nv]))))
            edge_to_cells[e].append(ci)

    boundary = np.zeros(len(cells), dtype=bool)
    for e, clist in edge_to_cells.items():
        if len(clist) == 1:  # 这条棱只属于一个单元 → 外边缘
            boundary[clist[0]] = True
    return boundary


# ============================================================
#  主流程
# ============================================================

def main():
    ap = argparse.ArgumentParser(description='EnSight -> H5 数据集')
    ap.add_argument('--frames', type=int, default=30, help='取前多少帧')
    ap.add_argument('--out', default='data/datapkls_small', help='输出目录')
    ap.add_argument('--base', default=None, help='基准帧 EnSight 目录(含 CNODE_*)')
    ap.add_argument('--fluent_dir', default=None, help='fluent_case 目录')
    args = ap.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    fluent_dir = (args.fluent_dir or os.path.join(project_root, 'fluent_case')).replace('\\', '/')

    # --- 加载基准帧网格（只用一次，因为所有帧网格一致） ---
    # 优先用已合并的基准，否则用第一帧合并
    base_merged = args.base or os.path.join(fluent_dir, 'CASE1ENSIGHT_MERGED')
    if os.path.exists(os.path.join(base_merged, 'plane_zx.geo')):
        geo_path = os.path.join(base_merged, 'plane_zx.geo')
        print(f"用已合并基准网格: {geo_path}")
        xyz, counts, cells = read_geo(geo_path)
    else:
        # 用第一帧 CASE1_TRANS-1-0.20 合并
        frame_dir = os.path.join(fluent_dir, 'CASE1_TRANS-1-0.20')
        geo_paths = sorted(glob.glob(os.path.join(frame_dir, 'CNODE_*', '*.geo')))
        print(f"用 {frame_dir} 的 {len(geo_paths)} 个分区合并网格")
        raise SystemExit("请先用 04_merge_ensight_partitions.py 合并，或用 --base 指定已合并 .geo")

    n_nodes_orig = xyz.shape[0]
    n_cells = len(cells)
    print(f"网格: {n_nodes_orig} 顶点, {n_cells} 单元")

    # 单元中心坐标
    centers = cell_centers(xyz, cells)  # (n_cells, 3)
    pos = centers[:, [0, 2]]            # 取 x, z 二维
    print(f"节点(单元中心)数: {n_cells}, 坐标形状: {pos.shape}")

    # 建立邻接边
    edge_index = build_adjacency(cells)
    print(f"邻接边(双向): {edge_index.shape[1]} 条")

    # --- 收集时间步 ---
    frames = sorted(
        [f for f in os.listdir(fluent_dir)
         if re.match(r'CASE1_TRANS-1-\d+\.\d+$', f) and
         os.path.isdir(os.path.join(fluent_dir, f))],
        key=lambda f: float(re.search(r'-(\d+\.\d+)$', f).group(1))
    )

    # 去重时间步数值
    time_steps = []
    for f in frames:
        t = float(re.search(r'-(\d+\.\d+)$', f).group(1))
        time_steps.append((t, f))

    time_steps = time_steps[:args.frames]
    print(f"取前 {len(time_steps)} 帧: {time_steps[0][0]:.2f} ~ {time_steps[-1][0]:.2f}")

    # --- 逐帧读取物理量 ---
    all_vx, all_vz, all_pres, all_temp = [], [], [], []
    for t, fname in time_steps:
        frame_dir = os.path.join(fluent_dir, fname)
        # 合并各 CNODE 分区的标量
        vx_parts, vz_parts, pres_parts, temp_parts = [], [], [], []
        cnode_dirs = sorted(
            [d for d in glob.glob(os.path.join(frame_dir, 'CNODE_*')) if os.path.isdir(d)],
            key=lambda p: int(os.path.basename(p).split('_')[1])
        )
        for d in cnode_dirs:
            # scl1=pressure, scl2=x_velocity, scl3=z_velocity, scl4=temperature
            scl1 = glob.glob(os.path.join(d, '*.scl1'))
            scl2 = glob.glob(os.path.join(d, '*.scl2'))
            scl3 = glob.glob(os.path.join(d, '*.scl3'))
            scl4 = glob.glob(os.path.join(d, '*.scl4'))
            pres_parts.append(read_scalar(scl1[0]))
            vx_parts.append(read_scalar(scl2[0]))
            vz_parts.append(read_scalar(scl3[0]))
            temp_parts.append(read_scalar(scl4[0]))

        pres = np.concatenate(pres_parts)
        vx = np.concatenate(vx_parts)
        vz = np.concatenate(vz_parts)
        temp = np.concatenate(temp_parts)

        if len(pres) != n_cells:
            raise ValueError(f"帧 {fname}: 压力值数 {len(pres)} != 单元数 {n_cells}")

        all_vx.append(vx)
        all_vz.append(vz)
        all_pres.append(pres)
        all_temp.append(temp)
        print(f"  t={t:6.2f}: pressure[{pres.mean():+.4f}] vx[{vx.mean():+.4f}] "
              f"vz[{vz.mean():+.4f}] temp[{temp.mean():+.1f}K]")

    # 组装数组
    vx = np.stack(all_vx)          # (T, N)
    vz = np.stack(all_vz)          # (T, N)
    pressure = np.stack(all_pres)  # (T, N)
    temperature = np.stack(all_temp)  # (T, N)
    velocity = np.stack([vx, vz], axis=-1)  # (T, N, 2)

    # 边界检测：0=流体(内部)，1=边界（真实网格拓扑，不共享棱=外边界）
    boundary = detect_boundary(cells)
    node_type = boundary.astype(np.int32)
    print(f"\n节点类型: 流体(内部) {int((~boundary).sum())} 个, 边界 {int(boundary.sum())} 个")

    # --- 时序划分：前60% train / 中20% valid / 后20% test（不随机打乱） ---
    T = velocity.shape[0]
    n_train = int(T * 0.6)
    n_valid = int(T * 0.2)
    # test = 剩余
    splits = {
        'train': (0, n_train),
        'valid': (n_train, n_train + n_valid),
        'test': (n_train + n_valid, T),
    }
    print(f"\n帧划分: train={splits['train']}, valid={splits['valid']}, test={splits['test']}")

    # --- 写 H5 ---
    out_dir = os.path.join(project_root, args.out)
    os.makedirs(out_dir, exist_ok=True)

    for split, (s, e) in splits.items():
        path = os.path.join(out_dir, f'{split}.h5')
        with h5py.File(path, 'w') as f:
            f.create_dataset('pos', data=pos.astype(np.float32))
            f.create_dataset('node_type', data=node_type)
            f.create_dataset('edge_index', data=edge_index)
            f.create_dataset('velocity', data=velocity[s:e].astype(np.float32))
            f.create_dataset('pressure', data=pressure[s:e].astype(np.float32))
            f.create_dataset('temperature', data=temperature[s:e].astype(np.float32))
        print(f"写入 {path}: velocity {velocity[s:e].shape}, "
              f"pressure {pressure[s:e].shape}, temperature {temperature[s:e].shape}")

    print(f"\n✅ 数据集完成: {out_dir}")
    print(f"   节点数 {n_cells}, 边数 {edge_index.shape[1]}, 帧数 {T}")
    print(f"   pos形状 {pos.shape}, velocity形状 {velocity.shape}")
    print(f"   edge_index 值范围: {edge_index.min()} ~ {edge_index.max()} (应 < {n_cells})")


if __name__ == '__main__':
    main()
