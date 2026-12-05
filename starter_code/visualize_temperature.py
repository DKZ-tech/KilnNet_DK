#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
visualize_temperature.py —— 真实 CFD 温度场可视化（多帧 GIF）
==========================================================
直接从 EnSight 导出的 .scl4（Static Temperature）读取多帧温度场，
用 masked_triangulation（剔除跨洞大三角形）画温度云图动画。

这是"真实 CFD 温度场长什么样"的可视化，不涉及 AI 预测。
用法:
  python starter_code/visualize_temperature.py --frames 30
"""

import argparse
import glob
import os
import numpy as np
from scipy.spatial import Delaunay
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from PIL import Image

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def read_geo(path):
    """从 .geo 读单元顶点坐标，返回 (xyz, cells)。"""
    lines = open(path).readlines()
    idx = 0
    idx += 2; idx += 2  # header + node/element id
    while lines[idx].strip() != 'part':
        idx += 1
    idx += 1; idx += 1; idx += 1  # part, id, name
    assert lines[idx].strip() == 'coordinates'
    idx += 1
    n = int(lines[idx].strip()); idx += 1
    xs, ys, zs = [], [], []
    for _ in range(n): xs.append(float(lines[idx].strip())); idx += 1
    for _ in range(n): ys.append(float(lines[idx].strip())); idx += 1
    for _ in range(n): zs.append(float(lines[idx].strip())); idx += 1
    xyz = np.column_stack([xs, ys, zs])
    assert lines[idx].strip() == 'nsided'
    idx += 1
    ne = int(lines[idx].strip()); idx += 1
    counts = []
    for _ in range(ne): counts.append(int(lines[idx].strip())); idx += 1
    all_ids = []
    while idx < len(lines):
        for v in lines[idx].strip().split():
            if v: all_ids.append(int(v) - 1)
        idx += 1
    cells = []
    pos = 0
    for c in counts:
        cells.append(all_ids[pos:pos + c]); pos += c
    return xyz, cells


def cell_centers(xyz, cells):
    centers = np.zeros((len(cells), 3), dtype=np.float32)
    for i, c in enumerate(cells):
        centers[i] = xyz[c].mean(axis=0)
    return centers


def read_temperature(frame_dir):
    """从一帧的 CNODE_* 分区读合并后的温度（scl4）。"""
    cnode_dirs = sorted(
        [d for d in glob.glob(os.path.join(frame_dir, 'CNODE_*')) if os.path.isdir(d)],
        key=lambda p: int(os.path.basename(p).split('_')[1])
    )
    temps = []
    for d in cnode_dirs:
        scl4 = glob.glob(os.path.join(d, '*.scl4'))[0]
        vals = []
        for l in open(scl4).readlines()[4:]:
            v = l.strip()
            if v:
                vals.append(float(v))
        temps += vals
    return np.asarray(temps)


def masked_triangulation(x, z, factor=3.0):
    pts = np.column_stack([x, z])
    tri = Delaunay(pts)
    p0, p1, p2 = pts[tri.simplices[:, 0]], pts[tri.simplices[:, 1]], pts[tri.simplices[:, 2]]
    e01 = np.linalg.norm(p0 - p1, axis=1)
    e12 = np.linalg.norm(p1 - p2, axis=1)
    e20 = np.linalg.norm(p2 - p0, axis=1)
    edges = np.vstack([e01, e12, e20])
    med = np.median(edges)
    mask = np.any(edges > factor * med, axis=0)
    return mtri.Triangulation(x, z, tri.simplices, mask=mask), med


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--step', type=int, default=10,
                    help='抽帧间隔（每隔 N 帧取 1 帧，N=10 即 2s 间隔，覆盖完整时间跨度）')
    ap.add_argument('--max_frames', type=int, default=0,
                    help='最多取前 N 帧（0=全部 517 帧按 step 抽样）')
    ap.add_argument('--root', default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'fluent_case'))
    ap.add_argument('--no_flip', action='store_true',
                    help='关闭水平镜像（默认已翻转，加此参数恢复原方向）')
    args = ap.parse_args()

    # 基准网格（已合并的第一帧）
    base_geo = os.path.join(args.root, 'CASE1ENSIGHT_MERGED', 'plane_zx.geo')
    xyz, cells = read_geo(base_geo)
    centers = cell_centers(xyz, cells)
    x, z = centers[:, 0], centers[:, 2]
    if not args.no_flip:
        x = -x  # 默认水平镜像（仅显示层取负，不动数据）

    # 时间步列表（全部帧，按名称里的时间步排序）
    import re
    frames = sorted(
        [f for f in os.listdir(args.root)
         if re.match(r'CASE1_TRANS-1-\d+\.\d+$', f) and
         os.path.isdir(os.path.join(args.root, f))],
        key=lambda f: float(re.search(r'-(\d+\.\d+)$', f).group(1))
    )
    if args.max_frames > 0:
        frames = frames[:args.max_frames]
    # 按 step 抽帧
    frames = frames[::args.step]
    print(f'共 {len(frames)} 帧参与动画（间隔 {args.step * 0.2:.1f}s）')

    # 读所有帧温度，同时记录每帧的真实时间
    all_T = []
    frame_times = []
    for f in frames:
        T = read_temperature(os.path.join(args.root, f))
        if len(T) != len(cells):
            raise ValueError(f'帧 {f} 温度点数 {len(T)} != 单元数 {len(cells)}')
        all_T.append(T)
        m = re.search(r'-(\d+\.\d+)$', f)
        frame_times.append(float(m.group(1)))
    all_T = np.stack(all_T)  # (frames, N)

    # 统一色标（摄氏）
    Tc = all_T - 273.15
    tmin, tmax = Tc.min(), Tc.max()

    tri, med = masked_triangulation(x, z)
    print(f'三角剖分边长中位数: {med:.3f} m')

    os.makedirs('videos', exist_ok=True)

    # 固定画布（figure + 坐标轴只建一次）
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.set_xlabel('x — 窑轴方向 (m)')
    ax.set_ylabel('z — 截面坐标 (m)')

    frames_out = []

    for s in range(all_T.shape[0]):
        t_phys = frame_times[s]  # 真实物理时间（从帧名读取）

        # 每帧清空重画（tricontourf 的 set_array 对三角填色有 bug，重画最可靠）
        ax.clear()
        tc = ax.tricontourf(tri, Tc[s], levels=50, cmap='turbo', vmin=tmin, vmax=tmax)
        ax.tricontour(tri, Tc[s], levels=16, colors='k', linewidths=0.25, alpha=0.25)
        ax.set_xlabel('x — 窑轴方向 (m)')
        ax.set_ylabel('z — 截面坐标 (m)')
        ax.set_aspect('equal', adjustable='box')
        ax.set_title(f'回转窑 plane-zx 截面温度场  t={t_phys:.1f}s  ({len(cells)} 单元)')

        fig.canvas.draw()
        buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        w, h = fig.canvas.get_width_height()
        frames_out.append(Image.fromarray(buf.reshape(h, w, 3)))
        if s == 0:
            fig.savefig('videos/temperature_start.png', dpi=130, bbox_inches='tight')
        if s == all_T.shape[0] - 1:
            fig.savefig('videos/temperature_end.png', dpi=130, bbox_inches='tight')

    out_gif = 'videos/temperature_cfd.gif'
    frames_out[0].save(out_gif, save_all=True, append_images=frames_out[1:],
                       duration=200, loop=0)
    plt.close(fig)
    print(f'温度场 GIF 已保存: {out_gif}，共 {len(frames_out)} 帧')
    print(f'温度范围: {tmin:.1f} ~ {tmax:.1f} °C')


if __name__ == '__main__':
    main()
