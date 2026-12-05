# -*- coding: utf-8 -*-
"""
可视化 Fluent 截面导出数据（单帧）。

用法:
    python visualize_export.py raw/kiln_section_000000.csv

产出:
    processed/kiln_section_000000_T.png   温度云图
    processed/kiln_section_000000_vmag.png  速度幅值云图
    processed/kiln_section_000000_vector.png 速度矢量(每N点采样)叠加温度底图

原理:
    数据是 plane-zx 截面( y 恒定 )上的点云, x 为窑轴, z 为截面坐标。
    用 tricontourf 在三角网格上插值填色, 等效 Fluent 的 contour 云图。
"""
import sys, os, csv
import numpy as np
from scipy.spatial import Delaunay
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "processed")
os.makedirs(OUT_DIR, exist_ok=True)

def load(path):
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f, skipinitialspace=True)
        rows = list(reader)
    def col(name):
        return np.array([float(r[name]) for r in rows])
    x = col("x-coordinate"); y = col("y-coordinate"); z = col("z-coordinate")
    T = col("temperature")
    vmag = col("velocity-magnitude")
    u = col("x-velocity"); w = col("z-velocity")
    return x, y, z, T, vmag, u, w

def masked_triangulation(x, z, factor=3.0):
    """
    对 L 形等非凸点云做三角剖分，并 mask 掉跨越空洞的长边三角形。
    factor: 边长中位数的倍数，大于该值的三角形视为跨洞并被剔除。
    """
    pts = np.column_stack([x, z])
    tri = Delaunay(pts)
    p0 = pts[tri.simplices[:, 0]]
    p1 = pts[tri.simplices[:, 1]]
    p2 = pts[tri.simplices[:, 2]]
    e01 = np.linalg.norm(p0 - p1, axis=1)
    e12 = np.linalg.norm(p1 - p2, axis=1)
    e20 = np.linalg.norm(p2 - p0, axis=1)
    edges = np.vstack([e01, e12, e20])
    med = np.median(edges)
    mask = np.any(edges > factor * med, axis=0)
    return mtri.Triangulation(x, z, tri.simplices, mask=mask), med

def save(fig, name):
    out = os.path.join(OUT_DIR, name)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("已保存:", out)

def main(path):
    x, y, z, T, vmag, u, w = load(path)
    stem = os.path.splitext(os.path.basename(path))[0]
    tri, med = masked_triangulation(x, z, factor=3.0)
    print(f"点数: {len(x)}  x范围[{x.min():.2f},{x.max():.2f}]  z范围[{z.min():.2f},{z.max():.2f}]")
    print(f"温度: [{T.min():.1f}, {T.max():.1f}] K  速度幅值: [{vmag.min():.2f}, {vmag.max():.2f}] m/s")
    print(f"三角剖分边长中位数: {med:.3f} m, 已剔除跨洞大三角形")

    # ---- 图1: 温度云图 (K) ----
    fig, ax = plt.subplots(figsize=(13, 5))
    tcf = ax.tricontourf(tri, T, levels=50, cmap="turbo")
    ax.tricontour(tri, T, levels=16, colors="k", linewidths=0.25, alpha=0.25)
    cb = fig.colorbar(tcf, ax=ax, pad=0.01)
    cb.set_label("温度 (K)")
    ax.set_xlabel("x — 窑轴方向 (m)")
    ax.set_ylabel("z — 截面坐标 (m)")
    ax.set_title(f"{stem}  plane-zx 截面温度场   (y={y[0]:.4f} m, {len(x)} 节点)")
    ax.set_aspect("equal", adjustable="box")
    save(fig, f"{stem}_T.png")

    # ---- 图2: 温度云图 (°C) ----
    Tc = T - 273.15
    fig, ax = plt.subplots(figsize=(13, 5))
    tcf = ax.tricontourf(tri, Tc, levels=50, cmap="turbo")
    ax.tricontour(tri, Tc, levels=16, colors="k", linewidths=0.25, alpha=0.25)
    cb = fig.colorbar(tcf, ax=ax, pad=0.01)
    cb.set_label("Static Temperature (°C)")
    ax.set_xlabel("x — 窑轴方向 (m)")
    ax.set_ylabel("z — 截面坐标 (m)")
    ax.set_title(f"{stem}  plane-zx 截面温度场   (y={y[0]:.4f} m, {len(x)} 节点)")
    ax.set_aspect("equal", adjustable="box")
    save(fig, f"{stem}_T_Celsius.png")

    # ---- 图3: 速度幅值云图 ----
    fig, ax = plt.subplots(figsize=(13, 5))
    tcf = ax.tricontourf(tri, vmag, levels=50, cmap="viridis")
    cb = fig.colorbar(tcf, ax=ax, pad=0.01)
    cb.set_label("速度幅值 (m/s)")
    ax.set_xlabel("x — 窑轴方向 (m)")
    ax.set_ylabel("z — 截面坐标 (m)")
    ax.set_title(f"{stem}  plane-zx 截面速度幅值场")
    ax.set_aspect("equal", adjustable="box")
    save(fig, f"{stem}_vmag.png")

    # ---- 图4: 温度底图 + 速度矢量(采样) ----
    step = max(1, len(x) // 400)
    fig, ax = plt.subplots(figsize=(13, 5))
    tcf = ax.tricontourf(tri, Tc, levels=40, cmap="turbo")
    ax.quiver(x[::step], z[::step], u[::step], w[::step],
              color="white", scale=60, width=0.004, alpha=0.9)
    cb = fig.colorbar(tcf, ax=ax, pad=0.01)
    cb.set_label("Static Temperature (°C)")
    ax.set_xlabel("x — 窑轴方向 (m)")
    ax.set_ylabel("z — 截面坐标 (m)")
    ax.set_title(f"{stem}  温度底图 + 截面内速度矢量 (每{step}点采样)")
    ax.set_aspect("equal", adjustable="box")
    save(fig, f"{stem}_vector.png")

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "raw/kiln_section_000000.csv"
    main(path)
