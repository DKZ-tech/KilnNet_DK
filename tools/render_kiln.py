#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
render_kiln.py —— 回转窑 rollout 结果可视化：预测 vs 真值 对比
============================================================
读取 rollout_kiln.py 生成的 result/kiln_rollout.pkl。

结果结构（4 数组）：[pred_v(速度预测), true_v(速度真值), pred_T(温度预测), true_T(温度真值)]
各数组形状 (steps, N, ...)，v 是 (steps,N,2)，T 是 (steps,N,1)。

默认展示【温度场】对比（最关心的物理量）：
  三栏：真值温度 | 预测温度 | 温度误差(|差值|)
也可用 --field velocity 展示速度场对比。

关键（已修正）：masked_triangulation 剔除跨洞大三角形；固定画布避免 colorbar 累积乱码。
"""

import pickle
import os
import argparse
import numpy as np
from scipy.spatial import Delaunay
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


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


def load_result(path='result/kiln_rollout.pkl'):
    with open(path, 'rb') as f:
        result, crds = pickle.load(f)
    return result, crds


def render(result, crds, field='temperature', time_dt=0.2, t_start=82.8,
           out_dir='videos', flip_x=False):
    """三栏对比 GIF：真值 | 预测 | 误差。field 选 temperature 或 velocity。"""
    pred_v, true_v, pred_T, true_T = result
    steps = pred_v.shape[0]

    x, z = crds[:, 0], crds[:, 1]
    if flip_x:
        x = -x  # 水平镜像（左右翻转窑体，仅显示层取负，不动数据）
    tri, med = masked_triangulation(x, z, factor=3.0)
    print(f'三角剖分边长中位数: {med:.3f} m（已剔除跨洞大三角形）')

    if field == 'temperature':
        pred_f = pred_T[:, :, 0]      # (steps, N)
        true_f = true_T[:, :, 0]
        label = 'Temperature (°C)'
        cmap = 'turbo'
        pred_f = pred_f - 273.15
        true_f = true_f - 273.15
        title_msg = 'Temperature'
    else:  # velocity
        pred_f = np.linalg.norm(pred_v, axis=-1)   # 速度幅值
        true_f = np.linalg.norm(true_v, axis=-1)
        label = 'Velocity magnitude (m/s)'
        cmap = 'viridis'
        title_msg = 'Velocity'

    err = np.abs(pred_f - true_f)
    vmin = min(pred_f.min(), true_f.min())
    vmax = max(pred_f.max(), true_f.max())
    emax = err.max()

    os.makedirs(out_dir, exist_ok=True)
    from PIL import Image
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    # 固定画布（figure 只建一次），每帧 ax.clear() 重画（避免 tricontourf set_array 不更新）
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.5))

    # colorbar 也只在循环外建一次（基于固定的 ScalarMappable，不依赖每帧的 tricontourf），
    # 这样既不会累积乱码，也能稳定显示色标
    cbar_mappable = ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=cmap)
    cbar_err = ScalarMappable(norm=Normalize(vmin=0, vmax=emax), cmap='hot')

    cbar1 = fig.colorbar(cbar_mappable, ax=axes[0], pad=0.02, shrink=0.85)
    cbar1.set_label(label)
    cbar2 = fig.colorbar(cbar_mappable, ax=axes[1], pad=0.02, shrink=0.85)
    cbar2.set_label(label)
    cbar3 = fig.colorbar(cbar_err, ax=axes[2], pad=0.02, shrink=0.85)
    cbar3.set_label(f'|Error|')

    frames = []

    for s in range(steps):
        t_phys = t_start + s * time_dt

        for ax in axes:
            ax.clear()

        tc = axes[0].tricontourf(tri, true_f[s], levels=50, cmap=cmap, vmin=vmin, vmax=vmax)
        axes[0].tricontour(tri, true_f[s], levels=16, colors='k', linewidths=0.25, alpha=0.25)
        pc = axes[1].tricontourf(tri, pred_f[s], levels=50, cmap=cmap, vmin=vmin, vmax=vmax)
        axes[1].tricontour(tri, pred_f[s], levels=16, colors='k', linewidths=0.25, alpha=0.25)
        ec = axes[2].tricontourf(tri, err[s], levels=50, cmap='hot', vmin=0, vmax=emax)

        for ax, t in zip(axes, ['Ground Truth', 'Prediction', '|Error|']):
            ax.set_title(f'{t}\n{title_msg} t={t_phys:.1f}s')
            ax.set_xlabel('x (m)')
            ax.set_ylabel('z (m)')
            ax.set_aspect('equal', adjustable='box')

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())   # (h, w, 4) 新版 matplotlib
        frames.append(Image.fromarray(buf[..., :3]))  # 取 RGB 前三通道
        if s == 0:
            fig.savefig(os.path.join(out_dir, f'kiln_rollout_{field}_start.png'),
                        dpi=130, bbox_inches='tight')

    out_gif = os.path.join(out_dir, f'kiln_rollout_{field}.gif')
    frames[0].save(out_gif, save_all=True, append_images=frames[1:],
                   duration=200, loop=0)
    plt.close(fig)
    print(f'{title_msg} GIF 已保存: {out_gif}，共 {len(frames)} 帧')


def main():
    # 项目根目录，保证从任意 cwd 运行都能定位 result/videos
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    ap = argparse.ArgumentParser()
    ap.add_argument('--field', default='temperature', choices=['temperature', 'velocity'])
    ap.add_argument('--result', default=os.path.join(PROJECT_ROOT, 'result', 'kiln_rollout.pkl'))
    ap.add_argument('--out_dir', default=os.path.join(PROJECT_ROOT, 'videos'))
    ap.add_argument('--no_flip', action='store_true',
                    help='关闭水平镜像（默认已翻转，加此参数恢复原方向）')
    args = ap.parse_args()

    result, crds = load_result(args.result)
    print(f'结果: pred_v {result[0].shape}, true_v {result[1].shape}, '
          f'pred_T {result[2].shape}, true_T {result[3].shape}')
    render(result, crds, field=args.field, out_dir=args.out_dir, flip_x=not args.no_flip)


if __name__ == '__main__':
    main()
