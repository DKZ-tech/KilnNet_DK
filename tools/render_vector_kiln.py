#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
render_vector_kiln.py —— 回转窑速度矢量对比（真值 vs 预测）
============================================================
读取 rollout_kiln.py 生成的 result/kiln_rollout.pkl，画速度矢量对比图/GIF。

关键处理（参考 starter_code/visualize_export.py 的矢量画法）：
  1. 5066 个单元中心全画箭头会糊成一团 → 抽稀采样（默认 ~400 个箭头）
  2. 箭头方向 = 速度方向，长度 = 速度大小
  3. 三栏：真值矢量 | 预测矢量 | 叠加（红=真值、蓝=预测，直观看方向偏差）

产出：videos/kiln_rollout_vector.gif + 起始帧 PNG
"""

import pickle
import os
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def load_result(path='result/kiln_rollout.pkl'):
    with open(path, 'rb') as f:
        result, crds = pickle.load(f)
    return result, crds


def render_vector(result, crds, n_arrows=400, time_dt=0.2, t_start=82.8,
                  out_dir='videos', flip_x=False):
    """三栏速度矢量对比 GIF：真值 | 预测 | 叠加。"""
    pred_v, true_v, pred_T, true_T = result
    steps = pred_v.shape[0]

    x, z = crds[:, 0], crds[:, 1]
    if flip_x:
        x = -x  # 水平镜像窑体
        pred_v = pred_v.copy()   # 坐标镜像时速度 x 分量同步取负，保证箭头方向一致
        true_v = true_v.copy()
        pred_v[:, :, 0] = -pred_v[:, :, 0]
        true_v[:, :, 0] = -true_v[:, :, 0]

    # 抽稀采样：均匀取 n_arrows 个点画箭头，避免 5066 个箭头糊成一团
    N = len(x)
    idx = np.linspace(0, N - 1, n_arrows).astype(int)
    idx = np.unique(idx)

    x_s, z_s = x[idx], z[idx]
    pred_v_s = pred_v[:, idx, :]   # (steps, n_arrows, 2)
    true_v_s = true_v[:, idx, :]

    # 速度幅值范围（统一箭头缩放）
    vmax = max(np.linalg.norm(pred_v_s, axis=-1).max(),
               np.linalg.norm(true_v_s, axis=-1).max())
    if vmax == 0:
        vmax = 1.0

    os.makedirs(out_dir, exist_ok=True)
    from PIL import Image

    # 固定画布，每帧重画
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    frames = []

    for s in range(steps):
        t_phys = t_start + s * time_dt

        for ax in axes:
            ax.clear()

        tvx, tvz = true_v_s[s, :, 0], true_v_s[s, :, 1]
        pvx, pvz = pred_v_s[s, :, 0], pred_v_s[s, :, 1]

        # 左：真值矢量
        axes[0].quiver(x_s, z_s, tvx, tvz, scale=vmax * 8, color='black',
                       width=0.002, headwidth=3)
        # 中：预测矢量
        axes[1].quiver(x_s, z_s, pvx, pvz, scale=vmax * 8, color='black',
                       width=0.002, headwidth=3)
        # 右：叠加（红=真值，蓝=预测）
        axes[2].quiver(x_s, z_s, tvx, tvz, scale=vmax * 8, color='red',
                       width=0.002, headwidth=3, alpha=0.8)
        axes[2].quiver(x_s, z_s, pvx, pvz, scale=vmax * 8, color='blue',
                       width=0.002, headwidth=3, alpha=0.8)

        for ax, t in zip(axes, ['Ground Truth', 'Prediction', 'Overlay (红=真值, 蓝=预测)']):
            ax.set_title(f'{t}\n速度矢量 t={t_phys:.1f}s')
            ax.set_xlabel('x (m)')
            ax.set_ylabel('z (m)')
            ax.set_aspect('equal', adjustable='box')

        axes[0].set_title(f'Ground Truth 速度矢量 t={t_phys:.1f}s')
        axes[1].set_title(f'Prediction 速度矢量 t={t_phys:.1f}s')
        axes[2].set_title(f'Overlay 红=真值·蓝=预测 t={t_phys:.1f}s')

        fig.canvas.draw()
        buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        w, h = fig.canvas.get_width_height()
        frames.append(Image.fromarray(buf.reshape(h, w, 3)))
        if s == 0:
            fig.savefig(os.path.join(out_dir, 'kiln_rollout_vector_start.png'),
                        dpi=130, bbox_inches='tight')

    out_gif = os.path.join(out_dir, 'kiln_rollout_vector.gif')
    frames[0].save(out_gif, save_all=True, append_images=frames[1:],
                   duration=200, loop=0)
    plt.close(fig)
    print(f'速度矢量 GIF 已保存: {out_gif}，共 {len(frames)} 帧')


def main():
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    ap = argparse.ArgumentParser()
    ap.add_argument('--result', default=os.path.join(PROJECT_ROOT, 'result', 'kiln_rollout.pkl'))
    ap.add_argument('--n_arrows', type=int, default=400, help='采样箭头数（太少看不清流场，太多糊成一团）')
    ap.add_argument('--out_dir', default=os.path.join(PROJECT_ROOT, 'videos'))
    ap.add_argument('--no_flip', action='store_true',
                    help='关闭水平镜像（默认已翻转，加此参数恢复原方向）')
    args = ap.parse_args()

    result, crds = load_result(args.result)
    print(f'结果: pred_v {result[0].shape}, true_v {result[1].shape}')
    render_vector(result, crds, n_arrows=args.n_arrows, out_dir=args.out_dir,
                  flip_x=not args.no_flip)


if __name__ == '__main__':
    main()
