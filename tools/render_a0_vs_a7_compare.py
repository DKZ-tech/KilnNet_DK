#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
render_a0_vs_a7_compare.py —— A0 vs A7（本文方法）双档 rollout 对比动画
============================================================
与 render_kiln.py 完全独立：不读也不写 result/kiln_rollout.pkl 与
videos/kiln_rollout_*.gif，所有产物落在新目录 videos/ablation_compare/。
改编自 render_ablation_compare.py（原 A0 vs A5），用于汇报/演示用途：
直观展示 A0（单步训练基线）在 rollout 中逐渐失真，A7（多步展开训练，
k=8/batch=1/last_only）保持贴近真值。

输入（由 hpc/rollout_compare_a0_a5.sbatch 生成 A0，
      hpc/rollout_compare_a7.sbatch 生成 A7）：
    result/ablation_compare/A0_s42_rollout.pkl
    result/ablation_compare/A7_s42_rollout.pkl
每个 pkl 为 [ [pred_v, true_v, pred_T, true_T], crds ]

输出：
    videos/ablation_compare/A0_vs_A7_temperature.gif / .png（起始帧）
    videos/ablation_compare/A0_vs_A7_velocity.gif    / .png
    videos/ablation_compare/A0_vs_A7_metrics.json    （两档逐步 RMSE 曲线）

版面（2×3）：
    左列   真值（当前帧）  |  逐步 RMSE 曲线（两档，游标跟随当前帧）
    中列   A0 预测         |  A0 误差场
    右列   A7 预测         |  A7 误差场
    A0 / A7 共享同一色标与误差色标，可直接目视比较。

用法：
    python tools/render_a0_vs_a7_compare.py
    python tools/render_a0_vs_a7_compare.py --field velocity
    python tools/render_a0_vs_a7_compare.py --root . --steps 100
"""

import argparse
import json
import os
import pickle
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'docs', 'Pictures', 'paper_figures', 'code'))

from _common import draw_field, setup_style  # noqa: E402  真实单元着色，贴合截面

ARMS = ('A0', 'A7')
ARM_TITLE = {'A0': 'A0 data-only (single-step)',
            'A7': 'A7 pushforward (k=8)'}


def load_pkl(root, arm, seed=42):
    p = os.path.join(root, 'result', 'ablation_compare', f'{arm}_s{seed}_rollout.pkl')
    if not os.path.exists(p):
        raise FileNotFoundError(
            f'缺少 {p}\n请先在 HPC 上运行：sbatch hpc/rollout_compare_a0_a5.sbatch')
    with open(p, 'rb') as f:
        result, crds = pickle.load(f)
    pred_v, true_v, pred_T, true_T = [np.asarray(a) for a in result]
    return dict(pred_v=pred_v, true_v=true_v, pred_T=pred_T, true_T=true_T), np.asarray(crds)


def rmse_curve(a, b):
    return np.array([float(np.sqrt(np.mean((a[s] - b[s]) ** 2)))
                     for s in range(a.shape[0])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=PROJECT_ROOT)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--field', choices=['temperature', 'velocity'], default='temperature')
    ap.add_argument('--steps', type=int, default=100)
    ap.add_argument('--dt', type=float, default=0.2)
    ap.add_argument('--t_start', type=float, default=82.8)
    ap.add_argument('--fps', type=float, default=5.0)
    args = ap.parse_args()

    out_dir = os.path.join(args.root, 'videos', 'ablation_compare')
    os.makedirs(out_dir, exist_ok=True)

    data, crds = {}, None
    for arm in ARMS:
        d, crds = load_pkl(args.root, arm, args.seed)
        data[arm] = d

    x, z = crds[:, 0], crds[:, 1]
    n = min(args.steps, *[data[a]['pred_T'].shape[0] for a in ARMS])

    # ---- 场与误差：统一到同一物理量 ----
    if args.field == 'temperature':
        def field_of(a, s):        # K -> °C
            return a['pred_T'][s, :, 0] - 273.15
        def true_of(s):
            return data['A0']['true_T'][s, :, 0] - 273.15
        label, cmap, err_label = 'Temperature (°C)', 'turbo', '|Error| (K)'
    else:
        def field_of(a, s):
            return np.linalg.norm(a['pred_v'][s], axis=-1)
        def true_of(s):
            return np.linalg.norm(data['A0']['true_v'][s], axis=-1)
        label, cmap, err_label = 'Velocity magnitude (m/s)', 'viridis', '|Error| (m/s)'

    truth_all = np.stack([true_of(s) for s in range(n)])
    pred_all = {a: np.stack([field_of(data[a], s) for s in range(n)]) for a in ARMS}

    # 共享色标：按真值的分位数取，避免个别极值把整幅图压平
    vmin = float(np.percentile(truth_all, 0.5))
    vmax = float(np.percentile(truth_all, 99.5))

    # 误差色标**逐帧自适应**：rollout 起初误差≈0，若用全轨迹最大值做上限，
    # 前面几十帧的误差图会全黑，看不出任何结构。上限取当前帧两档误差的
    # 高分位（至少 1 K），并做时间平滑，避免色标逐帧抖动。
    errs = {a: np.abs(pred_all[a] - truth_all) for a in ARMS}
    e_now = np.array([max(float(np.percentile(errs[a][s], 99.0)) for a in ARMS)
                      for s in range(n)])
    e_now = np.maximum(e_now, 1.0)
    # 前向累积最大 + 指数平滑：色标只会变宽、不会回缩，观感稳定
    e_run = np.maximum.accumulate(e_now)
    e_smooth = np.empty_like(e_run)
    acc = e_run[0]
    for s in range(n):
        acc = max(acc, e_run[s])
        e_smooth[s] = acc

    curve = {a: rmse_curve(pred_all[a], truth_all) for a in ARMS}

    setup_style()

    # ---- 版面 ----
    # 截面 bbox 宽高比约 0.74（高 > 宽）。若每格画成正方形，回转窑截面只占
    # 中间一小块、四周全是留白。这里按该比例定格子尺寸，并把显示范围裁到
    # bbox（留 2% 边距），让窑体尽量充满每个面板。
    # draw_field() 默认 mirror_x=True，内部把 x 取负再画；xlim 必须用镶镜后
    # 的坐标范围，否则会跟实际绘制的点错位，看起来像只画了一半窑体。
    padx = 0.02 * float(x.max() - x.min())
    padz = 0.02 * float(z.max() - z.min())
    xlim = (-float(x.max()) - padx, -float(x.min()) + padx)
    zlim = (float(z.min()) - padz, float(z.max()) + padz)
    ratio = (xlim[1] - xlim[0]) / (zlim[1] - zlim[0])

    W, H = 7.6, 8.4
    w_in = 2.30                                   # 单格宽（英寸）
    fw = w_in / W
    fh = (w_in / ratio) / H                       # 单格高，保持截面比例
    gapx = 0.009
    x0 = 0.026
    xs = [x0 + i * (fw + gapx) for i in range(3)]
    y0 = 0.945 - fh                               # 上排底边
    y1 = y0 - fh - 0.072                          # 下排底边

    fig = plt.figure(figsize=(W, H))

    ax_gt = fig.add_axes([xs[0], y0, fw, fh])
    ax_p = {ARMS[0]: fig.add_axes([xs[1], y0, fw, fh]),
            ARMS[1]: fig.add_axes([xs[2], y0, fw, fh])}
    ax_curve = fig.add_axes([xs[0], y1, fw, fh])
    ax_e = {ARMS[0]: fig.add_axes([xs[1], y1, fw, fh]),
            ARMS[1]: fig.add_axes([xs[2], y1, fw, fh])}
    field_axes = [ax_gt] + list(ax_p.values()) + list(ax_e.values())

    # 色标：两条细横条置底（上=温度、下=误差），不占用场面板空间
    cax1 = fig.add_axes([xs[0], 0.068, xs[2] + fw - xs[0], 0.012])
    cax2 = fig.add_axes([xs[0], 0.026, xs[2] + fw - xs[0], 0.012])
    sm = plt.cm.ScalarMappable(norm=plt.Normalize(vmin=vmin, vmax=vmax), cmap=cmap)
    sme = plt.cm.ScalarMappable(norm=plt.Normalize(vmin=0, vmax=e_smooth[0]), cmap='hot')
    cb1 = fig.colorbar(sm, cax=cax1, orientation='horizontal')
    cb1.set_label(label, fontsize=6.5, labelpad=1.5)
    cb1.ax.tick_params(labelsize=5.5, length=2, pad=1)
    cb1.outline.set_linewidth(0.3)
    cb2 = fig.colorbar(sme, cax=cax2, orientation='horizontal')
    cb2.set_label(f'{err_label}   (per-frame scale)', fontsize=6.5, labelpad=1.5)
    cb2.ax.tick_params(labelsize=5.5, length=2, pad=1)
    cb2.outline.set_linewidth(0.3)

    col = {'A0': '#8C8C8C', 'A7': '#D55E00'}
    for a in ARMS:
        ax_curve.plot(np.arange(n) + 1, curve[a], lw=1.3, color=col[a], label=a)
    ax_curve.set_xlabel('rollout step', fontsize=7, labelpad=2)
    ax_curve.set_ylabel('RMSE (K)', fontsize=7, labelpad=2)
    ax_curve.tick_params(labelsize=6, length=2)
    ax_curve.grid(color='#E6E6E6', lw=0.5)
    ax_curve.set_axisbelow(True)
    ax_curve.set_xlim(0, n)
    ax_curve.set_ylim(0, 1.08 * max(curve[a].max() for a in ARMS))
    ax_curve.legend(fontsize=6.5, loc='upper left', handlelength=1.2,
                    borderpad=0.2, labelspacing=0.25)
    for s in ('top', 'right'):
        ax_curve.spines[s].set_visible(False)
    cursors = {a: ax_curve.axvline(1, color=col[a], lw=0.7, ls=':') for a in ARMS}

    sup = fig.suptitle('', fontsize=8.5)

    frames = []
    from PIL import Image
    for s in range(n):
        for ax in field_axes:
            ax.clear()
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)

        draw_field(ax_gt, x, z, truth_all[s], cmap=cmap,
                   norm=plt.Normalize(vmin, vmax), shading='gouraud')
        en = float(e_smooth[s])
        for a in ARMS:
            draw_field(ax_p[a], x, z, pred_all[a][s], cmap=cmap,
                       norm=plt.Normalize(vmin, vmax), shading='gouraud')
            draw_field(ax_e[a], x, z, errs[a][s], cmap='hot',
                       norm=plt.Normalize(0, en), shading='gouraud')
            cursors[a].set_xdata([s + 1, s + 1])
        # draw_field 会 autoscale，逐帧重新锁定到截面 bbox，防止窑体缩水
        for ax in field_axes:
            ax.set_xlim(*xlim)
            ax.set_ylim(*zlim)
            ax.set_aspect('equal', adjustable='box')
        sme.set_clim(0, en)
        cb2.update_normal(sme)

        # ax.clear() 会连标题一起清掉；set_title 返回的 Text 在 clear 后
        # 已脱离画布，必须每帧重新调用 set_title（不能只 set_text）
        ax_gt.set_title('Ground truth', fontsize=7, pad=2)
        for a in ARMS:
            ax_p[a].set_title(ARM_TITLE[a].split(' ', 1)[0], fontsize=7, pad=2)
            ax_e[a].set_title(f'{a} error', fontsize=7, pad=2)
        ax_curve.set_title(f'RMSE   A0 {curve["A0"][s]:.1f}   '
                           f'A7 {curve["A7"][s]:.1f}', fontsize=7, pad=2)

        sup.set_text(f'{args.field.capitalize()}    '
                     f't = {args.t_start + s * args.dt:.1f} s    '
                     f'step {s + 1}/{n}')

        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
        if s == 0:
            fig.savefig(os.path.join(out_dir, f'A0_vs_A7_{args.field}_start.png'), dpi=130)

    out_gif = os.path.join(out_dir, f'A0_vs_A7_{args.field}.gif')
    frames[0].save(out_gif, save_all=True, append_images=frames[1:],
                   duration=int(1000 / args.fps), loop=0)
    plt.close(fig)

    with open(os.path.join(out_dir, f'A0_vs_A7_{args.field}_metrics.json'), 'w',
              encoding='utf-8') as f:
        json.dump({'field': args.field, 'steps': n,
                   'rmse': {a: curve[a].tolist() for a in ARMS},
                   'final': {a: float(curve[a][-1]) for a in ARMS}}, f, indent=2)

    print(f'{out_gif}  ({len(frames)} 帧)')
    for a in ARMS:
        print(f'  {a}: step1={curve[a][0]:.3f}  step{n}={curve[a][-1]:.3f}')


if __name__ == '__main__':
    main()
