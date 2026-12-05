# -*- coding: utf-8 -*-
"""
Fig7_prediction_vs_truth.py —— 图 7 温度场真值 / 预测 / 误差对比
================================================================
输出：../Fig7_prediction_vs_truth.png / .pdf

直接读取 rollout 的逐帧场数据 result/kiln_rollout.pkl 重绘（不是 GIF 截屏），
因此与 Fig.2/Fig.3 完全同一套配色、三角剖分与坐标轴样式。

pkl 结构（由 rollout_kiln.py 写出）：
    [ [pred_v, true_v, pred_T, true_T], crds ]
      pred_v/true_v : (steps, N, 2)   速度
      pred_T/true_T : (steps, N, 1)   温度（K）
      crds          : (N, 2)          单元中心坐标 (x, z)

时间戳换算与 tools/render_kiln.py 一致：t = 82.8 + 0.2·step（秒）。
图中有意显示摄氏温度（与项目既有图习惯一致）。

运行：
    python Fig7_prediction_vs_truth.py
"""
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np                                                     # noqa: E402
import matplotlib.pyplot as plt                                        # noqa: E402

from _common import (DOUBLE_W, PROJECT_ROOT, axis_arrows,              # noqa: E402
                     mesh_triangulation, save, setup_style)

PKL = os.path.join(PROJECT_ROOT, 'result', 'kiln_rollout.pkl')

PICKS = [0, 33, 66, 99]     # 与论文正文一致：step 0/33/66/99
T_START, DT = 82.8, 0.2     # 与 tools/render_kiln.py 的默认口径一致


def load_rollout(path=PKL):
    """返回 (pred_T, true_T, crds)，温度单位为 K。"""
    if not os.path.isfile(path):
        raise SystemExit(
            f'找不到 {path}\n'
            '  请先运行 rollout_kiln.py 生成，或从 HPC 取回：\n'
            '  scp <your-hpc-alias>:~/kilnnet/result/kiln_rollout.pkl result/')
    with open(path, 'rb') as f:
        result, crds = pickle.load(f)
    pred_v, true_v, pred_T, true_T = result
    return pred_T[:, :, 0], true_T[:, :, 0], np.asarray(crds)


def main():
    setup_style()
    pred_T, true_T, crds = load_rollout()
    n_steps = pred_T.shape[0]
    picks = [p for p in PICKS if p < n_steps]
    if len(picks) < len(PICKS):
        print(f'  ⚠ pkl 只有 {n_steps} 步，实际绘制 {picks}')

    tri, (x, z) = mesh_triangulation(crds[:, 0], crds[:, 1], mirror_x=True)

    # 温度统一换算为 °C（与 render_kiln.py / 论文既有图一致）
    pred_C = pred_T[picks] - 273.15
    true_C = true_T[picks] - 273.15
    err_C = np.abs(pred_C - true_C)

    vmin = float(min(pred_C.min(), true_C.min()))
    vmax = float(max(pred_C.max(), true_C.max()))
    emax = float(err_C.max())

    nrow = len(picks)
    fig = plt.figure(figsize=(DOUBLE_W, 6.3))
    gs = fig.add_gridspec(nrow, 4, width_ratios=[1, 1, 1, 0.05],
                          wspace=0.12, hspace=0.13,
                          left=0.09, right=0.945, top=0.945, bottom=0.055)

    titles = ['CFD truth', 'Prediction', 'Absolute error']
    cmaps = ['turbo', 'turbo', 'hot']

    tpc_temp = None
    tpc_err = None

    for i, step in enumerate(picks):
        t_phys = T_START + step * DT
        for j, (field, title, cmap) in enumerate(zip(
                [true_C[i], pred_C[i], err_C[i]], titles, cmaps)):
            ax = fig.add_subplot(gs[i, j])

            if j < 2:
                tpc = ax.tripcolor(tri, field, shading='gouraud', cmap=cmap,
                                   vmin=vmin, vmax=vmax)
                tpc_temp = tpc
            else:
                tpc = ax.tripcolor(tri, field, shading='gouraud', cmap=cmap,
                                   vmin=0.0, vmax=emax)
                tpc_err = tpc

            ax.set_aspect('equal')
            ax.set_xlim(x.min(), x.max())
            ax.set_ylim(z.min(), z.max())
            ax.set_xticks([-9, -6, -3, 0, 3])
            ax.set_yticks([-2.5, 0, 2.5, 5, 7.5, 10, 12.5, 15])
            ax.tick_params(labelsize=6.5)

            if i < nrow - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel('x (m)', fontsize=7)
            if j > 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel('z (m)', fontsize=7)
            axis_arrows(ax, size=5)

            if i == 0:
                ax.set_title(title, fontsize=7.5, pad=5)
            if j == 0:
                pos = ax.get_position()
                fig.text(0.022, (pos.y0 + pos.y1) / 2,
                         f'step {step}\nt = {t_phys:.1f} s',
                         rotation=90, va='center', ha='center', fontsize=6.5)

    # 两条色标：温度（truth/prediction 共用）与误差，分别置于右侧上/下
    cax_top = fig.add_axes([0.958, 0.56, 0.012, 0.36])
    cb1 = fig.colorbar(tpc_temp, cax=cax_top)
    cb1.ax.tick_params(labelsize=6)
    cb1.outline.set_linewidth(0.5)
    cb1.set_label('Temperature (°C)', fontsize=6.5, labelpad=3)

    cax_bot = fig.add_axes([0.958, 0.10, 0.012, 0.36])
    cb2 = fig.colorbar(tpc_err, cax=cax_bot)
    cb2.ax.tick_params(labelsize=6)
    cb2.outline.set_linewidth(0.5)
    cb2.set_label('|Error| (°C)', fontsize=6.5, labelpad=3)

    save(fig, 'Fig7_prediction_vs_truth')


if __name__ == '__main__':
    main()
