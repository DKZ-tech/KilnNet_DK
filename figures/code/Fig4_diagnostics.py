# -*- coding: utf-8 -*-
"""
Fig4_diagnostics.py —— 图 4 逐点强形式约束的四条失效机制
=========================================================
输出：../Fig4_diagnostics.png / .pdf

内容：
  (a) 坏点主导：动量残差的累积贡献曲线（前 5% 节点 ≈ 98.4%）
  (b) 数据固有下界：真值场 vs 叠加 σ=0.05 m/s 扰动后的残差分布
  (c) 量级失衡：对流项 vs 时间项
  (d) 平滑化陷阱：邻居平均平滑使残差下降、但误差上升

⚠ 口径（与 tools/diagnose_physics.py 一致）：
   动量残差取**逐节点平方和**。论文 98.4% 即此口径；
   若改用向量 L2 范数会得到 ~63%，两者含义不同（能量集中度 vs 幅值集中度）。

⚠ 图例摆放：（b）图例置于左上空白区，不压数据；（d）两线在中段交叉，
   四个角落都被占用，因此不用图例，改用线端**直接标注**。

运行：
    python Fig4_diagnostics.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np                                                     # noqa: E402
import matplotlib.pyplot as plt                                        # noqa: E402

from _common import (C_BLUE, C_GREY, C_ORANGE, C_SKY, C_VERM,          # noqa: E402
                     DOUBLE_W, axis_arrows, grid_y, load_data,
                     panel, save, setup_style, to_t)

from utils.physics import lsq_gradient, lsq_laplacian, node_degree      # noqa: E402

DT, RHO, NU = 0.2, 0.35, 1.5e-4


def _neighbour_mean(phi, edge_index, num_nodes):
    """无向图上的 Jacobi 邻域平均（用于演示平滑化陷阱）。"""
    import torch
    src, dst = edge_index[0], edge_index[1]
    deg = torch.bincount(dst, minlength=num_nodes).clamp_min(1).to(phi.dtype)
    acc = torch.zeros_like(phi)
    acc.index_add_(0, dst, phi[src])
    return acc / deg.reshape(-1, *([1] * (phi.dim() - 1)))


def main():
    import torch
    setup_style()
    D = load_data(frames=20)
    pos = to_t(D['pos'])
    ei = to_t(D['ei'])
    N = pos.shape[0]
    mask = ((node_degree(ei, N) >= 3) & (to_t(D['nt']) == 0)).numpy()
    cache = {}

    mom_node, adv_all, dtdt_all = [], [], []
    for t in D['idx']:
        if t + 1 >= D['vel'].shape[0]:
            continue
        v = to_t(D['vel'][t + 1])
        dv = v - to_t(D['vel'][t])
        adv = (v.unsqueeze(-1) * lsq_gradient(v, ei, pos, cache=cache)).sum(dim=-2)
        gp = lsq_gradient(to_t(D['pre'][t]).unsqueeze(-1), ei, pos, cache=cache)[:, :, 0]
        lap = lsq_laplacian(v, ei, pos, cache=cache)
        r = dv / DT + adv + gp / RHO - NU * lap
        mom_node.append((r ** 2).sum(-1).numpy())

        gT = lsq_gradient(to_t(D['tem'][t + 1]).unsqueeze(-1), ei, pos,
                          cache=cache)[:, :, 0]
        adv_all.append((v * gT).sum(-1).abs().numpy())
        dtdt_all.append(((to_t(D['tem'][t + 1]) - to_t(D['tem'][t])) / DT)
                        .abs().numpy())

    mom = np.mean(mom_node, 0)[mask]
    adv = np.mean(adv_all, 0)[mask]
    dtdt = np.mean(dtdt_all, 0)[mask]

    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_W, 4.5))
    (ax1, ax2), (ax3, ax4) = axes

    # ---------- (a) 坏点主导 ----------
    s = np.sort(mom)[::-1]
    cum = np.cumsum(s) / s.sum() * 100
    frac = np.arange(1, len(s) + 1) / len(s) * 100
    ax1.plot(frac, cum, color=C_BLUE, lw=1.3)
    ax1.axvline(5, color=C_GREY, lw=0.7, ls='--')
    k5 = max(int(0.05 * len(s)) - 1, 0)
    ax1.annotate(f'top 5% → {cum[k5]:.1f}%', xy=(5, cum[k5]), xytext=(24, 56),
                 fontsize=7, arrowprops=dict(arrowstyle='->', lw=0.7))
    ax1.set_xlabel('Nodes ranked by momentum residual (%)')
    ax1.set_ylabel('Cumulative share (%)')
    ax1.set_xlim(0, 100)
    ax1.set_ylim(0, 101)
    grid_y(ax1)
    axis_arrows(ax1)
    panel(ax1, 'a', 'Bad-node dominance')

    # ---------- (b) 数据固有下界 ----------
    rng = np.random.default_rng(0)
    sigma_v = 0.05                       # A5 实测单步 RMSE_v (m/s)
    v_ref = to_t(D['vel'][D['idx'][1]])
    v_pert = v_ref + torch.as_tensor(rng.normal(0, sigma_v, size=v_ref.shape),
                                     dtype=v_ref.dtype)

    def _div_abs(v):
        g = lsq_gradient(v, ei, pos, cache=cache)
        return (g[:, 0, 0] + g[:, 1, 1]).abs().numpy()[mask]

    r_true, r_pert = _div_abs(v_ref), _div_abs(v_pert)
    lo = max(min(r_true.min(), r_pert.min()), 1e-6)
    bins = np.logspace(np.log10(lo), np.log10(max(r_true.max(), r_pert.max())), 50)
    ax2.hist(r_true, bins=bins, color=C_BLUE, histtype='step', lw=1.1,
             label=f'CFD truth (mean {r_true.mean():.1f})')
    ax2.hist(r_pert, bins=bins, color=C_VERM, histtype='step', lw=1.1, ls='--',
             label=f'+ noise σ={sigma_v} m/s (mean {r_pert.mean():.1f})')
    ax2.set_xscale('log')
    ax2.set_xlabel(r'$|\nabla\cdot\mathbf{v}|$ (s$^{-1}$)')
    ax2.set_ylabel('Node count')
    ax2.set_ylim(0, max(np.histogram(r_true, bins=bins)[0].max(),
                        np.histogram(r_pert, bins=bins)[0].max()) * 1.30)
    ax2.legend(handlelength=1.2, loc='upper left', fontsize=6.0,
               frameon=True, framealpha=0.95, edgecolor='none')
    grid_y(ax2)
    axis_arrows(ax2)
    panel(ax2, 'b', 'Data-intrinsic floor')

    # ---------- (c) 量级失衡 ----------
    vals = [adv.mean(), dtdt.mean()]
    ax3.bar([0, 1], vals, width=0.5, color=[C_ORANGE, C_SKY], edgecolor='none')
    for i, v in enumerate(vals):
        ax3.text(i, v * 1.12, f'{v:.1f}', ha='center', va='bottom', fontsize=7)
    ax3.set_yscale('log')
    ax3.set_xticks([0, 1])
    ax3.set_xticklabels(['Convection\n$|\\mathbf{v}\\cdot\\nabla T|$',
                         'Transient\n$|\\partial T/\\partial t|$'], fontsize=7)
    ax3.set_ylabel('Mean magnitude (K s$^{-1}$)')
    ax3.set_ylim(values_lo(vals) * 0.5, values_hi(vals) * 3.0)
    grid_y(ax3)
    axis_arrows(ax3)
    panel(ax3, 'c', 'Dimensional imbalance')

    # ---------- (d) 平滑化陷阱 ----------
    T0 = to_t(D['tem'][D['idx'][1]]).unsqueeze(-1)
    passes = [0, 1, 2, 4, 8, 16]
    res, err = [], []
    Ts = T0
    for i, lv in enumerate(passes):
        if i > 0:
            for _ in range(passes[i] - passes[i - 1]):
                Ts = _neighbour_mean(Ts, ei, N)
        g = lsq_gradient(Ts, ei, pos, cache=cache)[:, :, 0]
        res.append(float(torch.sqrt((g * g).sum(-1).mean())))
        err.append(float(torch.sqrt(((Ts - T0) ** 2).mean())))
    res, err = np.array(res), np.array(err)
    x = np.array(passes)
    ax4.plot(x, res / res[0], 'o-', color=C_BLUE, lw=1.2, ms=4)
    ax4.plot(x, err / err[-1], 's--', color=C_VERM, lw=1.2, ms=4)
    # 直接标注（不用图例，避免压线）
    ax4.text(x[-1] + 0.4, res[-1] / res[0] + 0.03,
             f'Residual\n{res[-1]:.0f} s$^{{-1}}$',
             color=C_BLUE, fontsize=6.5, va='bottom', ha='left')
    ax4.text(x[-1] + 0.4, 1.0, f'Error\n{err[-1]:.0f} K',
             color=C_VERM, fontsize=6.5, va='center', ha='left')
    ax4.set_xlabel('Neighbour-mean smoothing passes')
    ax4.set_ylabel('Normalized value')
    ax4.set_xlim(-0.6, 23)
    ax4.set_ylim(-0.04, 1.12)
    grid_y(ax4)
    axis_arrows(ax4)
    panel(ax4, 'd', 'Smoothing trap')

    fig.tight_layout(w_pad=2.2, h_pad=1.8)
    save(fig, 'Fig4_diagnostics')


def values_lo(v):
    return min(v)


def values_hi(v):
    return max(v)


if __name__ == '__main__':
    main()
