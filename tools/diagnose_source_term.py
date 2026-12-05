#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
diagnose_source_term.py —— 源项诊断与可视化（论文素材生成器）
================================================================================
输出三样东西（对应论文中的"源项反演"图表）：

  1. 数值报告（屏幕 + result/source_term_report.txt）
       · 真实源项的统计量（均值/标准差/时均幅值分位）
       · 源项空间结构：高 |S| 区（火焰带）温度 vs 低 |S| 区温度、质心坐标
       · 若提供训练好的 checkpoint：学习到的 S_θ 与真值 S 的
         R² / Pearson 相关系数 / 归一化 RMSE（在真值状态上评估）
  2. 图 result/source_term_field.png
       真值 |S| 分布  |  学习 |S| 分布  |  真值-预测散点（+ R² 标注）
  3. 供论文引用的定量结论

用法
----
  # 只看真值源项（不需要模型）
  python diagnose_source_term.py --dataset data/datapkls_120 --frames 60

  # 加上训练好的模型，比较"学到的源项"与真值（论文核心图）
  python diagnose_source_term.py --dataset data/datapkls_120 --frames 60 \
      --ckpt checkpoint/kiln_src.pth

  # 恢复 Fluent 原始方向（默认水平镜像 x→-x，与 render_kiln.py 一致）
  python diagnose_source_term.py --no_flip

原理（重要）
------------
源项目标由能量方程反演得到，不需要任何标注：
    S_i ≈ ∫_Ωi [ρcp·∂T/∂t + ρcp·v·∇T − k∇²T]   （控制体积分，W/m 单位厚度）
即 utils.source_term.precompute_source_stats() 计算的真值积分能量残差。

⚠ 注意：S 有正负（放热/吸热）。做空间结构分析时**必须用 |S|**——
带符号平均会让放热与吸热区互相抵消，看不到与火焰带的一致性。
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.source_term import SourceNet, precompute_source_stats

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri as mtri    # noqa: E402

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False


def masked_triangulation(x, z, factor=3.0):
    """L 形非凸截面的安全三角剖分：边长 > factor×中位数 的三角形视为跨洞并 mask。

    （与 starter_code/visualize_export.py 同一约定，避免 tricontourf 跨越凹陷区造假）
    """
    from scipy.spatial import Delaunay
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
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default=os.path.join(PROJECT_ROOT, 'data', 'datapkls_120'))
    ap.add_argument('--split', default='train')
    ap.add_argument('--frames', type=int, default=60, help='用于统计的帧数')
    ap.add_argument('--ckpt', default=None, help='含 source_net 的 checkpoint（可选）')
    ap.add_argument('--src_hidden', type=int, default=64, help='源项 MLP 宽度（须与训练一致）')
    ap.add_argument('--src_depth', type=int, default=3, help='源项 MLP 深度（须与训练一致）')
    ap.add_argument('--out', default=os.path.join(PROJECT_ROOT, 'result', 'source_term_field.png'))
    ap.add_argument('--report', default=os.path.join(PROJECT_ROOT, 'result', 'source_term_report.txt'))
    ap.add_argument('--dt', type=float, default=0.2)
    ap.add_argument('--rho', type=float, default=0.35)
    ap.add_argument('--cp', type=float, default=1100.0)
    ap.add_argument('--kcond', type=float, default=None)
    ap.add_argument('--no_flip', action='store_true',
                    help='不翻转（默认水平镜像 x→-x，与 render_kiln.py 一致）')
    args = ap.parse_args()

    k = args.kcond if args.kcond is not None else 1.4e-4 * args.rho * args.cp
    lines = []

    def log(s=''):
        print(s)
        lines.append(s)

    log('=' * 74)
    log('源项反演诊断（S = 真值积分能量残差 = 能量方程中缺失的燃烧放热项）')
    log('=' * 74)
    log(f'数据集: {args.dataset}/{args.split}.h5   帧数: {args.frames}')
    log(f'物理常数: dt={args.dt}s  ρ={args.rho}  cp={args.cp}  k={k:.4f} W/(m·K)')

    # ---------------- 1. 真值源项 ----------------
    st = precompute_source_stats(args.dataset, split=args.split, dt=args.dt,
                                 rho=args.rho, cp=args.cp, k=k,
                                 max_frames=args.frames)
    S = st['S']                                   # (n,N) 对应帧 1..n
    n, N = S.shape
    log()
    log(f'[真值源项] 样本 {n} 帧 × {N} 节点')
    log(f'  均值={S.mean():.4e}  标准差={S.std():.4e}  (W/m，单位厚度)')
    log(f'  分位: 1%={np.percentile(S, 1):.3e}  50%={np.percentile(S, 50):.3e}  '
        f'99%={np.percentile(S, 99):.3e}')
    log(f'  正负占比: S>0 放热 {100 * (S > 0).mean():.1f}%  '
        f'S<0 吸热 {100 * (S < 0).mean():.1f}%   ← 因此必须用 |S| 做结构分析')

    # 载入真值场用于空间结构分析
    import h5py
    with h5py.File(os.path.join(args.dataset, args.split + '.h5'), 'r') as f:
        pos_np = f['pos'][:]
        nt_np = f['node_type'][:]
        T_all = f['temperature'][1:n + 1]         # 与 S 帧对齐
    s_amp = np.abs(S).mean(axis=0)                # (N,) 时均源项幅值
    T_mean = T_all.mean(axis=0)

    hi = s_amp >= np.percentile(s_amp, 90)
    lo = s_amp <= np.percentile(s_amp, 10)
    log()
    log('[源项空间结构] 高 |S| 区 vs 低 |S| 区')
    log(f'  高 |S| 区(前10%，{hi.sum()} 节点): 均温 {T_mean[hi].mean():.1f} K, '
        f'质心 x={pos_np[hi, 0].mean():.2f} z={pos_np[hi, 1].mean():.2f}')
    log(f'  低 |S| 区(后10%，{lo.sum()} 节点): 均温 {T_mean[lo].mean():.1f} K, '
        f'质心 x={pos_np[lo, 0].mean():.2f} z={pos_np[lo, 1].mean():.2f}')
    log(f'  温差 = {T_mean[hi].mean() - T_mean[lo].mean():.1f} K '
        f'→ 高源项区对应燃烧器火焰带（与 docs 发现②的"高残差区更热"一致）')
    log(f'  |S| 与 T 的空间 Pearson 相关 = {np.corrcoef(s_amp, T_mean)[0, 1]:.3f}')

    # ---------------- 2. 学习到的源项（可选）----------------
    S_pred_node = None
    if args.ckpt:
        if not os.path.isfile(args.ckpt):
            log(f'\n⚠ checkpoint 不存在: {args.ckpt}（跳过学习源项对比）')
        else:
            ckpt = torch.load(args.ckpt, map_location='cpu')
            if 'source_net' not in ckpt:
                log(f'\n⚠ checkpoint 中没有 source_net（该次训练未启用 --source_term），跳过对比')
            else:
                net = SourceNet(hidden=args.src_hidden, depth=args.src_depth)
                net.load_state_dict(ckpt['source_net'])
                net.eval()
                # 在真值状态上评估 S_θ（与训练监督口径一致）
                feats = []
                with h5py.File(os.path.join(args.dataset, args.split + '.h5'), 'r') as f:
                    vel = f['velocity'][1:n + 1]
                for i in range(n):
                    feats.append(np.hstack([pos_np, T_all[i].reshape(-1, 1),
                                            vel[i], nt_np.reshape(-1, 1)]))
                F = torch.tensor(np.stack(feats), dtype=torch.float32)   # (n,N,6)
                with torch.no_grad():
                    S_hat = net(F.reshape(-1, 6)).reshape(n, N).numpy()
                # 空间形态对比（时均，去均值后相关，避免量纲/偏置干扰）
                a = np.abs(S).mean(axis=0)
                b = np.abs(S_hat).mean(axis=0)
                r_pear = float(np.corrcoef(a, b)[0, 1])
                # 逐点 R²（把真值 S 作为回归目标）
                ss_res = float(((S_hat - S) ** 2).sum())
                ss_tot = float(((S - S.mean()) ** 2).sum())
                r2 = 1.0 - ss_res / max(ss_tot, 1e-30)
                nrmse = float(np.sqrt(((S_hat - S) ** 2).mean()) / (S.std() + 1e-30))
                log()
                log(f'[学习源项 vs 真值] 模型: {args.ckpt}')
                log(f'  逐点 R² = {r2:.4f}   nRMSE = {nrmse:.4f}')
                log(f'  空间形态 Pearson( |S|真 , |S|学 ) = {r_pear:.4f}')
                S_pred_node = b

    # ---------------- 3. 画图 ----------------
    x = pos_np[:, 0].copy()
    if not args.no_flip:
        x = -x                                    # 项目约定：默认水平镜像显示
    tri, med = masked_triangulation(x, pos_np[:, 1], factor=3.0)
    log()
    log(f'[绘图] 三角剖分中位边长 {med:.3f} m，已剔除跨洞大三角形；'
        f'水平镜像={"否" if args.no_flip else "是"}')

    ncol = 3 if S_pred_node is not None else 1
    fig, axes = plt.subplots(1, ncol, figsize=(6.4 * ncol, 4.6))
    axes = np.atleast_1d(axes)

    # |S| 真值
    t1 = axes[0].tricontourf(tri, s_amp, levels=40, cmap='inferno')
    fig.colorbar(t1, ax=axes[0], pad=0.01).set_label('|S| (W/m)')
    axes[0].set_title('真值源项幅值 |S|  (时均)')
    axes[0].set_xlabel('x — 窑轴方向 (m)')
    axes[0].set_ylabel('z — 截面坐标 (m)')
    axes[0].set_aspect('equal', adjustable='box')

    if S_pred_node is not None:
        t2 = axes[1].tricontourf(tri, S_pred_node, levels=40, cmap='inferno',
                                 vmin=float(s_amp.min()), vmax=float(s_amp.max()))
        fig.colorbar(t2, ax=axes[1], pad=0.01).set_label('|S_θ| (W/m)')
        axes[1].set_title('学习源项 |S_θ|  (时均)')
        axes[1].set_xlabel('x — 窑轴方向 (m)')
        axes[1].set_aspect('equal', adjustable='box')

        ax3 = axes[2]
        ax3.scatter(S.reshape(-1), S_hat.reshape(-1), s=1, alpha=0.15, edgecolors='none')
        lim = [float(min(S.min(), S_hat.min())), float(max(S.max(), S_hat.max()))]
        ax3.plot(lim, lim, 'r--', linewidth=1, label='y = x')
        ax3.set_xlabel('真值 S (W/m)')
        ax3.set_ylabel('学习 S_θ (W/m)')
        ax3.set_title(f'逐点对比  R²={r2:.3f}')
        ax3.legend(loc='upper left', fontsize=9)
        ax3.grid(alpha=0.3)

    fig.suptitle('回转窑 plane-zx 截面：能量方程缺失源项的反演与学习', fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    log(f'\n图已保存: {args.out}')

    os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
    with open(args.report, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'报告已保存: {args.report}')


if __name__ == '__main__':
    main()
