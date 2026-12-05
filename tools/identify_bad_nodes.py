#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
identify_bad_nodes.py —— 用真值场识别"坏点"（数据自身无法满足方程的节点）
==========================================================================
定义（见 docs/坏点主导验证实验设计.md §1）：
  坏点 = CFD 真值场自身"无法满足方程"的节点。**必须用真值场定义**，
  用模型预测残差定义会构成循环论证。

做法：
  1. 取 train.h5 真值场，用**真值下一帧**代入动量方程，算逐节点残差
     r_i = |acc + (v·∇)v + ∇p/ρ − ν∇²v|（与 utils/physics.py 口径一致）
  2. 对 20 帧（全序列均匀抽样）取时间平均
  3. 只统计内部节点（node_type == 0 且度数 ≥ 3）
  4. 按残差降序取 top 1 / 2 / 5 / 10 % 作为坏点 mask

输出：
  result/bad_nodes/bad_nodes.npz
    resid      (N,)      时间平均后的逐节点动量残差（非内部节点为 nan）
    mask_inner (N,) bool 内部节点
    top1/top2/top5/top10 (N,) bool   坏点掩码（均为内部节点的子集）
    coord      (N,2)     节点坐标（供绘图）

运行：
    python tools/identify_bad_nodes.py
    python tools/identify_bad_nodes.py --frames 30 --data data/datapkls/train.h5
"""
import argparse
import os
import sys

import h5py
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.physics import lsq_gradient, lsq_laplacian, node_degree  # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join(
        PROJECT_ROOT, 'data', 'datapkls', 'train.h5'))
    ap.add_argument('--frames', type=int, default=20,
                    help='均匀抽样多少帧对做时间平均')
    ap.add_argument('--dt', type=float, default=0.2)
    ap.add_argument('--rho', type=float, default=0.35)
    ap.add_argument('--nu', type=float, default=1.5e-4)
    ap.add_argument('--min_degree', type=int, default=3)
    ap.add_argument('--out', default=os.path.join(
        PROJECT_ROOT, 'result', 'bad_nodes', 'bad_nodes.npz'))
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    with h5py.File(args.data, 'r') as f:
        pos = torch.tensor(f['pos'][:], dtype=torch.float32, device=device)
        ei = torch.tensor(f['edge_index'][:], dtype=torch.long, device=device)
        nt = torch.tensor(f['node_type'][:], dtype=torch.long, device=device)
        vel = torch.tensor(f['velocity'][:], dtype=torch.float32, device=device)
        pre = torch.tensor(f['pressure'][:], dtype=torch.float32, device=device)

    N, T = pos.shape[0], vel.shape[0]
    deg = node_degree(ei, N)
    mask_inner = (nt == 0) & (deg >= args.min_degree)
    print(f'节点 {N}，内部节点（node_type=0 且度≥{args.min_degree}）'
          f'{int(mask_inner.sum())} 个')

    idxs = np.linspace(0, T - 2, min(args.frames, T - 1)).astype(int)
    print(f'统计 {len(idxs)} 帧对（全序列均匀抽样）')

    cache = {}
    acc_res = torch.zeros(N, device=device)

    for k, t in enumerate(idxs):
        v_cur, v_next = vel[t], vel[t + 1]
        p_cur = pre[t].unsqueeze(-1)

        gv = lsq_gradient(v_next, ei, pos, cache=cache)          # (N,2,2)
        adv = (v_next.unsqueeze(-1) * gv).sum(dim=-2)             # (N,2)
        gp = lsq_gradient(p_cur, ei, pos, cache=cache)[:, :, 0]   # (N,2)
        lap_v = lsq_laplacian(v_next, ei, pos, cache=cache)       # (N,2)
        acc = (v_next - v_cur) / args.dt                          # (N,2)

        rvec = acc + adv + gp / args.rho - args.nu * lap_v
        # 平方和口径（与论文 98.4% 的统计口径一致），再开方得到幅值
        acc_res += (rvec ** 2).sum(dim=-1)

        if (k + 1) % 5 == 0:
            print(f'  {k + 1}/{len(idxs)} 帧')

    resid = (acc_res / len(idxs)).sqrt()

    # ---- 构造坏点 mask ----
    inner_idx = torch.nonzero(mask_inner, as_tuple=False).squeeze(-1)
    r_inner = resid[inner_idx]
    order = torch.argsort(r_inner, descending=True)

    out = {
        'resid': np.full(N, np.nan, dtype=np.float32),
        'mask_inner': mask_inner.detach().cpu().numpy(),
        'coord': pos.detach().cpu().numpy(),
    }
    out['resid'][mask_inner.detach().cpu().numpy()] = \
        r_inner.detach().cpu().numpy()

    for pct in (1, 2, 5, 10):
        k = max(1, int(round(0.01 * pct * inner_idx.numel())))
        m = torch.zeros(N, dtype=torch.bool, device=device)
        m[inner_idx[order[:k]]] = True
        out[f'top{pct}'] = m.detach().cpu().numpy()
        thr = float(r_inner[order[k - 1]])
        print(f'  top {pct:2d}% → {k:4d} 个节点，残差阈值 {thr:.3e}')

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **out)
    print(f'已写入 {args.out}')

    # 坏点位置概览（便于确认是否落在喷口/燃烧器）
    pos_np = pos.detach().cpu().numpy()
    for pct in (1, 5):
        m = out[f'top{pct}']
        print(f'  top{pct}% 坏点坐标范围: x∈[{pos_np[m,0].min():.2f}, '
              f'{pos_np[m,0].max():.2f}]  z∈[{pos_np[m,1].min():.2f}, '
              f'{pos_np[m,1].max():.2f}]')


if __name__ == '__main__':
    main()
