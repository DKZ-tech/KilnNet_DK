# -*- coding: utf-8 -*-
"""
diagnose_physics.py —— 物理残差诊断（判断软物理约束的可行边界）
=================================================================
核心问题：物理残差降到多少才算"到位"？

残差不可能降到 0，因为存在三类**与模型无关**的固有偏差：
  1. 时间离散：CFD 数据每 0.2s 一帧，用差分近似 ∂v/∂t 有截断误差
  2. 空间降维：只用 plane-zx 二维截面，忽略了 y 方向的三维效应
  3. 物理模型简化：能量方程未含燃烧放热源项

所以必须测出「完美预测」（直接用 CFD 真值下一帧）的残差——这是
**理论下界**。模型残差与下界的差距，才是软物理约束真正能改善的空间。

本脚本输出：
  ① 完美预测的残差（理论下界）
  ② 各物理项的量级分解（揭示残差被哪一项主导）
  ③ 残差的节点分布（是否集中在少数区域，如燃烧区/边界层）

用法：
    python diagnose_physics.py --data data/datapkls/train.h5
    python diagnose_physics.py --data data/datapkls/train.h5 --frames 30
"""

import argparse
import os
import sys

import h5py
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.physics import lsq_gradient, lsq_laplacian, node_degree  # noqa: E402


def huber_reduce(r, k=3.0):
    """Huber 归约：小残差平方、大残差转线性，抑制数值坏点主导。"""
    med = r.detach().abs().median()
    delta = (med * 1.4826).clamp_min(1e-8)
    a = r.abs()
    return torch.where(a <= delta, r ** 2, 2 * delta * a - delta ** 2).mean()


def trimmed_reduce(r, ratio=0.05):
    """截断归约：丢弃残差最大的 ratio 比例节点后取 MSE。"""
    flat = r.reshape(-1)
    kk = int(flat.numel() * ratio)
    if kk <= 0 or kk >= flat.numel():
        return (r ** 2).mean()
    thresh = torch.topk(flat.detach().abs(), kk, largest=True).values.min()
    keep = flat.detach().abs() < thresh
    return (flat[keep] ** 2).mean() if keep.any() else (r ** 2).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/datapkls/train.h5')
    ap.add_argument('--frames', type=int, default=20, help='抽多少帧做统计（均匀抽样）')
    ap.add_argument('--dt', type=float, default=0.2)
    ap.add_argument('--rho', type=float, default=0.35)
    ap.add_argument('--nu', type=float, default=1.5e-4)
    ap.add_argument('--alpha', type=float, default=1.4e-4)
    ap.add_argument('--min_degree', type=int, default=3)
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('=' * 78)
    print('物理残差诊断 —— 判断软物理约束的可行边界')
    print('=' * 78)

    with h5py.File(args.data, 'r') as f:
        pos = torch.tensor(f['pos'][:], dtype=torch.float32, device=device)
        ei = torch.tensor(f['edge_index'][:], dtype=torch.long, device=device)
        nt = torch.tensor(f['node_type'][:], dtype=torch.long, device=device)
        vel = torch.tensor(f['velocity'][:], dtype=torch.float32, device=device)
        pre = torch.tensor(f['pressure'][:], dtype=torch.float32, device=device)
        tem = torch.tensor(f['temperature'][:], dtype=torch.float32, device=device)

    T_all = vel.shape[0]
    N = pos.shape[0]
    deg = node_degree(ei, N)
    mask = (deg >= args.min_degree) & (nt == 0)
    print(f'数据: {args.data}  共 {T_all} 帧, {N} 节点')
    print(f'参与残差统计的内部节点: {int(mask.sum())} 个（度数>={args.min_degree} 且非边界）')
    print(f'物理参数: dt={args.dt}s ρ={args.rho} nu={args.nu} alpha={args.alpha}\n')

    cache = {}
    idxs = np.linspace(0, T_all - 2, min(args.frames, T_all - 1)).astype(int)

    # 累加各项统计
    print('【① 完美预测（CFD真值下一帧）的残差 = 理论下界】')
    print('-' * 78)
    print(f'{"帧":>6} | {"R_cont":>11} | {"R_mom":>11} | {"R_energy":>11} | '
          f'{"|∂v/∂t|":>9} {"|(v·∇)v|":>10} {"|∇p/ρ|":>9} {"|ν∇²v|":>9}')
    print('-' * 78)

    cont_list, mom_list, ene_list = [], [], []
    acc_l, adv_l, pg_l, visc_l = [], [], [], []
    convT_l, diffT_l, dTdt_l = [], [], []
    mom_hub, mom_trim, ene_hub, ene_trim, cont_hub = [], [], [], [], []

    last_detail = None
    for k, t in enumerate(idxs):
        v_cur, v_next = vel[t], vel[t + 1]
        p_cur = pre[t].unsqueeze(-1)
        T_cur, T_next = tem[t].unsqueeze(-1), tem[t + 1].unsqueeze(-1)

        dv = v_next - v_cur
        dT = T_next - T_cur

        # ---- 动量各项 ----
        gv = lsq_gradient(v_next, ei, pos, cache=cache)              # (N,2,2)
        div_v = gv[:, 0, 0] + gv[:, 1, 1]
        adv = (v_next.unsqueeze(-1) * gv).sum(dim=-2)                # (N,2)
        gp = lsq_gradient(p_cur, ei, pos, cache=cache)[:, :, 0]      # (N,2)
        lap_v = lsq_laplacian(v_next, ei, pos, cache=cache)          # (N,2)
        acc = dv / args.dt

        r_cont = (div_v[mask] ** 2).mean()
        r_mom = ((acc + adv + gp / args.rho - args.nu * lap_v)[mask] ** 2).mean()

        # ---- 能量各项 ----
        gT = lsq_gradient(T_next, ei, pos, cache=cache)[:, :, 0]
        conv_T = (v_next * gT).sum(dim=-1)
        lap_T = lsq_laplacian(T_next, ei, pos, cache=cache)[:, 0]
        dTdt = dT[:, 0] / args.dt
        r_ene = ((dTdt + conv_T - args.alpha * lap_T)[mask] ** 2).mean()

        cont_list.append(float(r_cont))
        mom_list.append(float(r_mom))
        ene_list.append(float(r_ene))

        # 鲁棒归约对比（同一个残差向量，不同归约方式）
        rv_m = (acc + adv + gp / args.rho - args.nu * lap_v)[mask]
        rv_e = (dTdt + conv_T - args.alpha * lap_T)[mask]
        mom_hub.append(float(huber_reduce(rv_m)))
        mom_trim.append(float(trimmed_reduce(rv_m, 0.05)))
        ene_hub.append(float(huber_reduce(rv_e)))
        ene_trim.append(float(trimmed_reduce(rv_e, 0.05)))
        cont_hub.append(float(huber_reduce(div_v[mask])))

        a_ = acc[mask].abs().mean().item()
        b_ = adv[mask].abs().mean().item()
        c_ = (gp / args.rho)[mask].abs().mean().item()
        d_ = (args.nu * lap_v)[mask].abs().mean().item()
        acc_l.append(a_); adv_l.append(b_); pg_l.append(c_); visc_l.append(d_)

        dTdt_l.append(dTdt[mask].abs().mean().item())
        convT_l.append(conv_T[mask].abs().mean().item())
        diffT_l.append((args.alpha * lap_T)[mask].abs().mean().item())

        if k < 8:
            print(f'{t:>6} | {r_cont:11.4e} | {r_mom:11.4e} | {r_ene:11.4e} | '
                  f'{a_:9.3f} {b_:10.3f} {c_:9.3f} {d_:9.4f}')

        if k == 0:
            last_detail = dict(pos=pos, div_v=div_v, mask=mask,
                               r_mom_node=((acc + adv + gp / args.rho - args.nu * lap_v) ** 2).sum(-1),
                               r_ene_node=((dTdt + conv_T - args.alpha * lap_T) ** 2),
                               T_next=T_next)

    if len(idxs) > 8:
        print(f'   ...  (共统计 {len(idxs)} 帧，下表为全样本均值)')

    print('-' * 78)
    print(f'\n【② 完美预测残差均值】')
    print(f'  R_cont   = {np.mean(cont_list):.4e}')
    print(f'  R_mom    = {np.mean(mom_list):.4e}')
    print(f'  R_energy = {np.mean(ene_list):.4e}')
    print('\n【③ 各项量级分解】（mean |项|，单位见括号）')
    print('  动量方程各项 (m/s²):')
    print(f'    |∂v/∂t|      = {np.mean(acc_l):10.4f}   ← 时间项（模型预测目标）')
    print(f'    |(v·∇)v|     = {np.mean(adv_l):10.4f}   ← 对流项')
    print(f'    |∇p/ρ|       = {np.mean(pg_l):10.4f}   ← 压力梯度项')
    print(f'    |ν∇²v|       = {np.mean(visc_l):10.4f}   ← 黏性项')
    print('  能量方程各项 (K/s):')
    print(f'    |∂T/∂t|      = {np.mean(dTdt_l):10.4f}   ← 时间项')
    print(f'    |v·∇T|       = {np.mean(convT_l):10.4f}   ← 对流项')
    print(f'    |α∇²T|       = {np.mean(diffT_l):10.4f}   ← 扩散项')

    # ---- 鲁棒归约对比 ----
    print('\n【④ 鲁棒归约对比】（同一残差向量，不同归约方式）')
    print('  目的：判断残差是否被少数「数值坏点」主导。若 Huber/截断明显降低残差，')
    print('  说明标准 MSE 会让约束被坏点主导而失效。')
    print(f'  {"残差项":<13s} {"标准MSE":>12s} {"Huber(k=3)":>12s} '
          f'{"截断5%":>12s} {"Huber降幅":>9s}')
    for nm, mse_v, hub_v, trim_v in (
            ('R_cont', cont_list, cont_hub, None),
            ('R_mom', mom_list, mom_hub, mom_trim),
            ('R_energy', ene_list, ene_hub, ene_trim)):
        mse_m = float(np.mean(mse_v))
        hub_m = float(np.mean(hub_v))
        trim_s = f'{float(np.mean(trim_v)):12.4e}' if trim_v else '—'.rjust(12)
        drop = mse_m / hub_m if hub_m > 0 else float('inf')
        print(f'  {nm:<13s} {mse_m:12.4e} {hub_m:12.4e} {trim_s} {drop:8.1f}×')

    # ---- 残差的空间分布 ----
    print('\n【⑤ 残差的空间集中度】')
    for name, node_res in (('动量', last_detail['r_mom_node']),
                           ('能量', last_detail['r_ene_node'])):
        r = node_res[last_detail['mask']]
        r_sorted, _ = torch.sort(r, descending=True)
        top5 = r_sorted[:max(1, int(len(r_sorted) * 0.05))].sum() / r_sorted.sum()
        print(f'  {name}残差: 前 5% 节点贡献了 {float(top5) * 100:.1f}% 的总残差')

    # 残差最大节点落在几何什么位置（判断是否为尖角/网格畸变区）
    r_mom_node = last_detail['r_mom_node'].clone()
    r_mom_node[~last_detail['mask']] = 0.0
    order = torch.argsort(r_mom_node, descending=True)[:15]
    print('\n  动量残差最大的节点坐标 (x, z) 与残差:')
    for i in order[:8]:
        idx = int(i)
        print(f'    x={pos[idx, 0]:8.3f}  z={pos[idx, 1]:8.3f}   R={float(r_mom_node[idx]):.4e}')

    # 按 z 分层统计（判断是否集中在特定高度/区域）
    print('\n  残差沿 z 方向的分布（把截面按 z 分 5 段统计均值）:')
    z = pos[last_detail['mask'], 1]
    rm = r_mom_node[last_detail['mask']]
    re_ = last_detail['r_ene_node'][last_detail['mask']]
    edges = torch.linspace(z.min(), z.max(), 6)
    for k in range(5):
        sel = (z >= edges[k]) & (z < edges[k + 1]) if k < 4 else (z >= edges[k])
        if sel.sum() == 0:
            continue
        print(f'    z∈[{float(edges[k]):6.2f}, {float(edges[k + 1]):6.2f}]  '
              f'节点 {int(sel.sum()):4d}  R_mom均值={float(rm[sel].mean()):.3e}  '
              f'R_ene均值={float(re_[sel].mean()):.3e}')

    # 与温度/速度的相关性
    Tn = last_detail['T_next'][last_detail['mask'], 0]
    r_ene = last_detail['r_ene_node'][last_detail['mask']]
    corr = float(np.corrcoef(Tn.cpu().numpy(), r_ene.cpu().numpy())[0, 1])
    print(f'\n  能量残差与温度的相关系数: {corr:+.3f}'
          f'  （{"高温区残差更大，提示燃烧放热源项缺失" if corr > 0.2 else "无明显温度相关" if corr > -0.2 else "低温区残差更大"})')

    print('\n' + '=' * 78)
    print('结论解读：')
    print('  模型残差若能接近上述「完美预测残差」，说明已达数据固有偏差的下界，')
    print('  此时继续调大 λ 无用——必须改进物理模型本身（如补燃烧源项、修正离散格式）。')
    print('=' * 78)


if __name__ == '__main__':
    main()
