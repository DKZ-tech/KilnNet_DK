#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
validate_conservation.py —— 关键实验：逐点残差 vs 积分残差的「数据固有下界」对比
==================================================================================
实验逻辑：
    用 CFD 真值（完美预测）分别计算两类残差：
      · 逐点强形式  ：∇·v（LSQ 散度）、逐点能量方程残差
      · 积分守恒形式：控制体净质量外流、控制体净热外流+存储
    对比两者的：
      1. 均值/中位数  —— 数据固有下界谁更低（发现②）
      2. 前 5% 节点贡献占比 —— 坏点主导程度（发现①）
      3. 残差与局地速度梯度的相关 —— 空间结构

    若积分形式的真值残差显著更低、集中度显著更小，
    则证明「守恒形式 + 鲁棒归约」是比「逐点 + Huber」更根本的解法，
    这就是论文方法部分的核心论据（Table 1 素材）。

用法：
    python validate_conservation.py --data data/datapkls/train.h5 --frames 20
"""

import argparse
import os
import sys

import h5py
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.physics import lsq_gradient, lsq_laplacian, node_degree
from utils.conservation import integral_continuity, integral_energy

DT = 0.2
RHO = 0.35
NU = 1.5e-4
ALPHA = 1.4e-4
CP = 1100.0
K = ALPHA * RHO * CP


def top_frac_concentration(r, frac=0.05):
    """前 frac 比例节点（按 |残差| 降序）贡献的残差平方占比。"""
    r = np.abs(r)
    r2 = np.sort(r ** 2)[::-1]
    k = max(1, int(len(r2) * frac))
    return float(r2[:k].sum() / r2.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/datapkls/train.h5')
    ap.add_argument('--frames', type=int, default=20, help='统计的帧对数')
    ap.add_argument('--out', default=None, help='结果另存为 txt')
    args = ap.parse_args()

    print(f'数据: {args.data}   统计前 {args.frames} 个帧对')
    print(f'物理参数: dt={DT} ρ={RHO} ν={NU} α={ALPHA} cp={CP} k={K:.4f}')

    with h5py.File(args.data, 'r') as f:
        pos = torch.tensor(f['pos'][:], dtype=torch.float32)
        vel = torch.tensor(f['velocity'][:], dtype=torch.float32)
        tem = torch.tensor(f['temperature'][:], dtype=torch.float32)
        ei = torch.tensor(f['edge_index'][:], dtype=torch.long)
        nt = torch.tensor(f['node_type'][:], dtype=torch.long)

    N, F = pos.shape[0], ei.shape[1]
    mask = (nt == 0)  # 流体节点
    print(f'节点 {N}，边 {F}（双向），流体节点 {int(mask.sum())}')

    deg = node_degree(ei, N)
    mask = mask & (deg >= 2)

    # 几何缓存
    cache = {}

    # 累积容器：每帧的残差按节点拼接
    pw_cont, it_cont = [], []          # 连续性：逐点散度 / 积分净外流
    pw_ene, it_ene = [], []            # 能量：逐点方程 / 积分平衡
    pw_divmag = []                     # 局地速度梯度模（做相关用）

    n_pairs = min(args.frames, vel.shape[0] - 1)
    for t in range(n_pairs):
        v_cur, v_next = vel[t], vel[t + 1]
        T_cur = tem[t].unsqueeze(-1)          # (N,1)
        T_next = tem[t + 1].unsqueeze(-1)     # (N,1)
        dTdt = ((T_next - T_cur) / DT)

        # ---------- 逐点强形式 ----------
        gv = lsq_gradient(v_next, ei, pos, cache=cache)
        div_v = gv[:, 0, 0] + gv[:, 1, 1]
        pw_cont.append(div_v[mask].detach().numpy())

        gT = lsq_gradient(T_next, ei, pos, cache=cache)[:, :, 0]
        conv_T = (v_next * gT).sum(dim=-1)
        lap_T = lsq_laplacian(T_next, ei, pos, cache=cache)[:, 0]
        r_ene_pt = dTdt[:, 0] + conv_T - ALPHA * lap_T
        pw_ene.append(r_ene_pt[mask].detach().numpy())

        pw_divmag.append(gv.norm(dim=-1)[:, 0][mask].detach().numpy())

        # ---------- 积分守恒形式 ----------
        r_cint = integral_continuity(v_next, ei, pos, cache=cache)
        it_cont.append(r_cint[mask].detach().numpy())

        r_eint = integral_energy(v_next, T_next, dTdt, gT, ei, pos,
                                 rho=RHO, cp=CP, k=K, cache=cache)
        it_ene.append(r_eint[mask].detach().numpy())

    pw_cont = np.concatenate(pw_cont); it_cont = np.concatenate(it_cont)
    pw_ene = np.concatenate(pw_ene);   it_ene = np.concatenate(it_ene)
    pw_divmag = np.concatenate(pw_divmag)

    lines = []
    add = lines.append

    add('=' * 76)
    add('【实验】CFD 真值数据上的残差对比：逐点强形式 vs 积分守恒形式')
    add('=' * 76)

    def block(name, pw, it):
        add('')
        add(f'--- {name} ---')
        add(f'{"":18s}{"逐点(强形式)":>16s}{"积分(守恒形式)":>18s}{"改善倍数":>10s}')
        m_pw, m_it = np.abs(pw).mean(), np.abs(it).mean()
        add(f'{"|残差| 均值":18s}{m_pw:16.4e}{m_it:18.4e}{m_pw / max(m_it, 1e-12):10.1f}x')
        med_pw, med_it = np.median(np.abs(pw)), np.median(np.abs(it))
        add(f'{"|残差| 中位数":18s}{med_pw:16.4e}{med_it:18.4e}{med_pw / max(med_it, 1e-12):10.1f}x')
        c_pw = top_frac_concentration(pw)
        c_it = top_frac_concentration(it)
        add(f'{"前5%贡献占比":18s}{c_pw:15.1%}{c_it:17.1%}{"":10s}')

    block('质量守恒（连续性）', pw_cont, it_cont)
    block('能量守恒（W/m，单位厚度）', pw_ene, it_ene)

    add('')
    add('--- 说明 ---')
    add('· 逐点连续性量纲 m/s²，积分连续性量纲 m²/s；能量逐点 K/s，积分 W/m。')
    add('  两者绝对量纲不同，对比的是**各自相对自身的离散误差水平**：')
    add('  逐点残差反映「CFD 真值偏离微分方程的程度」（含降维/离散误差），')
    add('  积分残差反映「CFD 真值偏离其自身求解格式(FVM)守恒的程度」（应显著更小）。')
    add('· 积分残差若仍有残余，主要来自 3D 不闭合（y 向穿越通量）与燃烧源项——')
    add('  这正是后续「可学习源项补偿」要吸收的部分。')

    # 能量积分残差的空间结构：与温度的关系（高残差是否=燃烧区）
    add('')
    add('【积分能量残差的空间结构】')
    # 用最后一帧温度做代理
    T_last = tem[min(n_pairs, vel.shape[0] - 1) - 1][mask].numpy()
    r_last = it_ene[-len(T_last):]
    hi = r_last > np.quantile(np.abs(r_last), 0.95)
    add(f'  残差最大的 5% 节点平均温度: {T_last[hi].mean():.1f} K')
    add(f'  其余节点平均温度:           {T_last[~hi].mean():.1f} K')
    add('  （若高残差区显著更热 → 残差主要编码燃烧放热 → 支持可学习源项方案）')

    text = '\n'.join(lines)
    print(text)

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w', encoding='utf-8') as f:
            f.write(text + '\n')
        print(f'\n已保存: {args.out}')


if __name__ == '__main__':
    main()
