#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
probe_source_learnability.py —— 源项可学性探针（论文 Table 素材）
================================================================================
回答一个问题：**数据反演出的源项 S，有多大比例是"状态特征的函数"？**

这决定了"可学习源项"这一创新点的天花板，也是论文里必须给出的诚实边界：
   · 若 R² 高 → 源项确实可由 (x,z,T,v) 决定，网络能学到，可迁移到新工况
   · 若 R² 低 → 残差主要是不可由瞬时状态解释的成分（时间离散误差、2D 截断、
     湍流脉动），则源项网络只能承载"光滑的场景先验"，不应指望它精确复现 S

方法：同一份源项目标（真值积分能量残差），用三种容量递增的模型在
      train split 上拟合、valid split 上评估 R²（逐点 pooled）：
        ① 常数基线（=train 均值）
        ② 线性模型（6 个原始特征）
        ③ 二次多项式（含 T²、T·v 等交叉项）
        ④ 训练好的源项 MLP（若提供 --ckpt）

用法
----
  python probe_source_learnability.py --dataset data/datapkls_120
  python probe_source_learnability.py --ckpt checkpoint/kiln_best.pth
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.source_term import SourceNet, precompute_source_stats


def build_features(pos, node_type, V, T):
    """[x, z, T, vx, vz, node_type] 展平成 (n*N, 6)，与 SourceNet 输入口径一致。"""
    n, N = V.shape[0], pos.shape[0]
    tile_pos = np.tile(pos, (n, 1))
    return np.concatenate([
        tile_pos,
        T.reshape(-1, 1),
        V.reshape(n * N, 2),
        np.tile(node_type.reshape(-1, 1), (n, 1)),
    ], axis=1)


def poly2(F):
    """二次特征扩展（12 项，含关键交叉项）。"""
    x, z, T, vx, vz, nt = [F[:, i] for i in range(6)]
    return np.stack([x, z, T, vx, vz, nt,
                     T * T, T * vx, T * vz, vx * vx, vz * vz, T * nt], axis=1)


def r2(y, p):
    return float(1.0 - ((y - p) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-30))


def main():
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default=os.path.join(PROJECT_ROOT, 'data', 'datapkls_120'))
    ap.add_argument('--train_frames', type=int, default=60)
    ap.add_argument('--valid_frames', type=int, default=20)
    ap.add_argument('--ckpt', default=None, help='含 source_net 的 checkpoint（可选）')
    ap.add_argument('--pretrain_steps', type=int, default=0,
                    help='>0 时先在 train 帧上预训练源项网络，再评估其 train/valid R²')
    ap.add_argument('--src_hidden', type=int, default=64)
    ap.add_argument('--src_depth', type=int, default=3)
    args = ap.parse_args()

    import h5py

    def load(split, n):
        st = precompute_source_stats(args.dataset, split=split, max_frames=n)
        with h5py.File(os.path.join(args.dataset, split + '.h5'), 'r') as f:
            pos = f['pos'][:]
            nt = f['node_type'][:]
            V = f['velocity'][1:n + 1]
            T = f['temperature'][1:n + 1]
        return st['S'], pos, nt, V, T

    S_tr, pos, nt, V_tr, T_tr = load('train', args.train_frames)
    S_va, _, _, V_va, T_va = load('valid', args.valid_frames)
    F_tr = build_features(pos, nt, V_tr, T_tr)
    F_va = build_features(pos, nt, V_va, T_va)
    y_tr, y_va = S_tr.reshape(-1), S_va.reshape(-1)

    print('=' * 70)
    print('源项可学性探针（目标 = 真值积分能量残差 S）')
    print('=' * 70)
    print(f'训练样本 {y_tr.size} 点 ({args.train_frames} 帧×{pos.shape[0]} 节点)    '
          f'验证样本 {y_va.size} 点')
    print(f'S 标准差: train={y_tr.std():.3e}  valid={y_va.std():.3e} W/m')
    print(f'基础噪声下界: 令 S≡0（不预测任何源项）时 valid R² = {r2(y_va, np.zeros_like(y_va)):.4f}')
    print()
    print(f'{"模型":<28}{"train R²":>12}{"valid R²":>12}')

    rows = [('① 常数基线（train 均值）',
             np.full_like(y_va, y_tr.mean()), np.full_like(y_tr, y_tr.mean()))]

    A = np.hstack([F_tr, np.ones((len(F_tr), 1))])
    c, *_ = np.linalg.lstsq(A, y_tr, rcond=None)
    rows.append(('② 线性（6 原始特征）',
                 np.hstack([F_va, np.ones((len(F_va), 1))]) @ c,
                 np.hstack([F_tr, np.ones((len(F_tr), 1))]) @ c))

    Ap, Av = poly2(F_tr), poly2(F_va)
    cp, *_ = np.linalg.lstsq(Ap, y_tr, rcond=None)
    rows.append(('③ 二次多项式（12 特征）', Av @ cp, Ap @ cp))

    if args.ckpt and os.path.isfile(args.ckpt):
        ck = torch.load(args.ckpt, map_location='cpu')
        if 'source_net' in ck:
            net = SourceNet(hidden=args.src_hidden, depth=args.src_depth)
            net.load_state_dict(ck['source_net'])
            net.eval()
            with torch.no_grad():
                p_va = net(torch.tensor(F_va, dtype=torch.float32)).numpy()
                p_tr = net(torch.tensor(F_tr, dtype=torch.float32)).numpy()
            rows.append((f'④ 源项 MLP（{os.path.basename(args.ckpt)}）', p_va, p_tr))
        else:
            print('⚠ checkpoint 中无 source_net（该次训练未启用 --source_term）')

    if args.pretrain_steps > 0:
        from utils.source_term import SourceTerm
        src_net = SourceTerm(w_sup=1.0, warmup_epochs=0,
                             hidden=args.src_hidden, depth=args.src_depth)
        if torch.cuda.is_available():
            src_net = src_net.to('cuda')
        st_tr = precompute_source_stats(args.dataset, split='train',
                                        max_frames=args.train_frames)
        src_net.set_stats(st_tr['in_mean'], st_tr['in_std'],
                          st_tr['out_mean'], st_tr['out_std'])
        src_net.pretrain(st_tr['feat'], st_tr['S'], steps=args.pretrain_steps,
                         lr=5e-3, batch_frames=8, verbose=True,
                         log_every=max(1, args.pretrain_steps // 5))
        with torch.no_grad():
            dev = next(src_net.parameters()).device
            p_tr = src_net.net(torch.tensor(F_tr, dtype=torch.float32,
                                            device=dev)).cpu().numpy()
            p_va = src_net.net(torch.tensor(F_va, dtype=torch.float32,
                                            device=dev)).cpu().numpy()
        rows.append((f'⑤ 预训练源项 MLP（{args.pretrain_steps} 步）', p_va, p_tr))

    for name, p_va, p_tr in rows:
        print(f'{name:<28}{r2(y_tr, p_tr):>12.4f}{r2(y_va, p_va):>12.4f}')

    print()
    print('解读：valid R² 是"源项可被状态特征解释的比例"上限估计。')
    print('      R²<0 表示不如直接输出 0；R² 接近常数基线说明主要是不可解释成分。')

    # ---------------- 源项方差分解（可学性根因分析）----------------
    print()
    print('=' * 70)
    print('源项方差分解：空间结构（可学） vs 时间脉动（不可学）')
    print('=' * 70)
    qs = [1, 5, 25, 50, 75, 95, 99, 99.9]
    pct = np.percentile(S_va, qs)
    print('valid 帧 S 分位 (W/m):')
    print('  ' + '  '.join(f'{q}%={v:.3e}' for q, v in zip(qs, pct)))
    print(f'  均值={S_va.mean():.3e}  标准差={S_va.std():.3e}  '
          f'→ 呈重尾分布（极值主导方差）')

    # 逐节点时间均值场（"气候态"）+ 时间脉动
    S_bar = S_tr.mean(axis=0)                       # (N,) 由 train 得到的逐节点时均
    spatial_var = float(np.var(S_bar))
    temp_var = float(np.mean(np.var(S_va, axis=0)))  # 节点内时间方差
    total_var = spatial_var + temp_var
    print()
    print(f'  逐节点时均场的空间方差      = {spatial_var:.3e}  ({100*spatial_var/total_var:.1f}%)')
    print(f'  节点内时间脉动方差（均值）  = {temp_var:.3e}  ({100*temp_var/total_var:.1f}%)')

    # 可学性上限①：只预测"逐节点气候态"（坐标查找表，不看 T/v）
    p_clim = np.tile(S_bar, (S_va.shape[0], 1))
    print(f'  → 气候态 R²（valid）= {r2(y_va, p_clim.reshape(-1)):.4f}   '
          f'（这是"只靠空间位置"的可学性上限）')

    # 可学性上限②：气候态 + 去掉噪声性最强的坏点后
    amp_node = np.abs(S_tr).mean(axis=0)
    keep = amp_node <= np.percentile(amp_node, 95)   # 去掉幅值前 5% 的坏点
    mask_va = np.tile(keep, (S_va.shape[0], 1)).reshape(-1)
    print(f'  → 气候态 R²（剔除 |S| 前 5% 坏点后）= '
          f'{r2(y_va[mask_va], p_clim.reshape(-1)[mask_va]):.4f}')
    print(f'    （坏点数 {int((~keep).sum())}/{keep.size}，'
          f'其 |S| 均值 {amp_node[~keep].mean():.3e} vs 其余 {amp_node[keep].mean():.3e}）')

    bad = amp_node >= np.percentile(amp_node, 95)
    print(f'    坏点质心 x={pos[bad,0].mean():.2f} z={pos[bad,1].mean():.2f} '
          f'（对比全局 x={pos[:,0].mean():.2f} z={pos[:,1].mean():.2f}）')
    print()
    print('结论口径：')
    print('  · 若时间脉动占比高 → S 的帧间波动不可由瞬时状态预测，')
    print('    源项网络只能承载"时均空间先验"（气候态），不能用它逐帧精确复现 S')
    print('  · 论文中应报告气候态 R² 作为源项创新的可学性上限，而非期待逐点高 R²')


if __name__ == '__main__':
    main()
