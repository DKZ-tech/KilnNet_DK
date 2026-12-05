#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
test_source_term.py —— 可学习源项模块的自检测试
==============================================================
运行: python test_source_term.py
覆盖: 源项目标可恢复性（小网络能否学会 R_true 空间分布）/ 模块接口 /
      梯度流 / 统计量预估（合成 H5 + 真实数据）/ EMA 快照恢复
"""

import os
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.physics import lsq_gradient
from utils.conservation import integral_energy
from utils.source_term import (SourceNet, SourceTerm, precompute_source_stats,
                               robust_scale)

RESULTS = []


def check(name, ok, detail=''):
    RESULTS.append((name, ok))
    print(f"{'✅' if ok else '❌'} {name}" + (f'  ({detail})' if detail else ''))


def make_mesh(n=300, seed=0):
    """Delaunay 随机三角网格（双向边）。"""
    from scipy.spatial import Delaunay
    rng = np.random.RandomState(seed)
    pos = torch.tensor(rng.rand(n, 2) * 2.0, dtype=torch.float32)
    tri = Delaunay(pos.numpy())
    edges = set()
    for t in tri.simplices:
        for a, b in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]:
            edges.add((min(a, b), max(a, b)))
    ei = torch.tensor(list(edges), dtype=torch.long).t()
    ei = torch.cat([ei, ei.flip(0)], dim=1)
    return pos, ei


class G:
    """最小 graph mock（与 conservation 测试同款）。"""
    pass


def main():
    torch.manual_seed(0)
    pos, ei = make_mesh()
    N = pos.shape[0]
    cache = {}

    # ---------- 测试1: 源项目标可恢复性（核心：S 有监督信号且网络学得会）----------
    # 任意真值场 → R_true = integral_energy(...) 就是"缺失源项"，检验小网络拟合能力
    rng = np.random.RandomState(1)
    v_true = torch.tensor(rng.rand(N, 2) * 2 - 1, dtype=torch.float32) * 5.0
    T_true = torch.tensor(800 + 400 * rng.rand(N), dtype=torch.float32).reshape(-1, 1)
    T_prev = T_true - torch.tensor(5.0 * rng.randn(N, 1), dtype=torch.float32)
    dTdt = (T_true - T_prev) / 0.2
    gT = lsq_gradient(T_true, ei, pos, cache=cache)[:, :, 0]
    R_true = integral_energy(v_true, T_true, dTdt, gT, ei, pos, cache=cache)

    node_type = torch.zeros(N)
    feat = torch.cat([pos, T_true, v_true, node_type.reshape(-1, 1)], dim=1)

    net = SourceNet(hidden=64, depth=3)
    with torch.no_grad():
        net.in_mean.copy_(feat.mean(dim=0))
        net.in_std.copy_(feat.std(dim=0).clamp_min(1e-6))
        net.out_mean.fill_(float(R_true.mean()))
        net.out_std.fill_(float(R_true.std().clamp_min(1e-6)))

    opt = torch.optim.Adam(net.parameters(), lr=5e-3)
    target = R_true.detach()
    t0 = time.time()
    for _ in range(400):
        opt.zero_grad()
        loss = ((net(feat) - target) ** 2).mean()
        loss.backward()
        opt.step()
    rel = float(((net(feat) - target).norm() / target.norm().clamp_min(1e-9)))
    check('源项目标可恢复（400步相对误差<0.15）', rel < 0.15,
          f'rel={rel:.4f}, {time.time()-t0:.1f}s')

    # ---------- 测试2: 稳态均匀场 → 目标恒 0，输出有限 ----------
    # 注：能量通量 = ρ·cp·T×(质量通量)，量纲放大 ~3.85e5，故做无量纲化后再判 0
    v_u = torch.ones(N, 2) * 2.0
    T_u = torch.ones(N, 1) * 1000.0
    gT_u = lsq_gradient(T_u, ei, pos, cache=cache)[:, :, 0]
    R_u = integral_energy(v_u, T_u, torch.zeros(N, 1), gT_u, ei, pos, cache=cache)
    from utils.conservation import build_dual
    V = build_dual(pos, ei, cache=cache)['V'].squeeze(-1)
    R_nondim = R_u / (0.35 * 1100.0 * 1000.0 * V)     # 归一到连续性量纲
    check('稳态均匀场源项目标≈0（无量纲）', float(R_nondim.abs().max()) < 1e-4,
          f'max|R_nondim|={float(R_nondim.abs().max()):.2e}（float32 几何闭合精度）')

    # ---------- 测试3: SourceTerm 模块接口（监督 + 一致性 + 梯度流）----------
    g = G()
    g.pos, g.edge_index = pos, ei
    g.x = torch.cat([node_type.reshape(-1, 1), v_true, T_true,
                     torch.ones(N, 1), torch.zeros(N, 1)], dim=1)
    g.y = torch.cat([v_true, T_true], dim=1)   # 下一帧真值（此测试里同场）

    mask = torch.ones(N, dtype=torch.bool)
    src = SourceTerm(dt=0.2, w_sup=1.0, w_cons=1e-2, warmup_epochs=0)
    src.set_stats(feat.mean(dim=0).numpy(), feat.std(dim=0).numpy(),
                  float(R_true.mean()), float(R_true.std()))

    pred_change = torch.zeros(N, 3)   # 预测变化量=0 → 预测态=当前态=真值态
    pred_change.requires_grad_(True)
    total, raw, terms = src(pred_change, v_true, T_true, g, mask, epoch=10)
    check('模块接口: 输出有限标量 + raw 键齐全',
          total.dim() == 0 and torch.isfinite(total)
          and set(raw.keys()) == {'sup', 'cons'},
          f'total={float(total):.3e}, sup={raw["sup"]:.3e}, cons={raw["cons"]:.3e}')

    total.backward()
    check('梯度流: 预测态有梯度（一致性项回传主干）',
          pred_change.grad is not None and torch.isfinite(pred_change.grad).all()
          and float(pred_change.grad.abs().sum()) > 0,
          f'|grad|={float(pred_change.grad.norm()):.3e}')
    gsup = sum(float(p.grad.abs().sum()) for p in src.net.parameters()
               if p.grad is not None)
    check('梯度流: 源项网络参数有梯度', gsup > 0, f'|Σgrad|={gsup:.3e}')

    # ---------- 测试4: EMA 归一化 + 快照恢复 ----------
    e1 = src.ema_state()
    snap = src.snapshot_ema()
    # 再跑一次验证集风格的 forward，EMA 会更新
    with torch.no_grad():
        src(pred_change.detach() * 0 + torch.randn(N, 3) * 0.1,
            v_true, T_true, g, mask, epoch=10)
    src.restore_ema(snap)
    e2 = src.ema_state()
    check('EMA 快照/恢复一致',
          all(abs(e1[k] - e2[k]) < 1e-9 for k in e1 if e1[k] is not None))

    # ---------- 测试5b: 零膨胀目标的稳健尺度估计（重点回归测试）----------
    # 51.7% 残差精确为 0 时，median → 0，旧实现 δ 退化到 1e-8（梯度失真）
    r_zero = torch.cat([torch.zeros(600), torch.randn(400) * 5000.0])
    s_zero = robust_scale(r_zero)
    check('零膨胀目标稳健尺度不退化（>1 且量级合理）', s_zero > 1.0,
          f'σ_est={s_zero:.3e}（median=0 → 需回退到 75% 分位）')
    s_norm = robust_scale(torch.randn(5000))
    check('非退化目标稳健尺度≈1（正态一致）', 0.8 < s_norm < 1.3,
          f'σ_est={s_norm:.3f}')
    # Huber δ 用 huber_k 缩放
    st_z = SourceTerm(dt=0.2, w_sup=1.0, huber_k=3.0, warmup_epochs=0)
    st_z._reduce('sup', r_zero)
    check('Huber δ = k×σ（不再被 clamp 到 1e-8）',
          st_z._delta_cache['sup'] > 3.0,
          f'δ={st_z._delta_cache["sup"]:.3e}')

    # ---------- 测试5c: 源项网络预训练（秒级学到静态空间场）----------
    n_pre, N_pre = 8, pos.shape[0]
    F_pre = torch.stack([feat] * n_pre)              # (n,N,6) 复用同一帧特征
    Y_pre = torch.stack([R_true] * n_pre)            # (n,N)  固定目标
    src_pre = SourceTerm(dt=0.2, w_sup=1.0, warmup_epochs=0)
    src_pre.pretrain(F_pre.numpy(), Y_pre.numpy(),
                     steps=300, lr=5e-3, batch_frames=2, verbose=False)
    with torch.no_grad():
        p = src_pre.net(F_pre.reshape(-1, 6))
        y = Y_pre.reshape(-1)
        r2 = 1.0 - float(((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    check('预训练 300 步 R²(in-sample) > 0.9', r2 > 0.9, f'R²={r2:.4f}')

    # ---------- 测试5: warmup 行为 ----------
    src_w = SourceTerm(dt=0.2, w_sup=1.0, warmup_epochs=5)
    t_in = src_w(pred_change.detach(), v_true, T_true, g, mask, epoch=2)[0]
    check('warmup 期内源项权重为 0', float(t_in) == 0.0)
    t_out = src_w(pred_change.detach(), v_true, T_true, g, mask, epoch=15)[0]
    check('warmup 后源项正常输出', torch.isfinite(t_out) and float(t_out) != 0.0)

    # ---------- 测试6: precompute_source_stats（合成 H5）----------
    with tempfile.TemporaryDirectory() as tmp:
        try:
            import h5py
            from scipy.spatial import Delaunay
            rng2 = np.random.RandomState(2)
            pos_np = rng2.rand(200, 2).astype(np.float32) * 2.0
            tri = Delaunay(pos_np)
            edges = set()
            for t in tri.simplices:
                for a, b in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]:
                    edges.add((min(a, b), max(a, b)))
            ei_np = np.array(sorted(edges), dtype=np.int64)
            ei_np = np.concatenate([ei_np, ei_np[:, ::-1]], axis=0).T
            F, Nn = 6, pos_np.shape[0]
            h5p = os.path.join(tmp, 'train.h5')
            with h5py.File(h5p, 'w') as f:
                f.create_dataset('pos', data=pos_np)
                f.create_dataset('node_type', data=np.zeros(Nn, dtype=np.float32))
                f.create_dataset('edge_index', data=ei_np)
                f.create_dataset('velocity',
                                 data=(rng2.rand(F, Nn, 2).astype(np.float32) - 0.5) * 4)
                f.create_dataset('pressure', data=rng2.rand(F, Nn).astype(np.float32))
                f.create_dataset('temperature',
                                 data=(900 + rng2.rand(F, Nn) * 400).astype(np.float32))
            st = precompute_source_stats(tmp, split='train', max_frames=4)
            ok6 = (st['S'].shape == (4, Nn) and np.isfinite(st['S']).all()
                   and st['out_std'] > 0 and st['in_mean'].shape == (6,))
            check('precompute_source_stats（合成 H5）', ok6,
                  f"S{st['S'].shape}, out_mean={st['out_mean']:.2e}")
        except ImportError:
            print('⚠ 跳过合成 H5 测试（缺 h5py/scipy）')

    # ---------- 测试7: 真实窑数据上的源项目标统计 ----------
    h5path = 'data/datapkls_120/train.h5'
    if os.path.isfile(h5path):
        n_fr = 40
        t0 = time.time()
        st = precompute_source_stats('data/datapkls_120', split='train',
                                     max_frames=n_fr)
        S = st['S']                                  # (n_fr,N)，对应帧 1..n_fr
        check('真实数据: 源项目标有结构且统计有限',
              np.isfinite(S).all() and st['out_std'] > 0,
              f'out_mean={st["out_mean"]:.3e}, out_std={st["out_std"]:.3e}, '
              f'{time.time()-t0:.1f}s')
        # 高源项**幅值**区温度应更高（对应燃烧器火焰带，论文素材）
        # 注：必须用 |S| 而非带符号 S —— S 有正负（放热/吸热），带符号平均会互相抵消
        import h5py
        with h5py.File(h5path, 'r') as f:
            T_all = f['temperature'][1:n_fr + 1]      # 与 S 帧对齐
            pos_r = f['pos'][:]
            nt_r = f['node_type'][:]
        s_amp = np.abs(S).mean(axis=0)                # (N,) 时均源项幅值
        T_mean = T_all.mean(axis=0)
        hi = s_amp >= np.percentile(s_amp, 90)
        lo = s_amp <= np.percentile(s_amp, 10)
        t_hi, t_lo = float(T_mean[hi].mean()), float(T_mean[lo].mean())
        check('真实数据: 高源项幅值区温度更高（火焰带对应）', t_hi > t_lo + 20.0,
              f'T(|S|高)={t_hi:.0f}K vs T(|S|低)={t_lo:.0f}K, '
              f'质心 x={pos_r[hi,0].mean():.2f} z={pos_r[hi,1].mean():.2f}')
    else:
        print('⚠ 跳过真实数据测试（未找到 data/datapkls_120/train.h5）')

    # ---------- 汇总 ----------
    n_ok = sum(1 for _, ok in RESULTS if ok)
    print(f'\n===== {n_ok}/{len(RESULTS)} 项通过 =====')
    sys.exit(0 if n_ok == len(RESULTS) else 1)


if __name__ == '__main__':
    main()
