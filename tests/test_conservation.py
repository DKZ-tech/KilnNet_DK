#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
test_conservation.py —— 守恒形式（控制体积分）约束的自检测试
==============================================================
运行: python test_conservation.py
覆盖: 对偶几何构造正确性 / Green-Gauss 精确性 / 可微性 / 真实网格 / 训练模块接口
"""

import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.physics import lsq_gradient
from utils.conservation import (build_dual, integral_continuity, integral_energy,
                                ConservationResidual)

RESULTS = []


def check(name, ok, detail=''):
    RESULTS.append((name, ok))
    print(f"{'✅' if ok else '❌'} {name}" + (f'  ({detail})' if detail else ''))


def make_mesh(n=500, seed=0):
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


def main():
    torch.manual_seed(0)
    pos, ei = make_mesh()
    N = pos.shape[0]
    cache = {}

    # ---------- 测试1: 均匀场 → 残差精确为 0（闭合对偶单元）----------
    v = torch.ones(N, 2) * 3.0
    r = integral_continuity(v, ei, pos, cache=cache)
    check('均匀场净外流=0（对偶单元闭合）', float(r.abs().max()) < 1e-5,
          f'max|r|={float(r.abs().max()):.2e}')

    # ---------- 测试2: 线性膨胀场 v=(x,y)，div=2 → r_i = 2·V_i ----------
    r = integral_continuity(pos.clone(), ei, pos, cache=cache)
    dual = build_dual(pos, ei, cache=cache)
    ratio = r / dual['V'].squeeze(-1)
    check('线性场 Green-Gauss 精确（r/V=2±0.05）',
          abs(float(ratio.mean()) - 2.0) < 0.05 and float(ratio.std()) < 0.05,
          f'mean={float(ratio.mean()):.4f}, std={float(ratio.std()):.4f}')

    # ---------- 测试3: 线性温度场扩散通量平衡 ----------
    # 稳态、无对流、T=x+y → ∇T=(1,1)，拉普拉斯=0 → 净热外流应为 0
    T = (pos[:, 0] + pos[:, 1]).unsqueeze(-1)
    v0 = torch.zeros(N, 2)
    gT = lsq_gradient(T, ei, pos, cache=cache)[:, :, 0]
    r = integral_energy(v0, T, torch.zeros(N, 1), gT, ei, pos, cache=cache)
    check('稳态线性温度场净热外流=0', float(r.abs().max()) < 1e-3,
          f'max|r|={float(r.abs().max()):.2e}')

    # ---------- 测试4: 可微性 ----------
    v = torch.rand(N, 2, requires_grad=True)
    T = torch.rand(N, 1, requires_grad=True)
    gT = lsq_gradient(T, ei, pos, cache=cache)[:, :, 0]
    r = integral_energy(v, T, torch.ones(N, 1), gT, ei, pos, cache=cache)
    r.sum().backward()
    check('可微性（v/T 梯度非 NaN 非零）',
          not torch.isnan(v.grad).any() and float(v.grad.abs().sum()) > 0
          and not torch.isnan(T.grad).any(),
          f'|v.grad|={float(v.grad.norm()):.3f}')

    # ---------- 测试5: ConservationResidual 模块接口 ----------
    class G:
        pass
    g = G()
    g.pos, g.edge_index = pos, ei
    mask = torch.ones(N, dtype=torch.bool)
    cons = ConservationResidual(dt=0.2, wc_int=1e-3, we_int=0.0,
                                warmup_epochs=2, robust='huber')
    pred = torch.zeros(N, 3)
    total, raw, terms = cons(pred, v.detach(), T.detach(), g, mask, epoch=0)
    check('模块接口: warmup 期内权重为 0', float(total) == 0.0,
          f'total={float(total):.2e}')
    total, raw, terms = cons(pred, v.detach(), T.detach(), g, mask, epoch=10)
    check('模块接口: warmup 后正常输出', total.dim() == 0 and torch.isfinite(total),
          f'total={float(total):.3e}')
    check('模块接口: EMA 快照/恢复',
          cons.ema_state()['cint'] is not None
          and cons.snapshot_ema()['cint'] is not None)

    # ---------- 测试6: 真实窑网格 ----------
    h5path = 'data/datapkls/train.h5'
    if os.path.isfile(h5path):
        import h5py
        with h5py.File(h5path, 'r') as f:
            pos_r = torch.tensor(f['pos'][:], dtype=torch.float32)
            ei_r = torch.tensor(f['edge_index'][:], dtype=torch.long)
        t0 = time.time()
        cache_r = {}
        d = build_dual(pos_r, ei_r, cache=cache_r)
        dt_build = time.time() - t0
        v = torch.ones(pos_r.shape[0], 2) * 3.0
        r = integral_continuity(v, ei_r, pos_r, cache=cache_r)
        check('真实窑网格: 构建快 + 均匀场为 0',
              dt_build < 10.0 and float(r.abs().max()) < 1e-5,
              f'{int(d["s_med"].shape[0])}段, 构建{dt_build:.2f}s, '
              f'max|r|={float(r.abs().max()):.2e}')
    else:
        print('⚠ 跳过真实网格测试（未找到 data/datapkls/train.h5）')

    # ---------- 汇总 ----------
    n_ok = sum(1 for _, ok in RESULTS if ok)
    print(f'\n===== {n_ok}/{len(RESULTS)} 项通过 =====')
    sys.exit(0 if n_ok == len(RESULTS) else 1)


if __name__ == '__main__':
    main()
