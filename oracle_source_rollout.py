#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
oracle_source_rollout.py —— 用**真值反解的源项**直接注入 rollout
==================================================================
动机
----
第 4.3 节第二次尝试训练了可学习源项 S_θ（A4/A5），结果未能改善外推。
但这留下一个未回答的问题：失败的原因是**源项学得不够准**，还是**源项这个
方向本身无效**？两者对后续工作的含义完全不同。

本脚本给出直接的判别实验：不使用任何学习出的源项，而是在 rollout 的
每一步直接注入由**真值场反解**的源项：

    R_true = ∫∇·(ρ cp T v) − ∇·(k∇T) + ρ cp V ∂T/∂t = S        （W/m）
    由此 ΔT_source = S·Δt / (ρ cp V)

因为 S 取自真值，这是任何学习型源项在信息上的上界（oracle）。若 oracle
注入都不能降低 rollout 误差，则可确证**源项缺失不是外推失效的主因**，
A4/A5 的负结果不应归因于源项网络学得不好。

三个对照条件（同一检查点、同一种子、同一随机性）
--------------------------------------------
  · base    : 原始 rollout（无注入）
  · oracle  : 每步注入真值源项 ΔT
  · flipped : 每步注入**反号**的真值源项 ΔT（对照，排除"任何扰动都能改善"
              这一平凡解释）

判据
----
  oracle 显著优于 base 且 flipped 不优 → 源项方向有效，A4/A5 失败源于
    学习精度不足，应改进 S_θ 的监督或容量
  oracle 与 base 无差别 → 源项缺失不是主因，第 4.3 节的归因成立
  flipped 也改善 → 说明注入动作本身起了正则作用，oracle 结果不可解释为
    物理方向有效，需另找解释

输出：result/oracle_source/{ARM}_s{SEED}.json

运行：python oracle_source_rollout.py --arm A0 --seed 42
"""
import argparse
import json
import os
import sys

import h5py
import numpy as np
import torch
import torch_geometric.transforms as T

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset.kiln import KilnRollout                       # noqa: E402
from model.simulator import Simulator                      # noqa: E402
from utils.conservation import build_dual, integral_energy  # noqa: E402
from utils.integrator import get_integrator                # noqa: E402
from utils.physics import lsq_gradient                     # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def truth_source(dataset_dir, split, dt, rho, cp, kcond):
    """对整条序列逐帧反解真值源项 S (T-1, N) 与控制体体积 V (N,)。

    口径与 utils/source_term.py 完全一致：源项定义在「下一帧」状态上。
    """
    with h5py.File(os.path.join(dataset_dir, split + '.h5'), 'r') as f:
        pos = torch.as_tensor(f['pos'][:], dtype=torch.float32)
        ei = torch.as_tensor(f['edge_index'][:], dtype=torch.long)
        vel = torch.as_tensor(f['velocity'][:], dtype=torch.float32)
        tem = torch.as_tensor(f['temperature'][:], dtype=torch.float32)

    dual = build_dual(pos, ei, cache={})
    V = dual['V'].squeeze(-1)                      # (N,)
    Tn = vel.shape[0]
    cache = {}
    out = []
    for i in range(Tn - 1):
        v = vel[i + 1]
        Tt = tem[i + 1].reshape(-1, 1)
        dTdt = ((tem[i + 1] - tem[i]) / dt).reshape(-1, 1)
        gT = lsq_gradient(Tt, ei, pos, cache=cache)[:, :, 0]
        S = integral_energy(v, Tt, dTdt, gT, ei, pos,
                            rho=rho, cp=cp, k=kcond, cache=cache)
        out.append(S)
    return torch.stack(out), V


@torch.no_grad()
def rollout(ckpt, dataset_dir, split, steps, device,
            S_truth=None, V=None, dt=0.2, rho=0.35, cp=1100.0,
            sign=0.0):
    """真实自回归 rollout；sign=0 不注入，+1 注入真值源项，-1 注入反号。

    返回逐步 RMSE_T 曲线。
    """
    simulator = Simulator(message_passing_num=15, node_input_size=12,
                          edge_input_size=3, device=device)
    simulator.load_checkpoint(ckpt)
    simulator.eval()

    name = 'euler'
    try:
        ck = torch.load(ckpt, map_location='cpu')
        name = (ck.get('phys_config') or {}).get('integrator', 'euler')
    except Exception:
        pass
    integrator = get_integrator(name)

    dataset = KilnRollout(dataset_dir=dataset_dir, split=split)
    transformer = T.Compose([T.Cartesian(norm=False), T.Distance(norm=False)])

    boundary = inner = None
    pred_v = pred_T = delta_prev = None
    curve = []

    for step in range(steps):
        graph = next(dataset)
        graph = transformer(graph).to(device)
        if boundary is None:
            boundary = (graph.x[:, 0] == 1)
            inner = ~boundary
        if pred_v is not None:
            graph.x[:, 1:3] = pred_v
            graph.x[:, 3:4] = pred_T

        cur_v = graph.x[:, 1:3].clone()
        cur_T = graph.x[:, 3:4].clone()
        next_v = graph.y[:, 0:2]
        next_T = graph.y[:, 2:3]

        raw_v, raw_T = simulator(graph, velocity_sequence_noise=None)
        delta_now = torch.cat([raw_v - cur_v, raw_T - cur_T], dim=1)
        delta_app = integrator.advance(delta_now, delta_prev)

        pv = cur_v + delta_app[:, 0:2]
        pT = cur_T + delta_app[:, 2:3]

        # 源项注入（物理单位 K/step）
        # V 在 2,619 个节点上为 0（边界/退化几何），直接除会产生 inf；
        # 这些节点本就被边界条件覆盖，内部节点中 V<=0 的也跳过注入。
        if sign != 0.0 and S_truth is not None and step < S_truth.shape[0]:
            ok = V > 0
            dT_src = torch.zeros_like(V)
            dT_src[ok] = S_truth[step][ok] * dt / (rho * cp * V[ok])
            dT_src = torch.nan_to_num(dT_src, nan=0.0, posinf=0.0, neginf=0.0)
            pT = pT + sign * dT_src.unsqueeze(-1)

        pv = torch.where(boundary.unsqueeze(-1), next_v, pv)
        pT = torch.where(boundary.unsqueeze(-1), next_T, pT)

        pred_v, pred_T = pv.detach(), pT.detach()
        delta_prev = delta_app.detach()
        curve.append(float((pT - next_T).pow(2)[inner].mean().sqrt().item()))

    return curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', default='A0')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--dataset', default=os.path.join(PROJECT_ROOT, 'data', 'datapkls'))
    ap.add_argument('--split', default='test')
    ap.add_argument('--steps', type=int, default=100)
    ap.add_argument('--ckpt', default=None)
    ap.add_argument('--dt', type=float, default=0.2)
    ap.add_argument('--rho', type=float, default=0.35)
    ap.add_argument('--cp', type=float, default=1100.0)
    ap.add_argument('--kcond', type=float, default=0.054)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = args.ckpt or os.path.join(
        PROJECT_ROOT, 'result', 'ablation', f'{args.arm}_s{args.seed}', 'best.pth')

    S, V = truth_source(args.dataset, args.split, args.dt,
                        args.rho, args.cp, args.kcond)
    dT_scale = (S.abs() / V).mean().item() * args.dt / (args.rho * args.cp)
    print(f'真值源项：|S|/V 均值 {dT_scale:.4f} K/步（源项可贡献的温度增量量级）')

    res = {'arm': args.arm, 'seed': args.seed, 'dt': args.dt,
           'n_frames': int(S.shape[0]), 'dT_scale_K': dT_scale}
    for tag, sign in (('base', 0.0), ('oracle', 1.0), ('flipped', -1.0)):
        c = rollout(ckpt, args.dataset, args.split, args.steps, device,
                    S_truth=S, V=V, dt=args.dt, rho=args.rho, cp=args.cp,
                    sign=sign)
        res[tag] = dict(curve=c, late=float(np.mean(c[-10:])),
                        final=float(c[-1]))
        print(f'  {tag:8s} 末步 {c[-1]:7.2f} K   末10步均值 {res[tag]["late"]:7.2f} K')

    b = res['base']['late']
    for tag in ('oracle', 'flipped'):
        res[tag]['delta_pct'] = 100 * (res[tag]['late'] - b) / b
        print(f'  {tag} 相对 base: {res[tag]["delta_pct"]:+.2f}%')

    out = args.out or os.path.join(PROJECT_ROOT, 'result', 'oracle_source',
                                   f'{args.arm}_s{args.seed}.json')
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f'已写入 {out}')


if __name__ == '__main__':
    main()
