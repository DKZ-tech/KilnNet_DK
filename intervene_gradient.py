#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
intervene_gradient.py —— 梯度放大与误差累积的因果检验（干预实验）
=================================================================
背景与动机
----------
正文 3.3 节报告：rollout 中梯度比 Γ_t 与末段 RMSE 显著相关（r = +0.64，
n = 49），但这是相关性，不足以支撑因果结论。本脚本用**干预**把相关性升级：

    在 rollout 的每一步，只对"高梯度节点"施加局部阻尼（平滑），
    保持模型、权重、数据、积分格式全部不变，观察末段误差是否下降。

关键对照：同样对"低梯度节点"和"随机节点"施加**同等强度、同等数量**
的阻尼。若三类干预带来的误差变化相近，则抑制梯度本身并无特殊作用，
梯度放大只是伴随现象；若只有高梯度阻尼有效，则梯度放大是因果链条的一环。

为什么这个设计能支持因果
------------------------
干预直接改变了"梯度累积"这一中间变量，而其他变量保持不变。若结果随
中间变量的改变而系统改变，且该效应无法由等量随机扰动复现，则中间变量
处于因果路径上（经典的 intervening-variable 论证）。

干预算子
--------
对选中的节点集合 S，每步对温度做一次邻居平均阻尼：

    T_i ← (1 - α)·T_i + α·mean_{j∈N(i)} T_j,   i ∈ S

边界节点不参与（始终赋真值）。α 为阻尼强度，可扫描。

运行
----
    # 单档、单种子、四种策略、三档强度
    python intervene_gradient.py --ckpt result/ablation/A0_s42/best.pth \
        --steps 100 --alphas 0.2 0.5 0.8 --fractions 0.05 0.1 0.2 \
        --out result/intervention/A0_s42.json

    # HPC 批量见 hpc/intervention.sbatch

产物：JSON，含每种 (策略, 分位, 强度) 组合的逐步 RMSE 与末段均值。
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch_geometric.transforms as T

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset.kiln import KilnRollout                       # noqa: E402
from model.simulator import Simulator                      # noqa: E402
from utils.integrator import get_integrator                # noqa: E402
from utils.physics import lsq_gradient                     # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def _neighbor_mean(values, edge_index, n):
    """按边拓扑求邻居均值：values (N,1) -> (N,1)。无邻居的节点返回自身。"""
    src, dst = edge_index[0], edge_index[1]
    acc = torch.zeros((n, values.shape[1]), dtype=values.dtype,
                      device=values.device)
    cnt = torch.zeros(n, dtype=values.dtype, device=values.device)
    acc.index_add_(0, dst, values[src])
    ones = torch.ones(src.shape[0], dtype=values.dtype, device=values.device)
    cnt.index_add_(0, dst, ones)
    acc.index_add_(0, src, values[dst])          # 双向，保证对称
    cnt.index_add_(0, src, ones)
    return torch.where(cnt.unsqueeze(-1) > 0,
                       acc / cnt.clamp_min(1).unsqueeze(-1), values)


def _select_nodes(inner, grad_mag, policy, frac, generator=None):
    """按策略选出要阻尼的内部节点集合。

    high   : 梯度模长最高的 frac 比例
    low    : 梯度模长最低的 frac 比例
    random : 从内部节点随机抽同样数量
    """
    idx = torch.nonzero(inner, as_tuple=False).squeeze(-1)
    if idx.numel() == 0:
        return idx
    k = max(1, int(round(frac * idx.numel())))
    g = grad_mag[idx]
    if policy == 'high':
        sel = torch.topk(g, k, largest=True).indices
    elif policy == 'low':
        sel = torch.topk(g, k, largest=False).indices
    elif policy == 'random':
        perm = torch.randperm(idx.numel(), device=idx.device, generator=generator)
        sel = perm[:k]
    else:
        raise ValueError(policy)
    return idx[sel]


@torch.no_grad()
def rollout(ckpt, dataset_dir, split, steps, policy='none', frac=0.1,
            alpha=0.0, device=None, ring=1, seed=0):
    """执行一次自回归 rollout，返回逐步 RMSE 曲线与诊断量。"""
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    simulator = Simulator(message_passing_num=15, node_input_size=12,
                          edge_input_size=3, device=device)
    simulator.load_checkpoint(ckpt)
    simulator.eval()

    try:
        ck = torch.load(ckpt, map_location='cpu')
        name = (ck.get('phys_config') or {}).get('integrator', 'euler')
    except Exception:
        name = 'euler'
    integrator = get_integrator(name)

    dataset = KilnRollout(dataset_dir=dataset_dir, split=split)
    transformer = T.Compose([T.Cartesian(norm=False), T.Distance(norm=False)])
    gen = torch.Generator(device=device).manual_seed(seed)

    boundary = inner = None
    pred_v = pred_T = delta_prev = None
    cache = {}
    rows = []

    for step in range(steps):
        graph = next(dataset)
        graph = transformer(graph).to(device)

        if boundary is None:
            boundary = (graph.x[:, 0] == 1)
            inner = ~boundary
            for _ in range(ring):
                src, dst = graph.edge_index[0], graph.edge_index[1]
                near = torch.zeros_like(boundary)
                touch = boundary[dst] | boundary[src]
                near.scatter_(0, dst, touch)
                near.scatter_(0, src, touch)
                inner = inner & (~near)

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

        # ---- 干预：在第 10 步之后开始（前 10 步偏差尚未生长）----
        if policy != 'none' and step >= 10:
            g = lsq_gradient(pT, graph.edge_index, graph.pos,
                             cache=cache)[:, :, 0]
            gmag = torch.linalg.vector_norm(g, dim=-1)
            sel = _select_nodes(inner, gmag, policy, frac, generator=gen)
            if sel.numel() > 0:
                nb = _neighbor_mean(pT, graph.edge_index, pT.shape[0])
                pT[sel] = (1.0 - alpha) * pT[sel] + alpha * nb[sel]

        pv = torch.where(boundary.unsqueeze(-1), next_v, pv)
        pT = torch.where(boundary.unsqueeze(-1), next_T, pT)

        pred_v, pred_T = pv.detach(), pT.detach()
        delta_prev = delta_app.detach()

        g_pred = lsq_gradient(pT, graph.edge_index, graph.pos,
                              cache=cache)[:, :, 0]
        g_true = lsq_gradient(next_T, graph.edge_index, graph.pos,
                              cache=cache)[:, :, 0]
        gp = torch.linalg.vector_norm(g_pred, dim=-1)[inner].mean().item()
        gt = torch.linalg.vector_norm(g_true, dim=-1)[inner].mean().item()
        rmse = (pT[inner] - next_T[inner]).pow(2).mean().sqrt().item()
        rows.append({'step': step + 1, 'ratio': gp / max(gt, 1e-12),
                     'rmse_T': rmse})

    return rows


def _late_mean(rows):
    """末段均值：取后 10% 的步，至少 1 步。

    不能写死 rows[90:]：冒烟测试只跑十几步时该切片为空，会得到 nan。
    """
    n = len(rows)
    if n == 0:
        return float('nan')
    lo = max(0, n - max(1, n // 10))
    return float(np.mean([r['rmse_T'] for r in rows[lo:]]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--dataset', default=os.path.join(PROJECT_ROOT, 'data', 'datapkls'))
    ap.add_argument('--split', default='test')
    ap.add_argument('--steps', type=int, default=100)
    ap.add_argument('--ring', type=int, default=1)
    ap.add_argument('--policies', nargs='+', default=['high', 'low', 'random'])
    ap.add_argument('--fractions', nargs='+', type=float, default=[0.05, 0.1, 0.2])
    ap.add_argument('--alphas', nargs='+', type=float, default=[0.2, 0.5, 0.8])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tag = os.path.basename(os.path.dirname(os.path.abspath(args.ckpt)))

    # 基线：不干预
    base = rollout(args.ckpt, args.dataset, args.split, args.steps,
                   policy='none', device=device, ring=args.ring, seed=args.seed)
    base_late = _late_mean(base)

    results = {'tag': tag, 'ckpt': args.ckpt, 'split': args.split,
               'steps': args.steps, 'seed': args.seed,
               'baseline': {'late': base_late, 'rows': base},
               'interventions': []}

    print(f'[{tag}] 基线末段 RMSE_T = {base_late:.2f} K')
    print(f'{"policy":>8} {"frac":>6} {"alpha":>6} {"late":>9} {"Δ":>8} {"Δ%":>8}')

    for pol in args.policies:
        for fr in args.fractions:
            for al in args.alphas:
                rows = rollout(args.ckpt, args.dataset, args.split, args.steps,
                               policy=pol, frac=fr, alpha=al, device=device,
                               ring=args.ring, seed=args.seed)
                late = _late_mean(rows)
                d = late - base_late
                results['interventions'].append({
                    'policy': pol, 'frac': fr, 'alpha': al,
                    'late': late, 'delta': d,
                    'delta_pct': 100.0 * d / base_late, 'rows': rows})
                print(f'{pol:>8} {fr:6.2f} {al:6.2f} {late:9.2f} '
                      f'{d:+8.2f} {100 * d / base_late:+7.2f}%')

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f'已写入 {args.out}')


if __name__ == '__main__':
    main()
