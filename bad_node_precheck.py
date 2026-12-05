#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
bad_node_precheck.py —— 坏点主导假设的零成本预检
================================================
对应 docs/坏点主导验证实验设计.md §0：不训练任何新模型，只用现有
checkpoint 做事后分析，判断"坏点主导是约束失效根因"这一假设是否值得
投入 42 次训练去验证。

做法：
  1. 加载 result/bad_nodes/bad_nodes.npz 的真值场坏点掩码
  2. 对若干档位（默认 A0/A1/A2）做 100 步真实自回归 rollout
  3. 在里程碑步导出逐节点温度平方误差
  4. 分解：坏点(top5% / top10%) 与 好点 各自的 RMSE，以及坏点承担的
     误差占比；再看约束档(A1/A2)相对基线(A0)的**劣化**有多少落在坏点上

关键判读（文档 §0）：
  · 若约束档的劣化几乎全在坏点上 → 坏点主导很可能成立，值得上训练实验
  · 若好点上也明显劣化 → 坏点只是部分原因，降维不闭合独立起作用

输出：result/bad_nodes/precheck_{ARM}_s{SEED}.json

运行：
    python bad_node_precheck.py --arm A0 --seed 42
    # HPC 批量见 hpc/bad_node_precheck.sbatch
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

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


@torch.no_grad()
def rollout_per_node(ckpt, dataset_dir, split, steps, device):
    """真实自回归 rollout，返回 (steps,N) 的温度平方误差与内部节点掩码。"""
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

    boundary = inner = None
    pred_v = pred_T = delta_prev = None
    sq_err, rmse_T = [], []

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
        pv = torch.where(boundary.unsqueeze(-1), next_v, pv)
        pT = torch.where(boundary.unsqueeze(-1), next_T, pT)

        pred_v, pred_T = pv.detach(), pT.detach()
        delta_prev = delta_app.detach()

        e2 = (pT - next_T).pow(2).squeeze(-1)          # (N,)
        sq_err.append(e2.cpu().numpy())
        rmse_T.append(float(e2[inner].mean().sqrt().item()))

    return np.stack(sq_err), inner.cpu().numpy(), np.array(rmse_T)


def summarize(e2, inner, bad5, bad10):
    """把末段误差分解到坏点/好点。"""
    def rmse(sel):
        v = e2[sel]
        return float(np.sqrt(v.mean())) if v.size else float('nan')

    def share(sel):
        tot = e2[inner].sum()
        return float(e2[sel].sum() / tot * 100) if tot > 0 else float('nan')

    good5 = inner & (~bad5)
    good10 = inner & (~bad10)
    return {
        'rmse_all': rmse(inner),
        'rmse_bad5': rmse(inner & bad5),
        'rmse_good5': rmse(good5),
        'share_bad5_pct': share(inner & bad5),
        'rmse_bad10': rmse(inner & bad10),
        'rmse_good10': rmse(good10),
        'share_bad10_pct': share(inner & bad10),
        'n_inner': int(inner.sum()), 'n_bad5': int((inner & bad5).sum()),
        'n_bad10': int((inner & bad10).sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--ckpt', default=None,
                    help='默认 result/ablation/{arm}_s{seed}/best.pth')
    ap.add_argument('--dataset', default=os.path.join(PROJECT_ROOT, 'data', 'datapkls'))
    ap.add_argument('--split', default='test')
    ap.add_argument('--steps', type=int, default=100)
    ap.add_argument('--bad_nodes', default=os.path.join(
        PROJECT_ROOT, 'result', 'bad_nodes', 'bad_nodes.npz'))
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = args.ckpt or os.path.join(
        PROJECT_ROOT, 'result', 'ablation',
        f'{args.arm}_s{args.seed}', 'best.pth')

    d = np.load(args.bad_nodes)
    bad5, bad10 = d['top5'], d['top10']

    e2, inner, curve = rollout_per_node(ckpt, args.dataset, args.split,
                                        args.steps, device)

    late = slice(max(0, args.steps - 10), args.steps)     # 末 10 步
    early = slice(0, 10)                                   # 首 10 步
    res = {
        'arm': args.arm, 'seed': args.seed, 'steps': args.steps,
        'rmse_curve': curve.tolist(),
        'early': summarize(e2[early].mean(0), inner, bad5, bad10),
        'late': summarize(e2[late].mean(0), inner, bad5, bad10),
    }

    print(f'[{args.arm}_s{args.seed}] {args.steps} 步 rollout')
    for tag in ('early', 'late'):
        s = res[tag]
        print(f'  {tag:5s} 全场 {s["rmse_all"]:7.2f} K | '
              f'坏点5% {s["rmse_bad5"]:8.2f} K | 好点 {s["rmse_good5"]:7.2f} K | '
              f'坏点占误差 {s["share_bad5_pct"]:5.1f}%')

    out = args.out or os.path.join(
        PROJECT_ROOT, 'result', 'bad_nodes',
        f'precheck_{args.arm}_s{args.seed}.json')
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f'已写入 {out}')


if __name__ == '__main__':
    main()
