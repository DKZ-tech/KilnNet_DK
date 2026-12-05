#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
diagnose_smoothness.py —— 检验"物理约束把预测推向过平滑"假说
=============================================================
背景
----
真实自回归消融显示：加了物理约束的档位（A1–A6）在 100 步 rollout 上
**全部劣于**纯数据基线 A0。本文提出的解释是：软物理约束会把预测场推向
更平滑的解，而平滑会抹掉喷口附近的高梯度结构——单步看不出代价，
长时间滚动才会放大。

本脚本给出**直接的量化证据**：对每个 checkpoint 做 100 步自回归，
逐步记录三个量：

  1. grad_pred : 预测场的平均梯度模长 |∇T|（越低 = 越平滑）
  2. grad_true : 真值场的同一指标（作为参照上界）
  3. ratio     : grad_pred / grad_true（< 1 说明预测比真值更平滑）

若假说成立，应当看到：**误差越大的档位，ratio 越低**（过度平滑越严重），
且两者呈负相关。

指标口径
--------
- 梯度用 utils.physics.lsq_gradient（与守恒残差同一套最小二乘算子）
- 只统计内部节点（node_type == 0）
- 温度用 K（不转 °C，梯度量级才是重点）

用法
----
    python diagnose_smoothness.py --ckpt result/ablation/A0_s42/best.pth \
        --split test --steps 100 --out result/smooth_A0_s42.json

    # HPC 上批量跑 7 档（见 hpc/smoothness.sbatch）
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
from utils.physics import lsq_gradient                    # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


@torch.no_grad()
def run(ckpt, dataset_dir, split, steps, device=None, ring=1, dump_dir=None,
        dump_steps=(0, 32, 65, 99), tag=None):
    """自回归 rollout，逐步记录温度梯度与误差。

    ring : 排除距边界多少跳以内的节点。默认 1——边界节点始终用真值，
           其相邻内部节点若纳入统计，会在"真值/预测"交界处产生人为梯度，
           污染梯度比。排除 1 跳可消除该污染。
    dump_dir : 若给定，把指定步的逐节点场存成 npz（供空间分布图使用）。
    """
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    simulator = Simulator(message_passing_num=15, node_input_size=12,
                          edge_input_size=3, device=device)
    simulator.load_checkpoint(ckpt)
    simulator.eval()

    ck_cfg = {}
    try:
        ck_cfg = torch.load(ckpt, map_location='cpu').get('phys_config') or {}
    except Exception:
        pass
    integrator = get_integrator(ck_cfg.get('integrator') or 'euler')

    transformer = T.Compose([T.Cartesian(norm=False), T.Distance(norm=False)])
    ds = KilnRollout(dataset_dir=dataset_dir, split=split)

    cache = {}
    rows = []
    delta_prev = None
    pred_v_prev = pred_T_prev = None
    boundary = None

    step = 0
    for graph in ds:
        if step >= steps:
            break
        graph = transformer(graph).to(device)

        if boundary is None:
            # 与 evaluate_kiln.py 口径一致：node_type 的 one-hot 首位置 1 即边界
            boundary = (graph.x[:, 0] == 1)
            inner = ~boundary
            # 排除紧贴边界的内部节点：那里输入是"预测"、邻居是"真值"，
            # 梯度是人为拼出来的，不代表模型本身的平滑程度
            for _ in range(ring):
                src, dst = graph.edge_index[0], graph.edge_index[1]
                near = torch.zeros_like(boundary)
                touch = boundary[dst] | boundary[src]
                near.scatter_(0, dst, touch)
                near.scatter_(0, src, touch)
                inner = inner & (~near)

        if pred_v_prev is not None:
            graph.x[:, 1:3] = pred_v_prev
            graph.x[:, 3:4] = pred_T_prev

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

        pred_v_prev, pred_T_prev = pv.detach(), pT.detach()
        delta_prev = delta_app.detach()

        # ---- 逐步指标 ----
        grad_pred_t = lsq_gradient(pT, graph.edge_index, graph.pos,
                                   cache=cache)[:, :, 0]
        grad_true_t = lsq_gradient(next_T, graph.edge_index, graph.pos,
                                   cache=cache)[:, :, 0]
        gp = (grad_pred_t * grad_pred_t).sum(-1).sqrt()[inner].mean().item()
        gt = (grad_true_t * grad_true_t).sum(-1).sqrt()[inner].mean().item()
        rmse = (pT[inner] - next_T[inner]).pow(2).mean().sqrt().item()

        rows.append({'step': step + 1, 'grad_pred': gp, 'grad_true': gt,
                     'ratio': gp / max(gt, 1e-12), 'rmse_T': rmse})

        # ---- 逐节点场导出（少数几帧，供空间分布图）----
        if dump_dir and step in dump_steps:
            _dump(dump_dir, tag, step, graph, pT, next_T,
                  torch.linalg.vector_norm(grad_pred_t, dim=-1),
                  torch.linalg.vector_norm(grad_true_t, dim=-1), inner)

        step += 1

    return rows


def _dump(dump_dir, tag, step, graph, pT, next_T, g_pred, g_true, inner):
    """存一帧：坐标、预测/真值温度、两者梯度模长。"""
    os.makedirs(dump_dir, exist_ok=True)
    arr = lambda t: t.detach().cpu().numpy().reshape(-1).astype(np.float32)
    np.savez_compressed(
        os.path.join(dump_dir, f'{tag}_step{step:03d}.npz'),
        pos=arr(graph.pos), T_pred=arr(pT), T_true=arr(next_T),
        grad_pred=arr(g_pred), grad_true=arr(g_true),
        node_type=arr(graph.x[:, 0]), inner=inner.detach().cpu().numpy(),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--dataset', default=os.path.join(PROJECT_ROOT, 'data', 'datapkls'))
    ap.add_argument('--split', default='test')
    ap.add_argument('--steps', type=int, default=100)
    ap.add_argument('--ring', type=int, default=1,
                    help='排除距边界 N 跳内的节点（0=不排除）')
    ap.add_argument('--tag', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--dump_dir', default=None,
                    help='导出逐节点场 npz 的目录（浏览器需要）')
    args = ap.parse_args()

    tag = args.tag or os.path.basename(os.path.dirname(os.path.abspath(args.ckpt)))
    rows = run(args.ckpt, args.dataset, args.split, args.steps,
               ring=args.ring, dump_dir=args.dump_dir, tag=tag)

    # 汇总：早/中/晚期各取均值，避免只看单帧
    def avg(key, lo, hi):
        sel = rows[lo:hi]
        return float(np.mean([r[key] for r in sel])) if sel else float('nan')

    summary = {
        'tag': tag, 'split': args.split, 'steps': len(rows),
        'ratio_early': avg('ratio', 0, 10),        # 前 10 步
        'ratio_mid': avg('ratio', 40, 60),         # 中段
        'ratio_late': avg('ratio', 90, 100),       # 末段
        'rmse_late': avg('rmse_T', 90, 100),
        'rows': rows,
    }

    print(f'[{tag}] {args.split}  {len(rows)} 步')
    print(f'  梯度比 (预测/真值): 早期 {summary["ratio_early"]:.3f}  '
          f'中段 {summary["ratio_mid"]:.3f}  末段 {summary["ratio_late"]:.3f}')
    print(f'  末段 RMSE_T: {summary["rmse_late"]:.1f} K')

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f'  已写入 {args.out}')


if __name__ == '__main__':
    main()
