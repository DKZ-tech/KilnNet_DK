#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
evaluate_kiln.py —— 统一评估：单步精度 + 多步 rollout 精度 + 物理一致性
============================================================================
消融实验（run_ablation.py）的唯一度量出口。所有档位用**同一套指标**评估，
保证论文表格可直接由结果 JSON/CSV 生成。

【指标口径（论文里要写清楚）】

1. 单步（teacher forcing）：输入真值态，预测下一帧，与真值比较
     RMSE_v      : 速度分量 RMSE，单位 m/s，对 (Δvx² + Δvz²)/2 取均值再开方
     RMSE_T      : 温度 RMSE，单位 K
     relL2_v/T   : 相对 L2 误差 ‖pred−true‖₂ / ‖true‖₂（CFD 论文常用口径）
     eval 节点   : 默认只统计流体内部节点（node_type==0），
                   边界节点是被强制赋真值的，计入会虚高精度

2. 多步 rollout（自回归）：模型把自己的预测写回输入，连推 N 步
     报告第 1/5/10/20/N 步的 RMSE 与 relL2，以及**整个区间的平均**
     （平均比末步更稳，不被单帧异常主导）
     积分格式由 checkpoint 内记录的 integrator 决定（--integrator 可覆盖）

3. 物理一致性（对**预测场**直接计算，不需要训练时的残差损失）
     cint_pred : 预测速度场的积分连续性残差均值 |∮v·n dA| / V（越小越自洽）
     cint_true : 真值场的同一指标 → **数据固有下界**（模型不可能优于它）

4. 源项可学性（可选 --source_r2，需要 checkpoint 内含 source_net）
     R² of S_θ vs 真值源项目标（真值积分能量残差）
     ⚠ 这里报的是**逐点口径**（所有帧所有点摊平，见下方第 4 节实现）。
       源项约半数节点精确为 0 + 重尾 → 逐点 R² 常为负，是数据口径陷阱，
       不代表训练失败。论文报的是**气候态**口径（逐节点沿时间求均值后比较，
       probe_source_learnability.py 给出 ≈0.9074），两者不可混用。

用法：
  python evaluate_kiln.py --ckpt checkpoint/ablation/A0/best.pth --out result/ablation/A0.json
  python evaluate_kiln.py --ckpt ... --split valid --rollout_steps 20
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch_geometric.transforms as T

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset.kiln import KilnRollout
from model.simulator import Simulator
from utils.conservation import build_dual, integral_continuity
from utils.integrator import get_integrator

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


# =====================================================================
# 核心：跑一条轨迹（teacher forcing 或 自回归）
# =====================================================================
@torch.no_grad()
def run_trajectory(ckpt, dataset_dir, split, steps, integrator_name=None,
                   teacher_forcing=False, device=None):
    """返回逐帧的预测/真值数组与积分格式信息。

    teacher_forcing=True  → 每步输入都用真值态（单步精度评估）
    teacher_forcing=False → 自回归（把预测写回输入）
    """
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    simulator = Simulator(message_passing_num=15, node_input_size=12,
                          edge_input_size=3, device=device)
    simulator.load_checkpoint(ckpt)
    simulator.eval()

    # 积分格式：默认用 checkpoint 里记录的（保证与训练口径一致）
    ck_cfg = {}
    try:
        _ck = torch.load(ckpt, map_location='cpu')
        ck_cfg = _ck.get('phys_config') or {}
    except Exception:
        pass
    name = integrator_name or ck_cfg.get('integrator') or 'euler'
    integrator = get_integrator(name)

    transformer = T.Compose([T.Cartesian(norm=False), T.Distance(norm=False)])
    ds = KilnRollout(dataset_dir=dataset_dir, split=split)

    pred_v, pred_T, true_v, true_T, state_v, state_T = [], [], [], [], [], []
    delta_prev = None
    pred_v_prev = None          # 上一步的预测（自回归时写回输入）
    pred_T_prev = None
    boundary = None             # 边界节点掩码：这些节点强制用真值
    n = 0
    for graph in ds:
        if n >= steps:
            break
        graph = transformer(graph).to(device)

        # 边界节点（node_type==1）在所有时刻都直接赋真值——物理上是固定壁面，
        # 不该让模型去"预测"它们。与 rollout_kiln.py 的口径保持一致。
        if boundary is None:
            boundary = (graph.x[:, 0] == 1)

        # ---- 自回归：把上一步的预测写回本步输入态 ----
        # 这是真正的自回归：模型的输出成为下一步的输入。
        # 之前这里只传 delta_prev（AB2 用），predictions 从未写回，
        # 导致所谓 rollout 实际退化为"真值输入下的逐帧单步评估"。
        if not teacher_forcing and pred_v_prev is not None:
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

        if not teacher_forcing:
            # 边界节点强制用真值（与 rollout_kiln.py 完全一致）
            pv = torch.where(boundary.unsqueeze(-1), next_v, pv)
            pT = torch.where(boundary.unsqueeze(-1), next_T, pT)
            pred_v_prev = pv.detach()
            pred_T_prev = pT.detach()
            delta_prev = delta_app.detach()

        pred_v.append(pv.cpu().numpy())
        pred_T.append(pT.cpu().numpy())
        true_v.append(next_v.cpu().numpy())
        true_T.append(next_T.cpu().numpy())
        state_v.append(cur_v.cpu().numpy())
        state_T.append(cur_T.cpu().numpy())
        n += 1

    out = {
        'integrator': integrator.name,
        'integrator_desc': integrator.describe(),
        'teacher_forcing': teacher_forcing,
        'steps': n,
        'pred_v': np.stack(pred_v), 'pred_T': np.stack(pred_T),
        'true_v': np.stack(true_v), 'true_T': np.stack(true_T),
        'state_v': np.stack(state_v), 'state_T': np.stack(state_T),
        'ckpt_config': ck_cfg,
    }
    out['simulator'] = simulator
    return out


# =====================================================================
# 指标
# =====================================================================
def rmse_components(pred, true):
    """分量 RMSE（速度对 2 个分量求均值、温度单分量）。"""
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def rel_l2(pred, true):
    denom = np.sqrt(np.sum(true ** 2))
    return float(np.sqrt(np.sum((pred - true) ** 2)) / max(denom, 1e-30))


def peak_error(pred, true):
    """最大绝对误差（关心火焰峰值温度的场景很重要）。"""
    return float(np.abs(pred - true).max())


def metrics_per_step(traj, node_mask):
    """逐帧指标数组。node_mask : (N,) bool，只统计流体内部节点。"""
    pv = traj['pred_v'][:, node_mask]        # (S,N',2)
    tv = traj['true_v'][:, node_mask]
    pT = traj['pred_T'][:, node_mask]
    tT = traj['true_T'][:, node_mask]
    S = pv.shape[0]
    return {
        'rmse_v': [rmse_components(pv[s], tv[s]) for s in range(S)],
        'rmse_T': [rmse_components(pT[s], tT[s]) for s in range(S)],
        'relL2_v': [rel_l2(pv[s], tv[s]) for s in range(S)],
        'relL2_T': [rel_l2(pT[s], tT[s]) for s in range(S)],
    }


def summarize(name, per_step, S):
    """把逐帧指标压成论文表格用的标量（取若干里程碑步 + 区间均值）。"""
    idx = {
        'step1': 0,
        'step5': min(4, S - 1),
        'step10': min(9, S - 1),
        'step20': min(19, S - 1),
        'stepN': S - 1,
    }
    out = {}
    for k, v in per_step.items():
        for tag, i in idx.items():
            out[f'{name}_{k}@{tag}'] = v[i]
        # 区间均值（跳过第 1 步，避免启动瞬态主导）
        sel = v[1:] if S > 1 else v
        out[f'{name}_{k}_mean'] = float(np.mean(sel))
    return out


def conservation_metric_from_h5(dataset_dir, split, pred_v, true_v, dt=0.2,
                                rho=0.35):
    """积分连续性残差：用预测/真值速度场直接算 ∮v·n dA / V。

    返回 (cint_pred_mean, cint_true_mean)。真值项 = **数据固有下界**
    （离散化误差决定的、任何模型都不可能优于的水平）。
    """
    import h5py
    path = os.path.join(dataset_dir, split + '.h5')
    with h5py.File(path, 'r') as f:
        edge_index = torch.as_tensor(f['edge_index'][:], dtype=torch.long)
        pos = torch.as_tensor(f['pos'][:], dtype=torch.float32)
    cache = {}
    build_dual(pos, edge_index, cache)

    def _score(v_np):
        vals = []
        for s in range(v_np.shape[0]):
            v = torch.as_tensor(v_np[s], dtype=torch.float32)
            r = integral_continuity(v, edge_index, pos, cache=cache)
            vals.append(r.abs().mean().item())
        return float(np.mean(vals))

    return _score(pred_v), _score(true_v)


# =====================================================================
# 主流程
# =====================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--dataset', default=os.path.join(PROJECT_ROOT, 'data', 'datapkls'))
    ap.add_argument('--split', default='test')
    ap.add_argument('--rollout_steps', type=int, default=50)
    ap.add_argument('--integrator', default=None,
                    help='覆盖 checkpoint 记录的积分格式（默认用 checkpoint 内的，'
                         '保证与训练口径一致）')
    ap.add_argument('--rollout_integrator', default=None,
                    help='**只覆盖 rollout 阶段的积分格式**，用于隔离'
                         '「积分器」与「训练目标」两个因素（消融用）')
    ap.add_argument('--tag', default=None, help='结果标识（如 A0/A1…），默认取 ckpt 父目录名')
    ap.add_argument('--out', default=None, help='结果 JSON 路径')
    ap.add_argument('--dt', type=float, default=0.2)
    ap.add_argument('--rho', type=float, default=0.35)
    ap.add_argument('--cp', type=float, default=1100.0)
    ap.add_argument('--kcond', type=float, default=None)
    ap.add_argument('--src_hidden', type=int, default=128)
    ap.add_argument('--src_depth', type=int, default=4)
    ap.add_argument('--source_r2', action='store_true',
                    help='额外报告源项网络 R²（需 checkpoint 内含 source_net）')
    ap.add_argument('--no_save', action='store_true', help='不写 JSON，只打印')
    args = ap.parse_args()

    tag = args.tag or os.path.basename(os.path.dirname(os.path.abspath(args.ckpt)))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    k_cond = args.kcond if args.kcond is not None else 1.4e-4 * args.rho * args.cp

    print('=' * 72)
    print(f'评估 [{tag}]  ckpt={args.ckpt}')
    print(f'  dataset={args.dataset}  split={args.split}  '
          f'rollout_steps={args.rollout_steps}  device={device}')
    print('=' * 72)

    # ---- 节点掩码：只统计流体内部节点（边界节点被强制赋真值）----
    import h5py
    with h5py.File(os.path.join(args.dataset, args.split + '.h5'), 'r') as f:
        node_type = f['node_type'][:]
    node_mask = (node_type == 0)
    print(f'节点: 总 {node_type.size}，流体内部 {int(node_mask.sum())}，'
          f'边界 {int((~node_mask).sum())}（评估只用流体内部节点）')

    result = {'tag': tag, 'ckpt': args.ckpt, 'dataset': args.dataset,
              'split': args.split, 'rollout_steps': args.rollout_steps,
              'n_fluid_nodes': int(node_mask.sum())}

    # ---- 1) 单步（teacher forcing）----
    traj1 = run_trajectory(args.ckpt, args.dataset, args.split,
                           steps=min(args.rollout_steps, 100),
                           integrator_name=args.integrator,
                           teacher_forcing=True, device=device)
    per1 = metrics_per_step(traj1, node_mask)
    result.update(summarize('one', per1, traj1['steps']))
    # 完整逐步曲线（供论文"误差 vs 步数"图；仅标量数组，体积小）
    result['one_curve'] = {k: [float(x) for x in v] for k, v in per1.items()}
    result['one_rmse_T_peak'] = peak_error(
        traj1['pred_T'][:, node_mask, 0], traj1['true_T'][:, node_mask, 0])
    print(f"\n[单步 teacher forcing] 积分格式={traj1['integrator']}")
    print(f"  RMSE_v = {np.mean(per1['rmse_v']):.4f} m/s   "
          f"RMSE_T = {np.mean(per1['rmse_T']):.2f} K   "
          f"relL2_v = {np.mean(per1['relL2_v']):.3e}   "
          f"relL2_T = {np.mean(per1['relL2_T']):.3e}")

    # ---- 2) 多步 rollout（自回归）----
    trajN = run_trajectory(args.ckpt, args.dataset, args.split,
                           steps=args.rollout_steps,
                           integrator_name=(args.rollout_integrator
                                            or args.integrator),
                           teacher_forcing=False, device=device)
    perN = metrics_per_step(trajN, node_mask)
    result.update(summarize('roll', perN, trajN['steps']))
    # 完整逐步曲线（论文核心：长时程误差如何随步数增长/发散）
    result['roll_curve'] = {k: [float(x) for x in v] for k, v in perN.items()}
    result['roll_integrator'] = trajN['integrator']
    print(f"\n[多步 rollout 自回归] 积分格式={trajN['integrator']}  "
          f"步数={trajN['steps']}")
    # 里程碑步（注意 clamp：rollout 步数可能小于 20）
    S_roll = trajN['steps']
    for i in sorted({min(x, S_roll - 1) for x in (0, 4, 9, 19, S_roll - 1)}):
        print(f"  step {i + 1:3d}: RMSE_v={perN['rmse_v'][i]:.4f} m/s   "
              f"RMSE_T={perN['rmse_T'][i]:8.2f} K   "
              f"relL2_T={perN['relL2_T'][i]:.3e}")
    print(f"  区间均值: RMSE_v={np.mean(perN['rmse_v'][1:]):.4f} m/s   "
          f"RMSE_T={np.mean(perN['rmse_T'][1:]):.2f} K")

    # ---- 3) 物理一致性（预测场 vs 真值场）----
    # 注意：守恒算子建立在**完整网格**上（对偶几何依赖全部边），
    # 因此这里必须传未做节点筛选的完整场。
    try:
        c_pred, c_true = conservation_metric_from_h5(
            args.dataset, args.split, trajN['pred_v'], trajN['true_v'])
        result['cint_pred'] = c_pred
        result['cint_true'] = c_true
        result['cint_ratio'] = c_pred / max(c_true, 1e-30)
        print(f'\n[积分连续性一致性] |∮v·n dA| 均值: '
              f'预测={c_pred:.4e}  真值={c_true:.4e}  '
              f'比值={c_pred / max(c_true, 1e-30):.3f}')
    except Exception as e:
        print(f'⚠ 守恒指标计算失败（跳过）: {e}')

    # ---- 4) 源项 R²（可选）----
    if args.source_r2:
        try:
            from utils.source_term import SourceNet, precompute_source_stats
            ck = torch.load(args.ckpt, map_location='cpu')
            if 'source_net' not in ck:
                print('\n⚠ checkpoint 未包含 source_net（该档未启用源项），跳过 R²')
            else:
                st = precompute_source_stats(args.dataset, split=args.split,
                                             dt=args.dt, rho=args.rho,
                                             cp=args.cp, k=k_cond, max_frames=20)
                net = SourceNet.from_state_dict(ck['source_net'])
                net.eval()
                feat = torch.as_tensor(
                    st['feat'].reshape(-1, net.in_dim), dtype=torch.float32)
                with torch.no_grad():
                    p = net(feat).numpy()
                y = st['S'].reshape(-1).astype(np.float64)
                p = p.reshape(-1).astype(np.float64)
                r2 = 1.0 - ((y - p) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-30)
                result['source_r2'] = float(r2)
                result['source_net'] = {'in_dim': net.in_dim, 'hidden': net.hidden,
                                        'depth': net.depth}
                print(f'\n[源项] 结构 MLP({net.in_dim}→{net.hidden}×{net.depth})  '
                      f'R²({args.split}) = {r2:.4f}')
        except Exception as e:
            print(f'⚠ 源项 R² 计算失败（跳过）: {e}')

    # ---- 汇总输出 ----
    print('\n' + '=' * 72)
    print('汇总（论文表格口径）')
    print('=' * 72)
    key_rows = [
        ('单步 RMSE_v (m/s)', result.get('one_rmse_v_mean')),
        ('单步 RMSE_T (K)', result.get('one_rmse_T_mean')),
        ('单步 relL2_T', result.get('one_relL2_T_mean')),
        (f'{args.rollout_steps}步 RMSE_v (m/s)', result.get('roll_rmse_v@stepN')),
        (f'{args.rollout_steps}步 RMSE_T (K)', result.get('roll_rmse_T@stepN')),
        (f'{args.rollout_steps}步 relL2_T', result.get('roll_relL2_T@stepN')),
        ('rollout 区间均值 RMSE_v', result.get('roll_rmse_v_mean')),
        ('rollout 区间均值 RMSE_T', result.get('roll_rmse_T_mean')),
        ('守恒残差(预测/真值)', result.get('cint_ratio')),
        ('源项 R²', result.get('source_r2')),
    ]
    for k, v in key_rows:
        if v is None:
            print(f'  {k:<28} ——')
        elif isinstance(v, float):
            print(f'  {k:<28} {v:.4f}')

    if args.out and not args.no_save:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f'\n结果已写入 {args.out}')

    return result


if __name__ == '__main__':
    main()
