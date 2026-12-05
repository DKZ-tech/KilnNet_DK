#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
rollout_kiln.py —— 回转窑 plane-zx 截面自回归 rollout + 可视化
============================================================
对标 rollout.py（圆柱绕流），针对回转窑 Kiln 数据集适配：

核心：训练完的模型"自己连猜 N 步"，把每步预测的速度写回输入继续推演，
      与真值对比，检验误差是否会累积爆炸。产出预测 vs 真值的对比视频/GIF。

时间积分格式（--integrator）：
  euler（默认，原版 MGN 行为）
      u_{t+1} = u_t + Δu_t^pred
  ab2（二阶 Adams-Bashforth）
      u_{t+1} = u_t + 1.5·Δu_t^pred − 0.5·Δu_{t−1}^pred
  注意：ab2 必须与「用 --integrator ab2 训练的权重」配套使用。
  若用欧拉权重跑 AB2 推进，属于口径不一致，误差可能反而变大
  （原因见 utils/integrator.py 的说明）。脚本会自动读 checkpoint 里记录的
  integrator 并给出提示。

用法：
  python rollout_kiln.py --ckpt checkpoint/kiln_best.pth --dataset data/datapkls
  python rollout_kiln.py --ckpt result/ablation/A6_s42/best.pth --integrator ab2
"""

import argparse
import json
import os
import pickle
import numpy as np
import torch
from torch_geometric.loader import DataLoader
import torch_geometric.transforms as T

from dataset import KilnRollout
from model.simulator import Simulator
from utils.noise import get_velocity_noise
from utils.utils import NodeType
from utils.integrator import get_integrator


def main():
    # 项目根目录（脚本所在目录），保证从任意 cwd 运行都能定位数据/模型
    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=os.path.join(PROJECT_ROOT, 'checkpoint', 'kiln_best.pth'))
    ap.add_argument('--dataset', default=os.path.join(PROJECT_ROOT, 'data', 'datapkls'))
    ap.add_argument('--split', default='test')
    ap.add_argument('--rollout_steps', type=int, default=50,
                    help='自回归推演多少步（test 集有 103 帧，最多 102 步）')
    ap.add_argument('--integrator', choices=['euler', 'ab2', 'auto'], default='auto',
                    help='时间积分格式。auto=读取 checkpoint 中记录的格式（推荐）；'
                         '也可显式指定以做「训练/推理口径不一致」的对照实验')
    ap.add_argument('--out', default=None, help='结果 pkl 路径（默认 result/kiln_rollout.pkl）')
    ap.add_argument('--metrics', default=None,
                    help='把逐步 RMSE 曲线写成 JSON（供 evaluate_kiln.py / 论文画图复用）')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    simulator = Simulator(message_passing_num=15, node_input_size=12,
                          edge_input_size=3, device=device)
    simulator.load_checkpoint(args.ckpt)
    simulator.eval()
    print(f'已加载模型: {args.ckpt}')

    # 积分格式：auto 时以 checkpoint 记录为准（保证与训练口径一致）
    ck_name = ''
    try:
        ck = torch.load(args.ckpt, map_location='cpu')
        ck_name = (ck.get('phys_config') or {}).get('integrator', '')
    except Exception:
        pass
    if args.integrator == 'auto':
        name = ck_name or 'euler'
        if not ck_name:
            print('⚠ checkpoint 未记录 integrator 字段（旧权重），按 euler 处理')
    else:
        name = args.integrator
        if ck_name and ck_name != name:
            print(f'⚠ 口径不一致提示：checkpoint 训练用 {ck_name}，'
                  f'当前推理用 {name}。AB2 推进需要 AB2 目标训练的权重，'
                  f'否则误差可能反而变大（详见 utils/integrator.py）')
    integrator = get_integrator(name)
    print(integrator.describe())

    # 用 KilnRollout 顺序逐帧推演
    dataset = KilnRollout(dataset_dir=args.dataset, split=args.split)
    transformer = T.Compose([T.Cartesian(norm=False), T.Distance(norm=False)])

    # rollout 一次只处理一张图（batch=1），保持节点顺序
    pred_v_list, pred_T_list = [], []
    true_v_list, true_T_list = [], []
    mask = None
    predicted_velocity = None
    predicted_temperature = None
    delta_prev = None      # AB2：上一步实际施加的增量（3 维，物理单位）

    # 手动逐帧推演（不依赖 DataLoader，直接调 dataset）
    step = 0
    while step < args.rollout_steps:
        graph = next(dataset)  # KilnRollout.__next__ 返回一帧的图
        graph = transformer(graph).to(device)

        # 掩码：边界节点（node_type=1）用真值，流体节点用预测
        if mask is None:
            node_type = graph.x[:, 0]
            mask = (node_type == 1)

        # 自回归：把上一步的预测值写回当前帧，作为本步输入态
        if predicted_velocity is not None:
            graph.x[:, 1:3] = predicted_velocity.detach()
            graph.x[:, 3:4] = predicted_temperature.detach()

        # 本步的输入态（首步为真值，之后为自回归预测值）
        cur_v = graph.x[:, 1:3].clone()
        cur_T = graph.x[:, 3:4].clone()

        next_v = graph.y[:, 0:2]   # 真值速度
        next_T = graph.y[:, 2:3]   # 真值温度

        # 推理：eval 模式返回 (下一帧速度, 下一帧温度)，即 cur + Δu^pred
        raw_v, raw_T = simulator(graph, velocity_sequence_noise=None)

        # 取出模型给出的原始增量 Δu^pred（物理单位）
        delta_now = torch.cat([raw_v - cur_v, raw_T - cur_T], dim=1)   # (N,3)

        # 时间积分：得到实际施加到状态上的增量
        delta_applied = integrator.advance(delta_now, delta_prev)
        predicted_velocity = cur_v + delta_applied[:, 0:2]
        predicted_temperature = cur_T + delta_applied[:, 2:3]
        delta_prev = delta_applied.detach()

        # 边界节点强制用真值
        predicted_velocity[mask] = next_v[mask]
        predicted_temperature[mask] = next_T[mask]

        pred_v_list.append(predicted_velocity.detach().cpu().numpy())
        pred_T_list.append(predicted_temperature.detach().cpu().numpy())
        true_v_list.append(next_v.detach().cpu().numpy())
        true_T_list.append(next_T.detach().cpu().numpy())
        step += 1

    crds = graph.pos.cpu().numpy()  # (N,2) 单元中心坐标 x,z

    # 保存结果：速度预测/真值 + 温度预测/真值
    os.makedirs('result', exist_ok=True)
    result = [np.stack(pred_v_list), np.stack(true_v_list),
              np.stack(pred_T_list), np.stack(true_T_list)]
    out_path = args.out or os.path.join(PROJECT_ROOT, 'result', 'kiln_rollout.pkl')
    with open(out_path, 'wb') as f:
        pickle.dump([result, crds], f)
    print(f'rollout 完成（积分格式={integrator.name}），结果保存到 {out_path}')

    # 打印 RMSE 随步数变化（速度 + 温度）
    print('\nRMSE 随推演步数变化（速度幅值 m/s）:')
    for s in [0, 5, 10, 20, 30, 40, step-1]:
        if s < step and s < len(true_v_list):
            tv = np.linalg.norm(true_v_list[s], axis=-1)
            pv = np.linalg.norm(pred_v_list[s], axis=-1)
            rmse = float(np.sqrt(np.mean((tv - pv) ** 2)))
            print(f'  step {s:3d}: RMSE_v = {rmse:.4f} m/s')

    print('\nRMSE 随推演步数变化（温度 K）:')
    for s in [0, 5, 10, 20, 30, 40, step-1]:
        if s < step and s < len(true_T_list):
            rmse_T = float(np.sqrt(np.mean((true_T_list[s] - pred_T_list[s]) ** 2)))
            print(f'  step {s:3d}: RMSE_T = {rmse_T:.2f} K')

    # 逐步 RMSE 曲线（可选导出，供消融汇总 / 论文画图）
    if args.metrics:
        rv = [float(np.sqrt(np.mean(
            (np.linalg.norm(true_v_list[s], axis=-1)
             - np.linalg.norm(pred_v_list[s], axis=-1)) ** 2))) for s in range(step)]
        rt = [float(np.sqrt(np.mean((true_T_list[s] - pred_T_list[s]) ** 2)))
              for s in range(step)]
        os.makedirs(os.path.dirname(os.path.abspath(args.metrics)), exist_ok=True)
        with open(args.metrics, 'w', encoding='utf-8') as f:
            json.dump({'integrator': integrator.name, 'steps': step,
                       'rmse_v': rv, 'rmse_t': rt,
                       'rmse_v@50': rv[min(49, step - 1)],
                       'rmse_t@50': rt[min(49, step - 1)]}, f, indent=2)
        print(f'逐步 RMSE 曲线已写入 {args.metrics}')

    print('\n下一步：运行 render_kiln.py 生成预测 vs 真值的对比视频/GIF')


if __name__ == '__main__':
    main()
