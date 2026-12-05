#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
train_kiln_full.py —— 回转窑 GNN 正式训练入口
==================================================================================
功能：
  1. 每个 epoch 结束后在 valid 集评估 val_loss
  2. 早停：val_loss 连续 patience 个 epoch 不改善即停止
  3. 断点续训：保存 model + optimizer + normalizer + 最佳 val_loss，
     中断后可 --resume 继续
  4. 保存 best checkpoint（val_loss 最低时的模型）
  5. 【新增】软物理约束（连续性/动量/能量残差）作为损失罚项，
     支持权重配置、warmup 调度、EMA 归一化、分项日志导出
  6. 【新增】守恒形式（控制体积分）约束 + 可学习源项（燃烧放热补偿）
  7. 【新增】时间积分格式：--integrator euler|ab2（二阶 Adams-Bashforth）

用法：
  # 纯数据驱动训练（与之前行为完全一致）
  python train_kiln_full.py --dataset data/datapkls_120 --batch 4 --epochs 300

  # 启用软物理约束（三档权重用默认值：cont=1e-3 mom=1e-2 energy=1e-3）
  python train_kiln_full.py --dataset data/datapkls --batch 4 --epochs 300 --physics

  # 只开连续性约束（推荐的第一步，最稳）
  python train_kiln_full.py --w_cont 1e-3 --w_mom 0 --w_energy 0

  # 自定义权重 + warmup + 导出物理残差日志（供论文画收敛曲线）
  python train_kiln_full.py --physics --phys_warmup 10 --phys_log result/phys_log.csv

  # 完整创新栈：积分守恒 + 可学习源项 + AB2 二阶积分
  python train_kiln_full.py --phys_form integral --wc_int 1e-3 \
      --source_term --w_src_sup 1.0 --src_pretrain_steps 2000 \
      --integrator ab2 --seed 42 --epochs 300

  # 断点续训
  python train_kiln_full.py --resume

显存说明：RTX 2060 (6.4GB) 下 batch=4 稳定，batch>=8 易显存溢出。
          开启物理约束会额外占用显存（梯度需保留到残差计算），
          若 OOM 请把 batch 降到 2。
"""

import argparse
import contextlib
import csv
import os

import torch
import torch_geometric.transforms as T
from torch_geometric.loader import DataLoader

from dataset import Kiln, KilnRollout
from model.simulator import Simulator
from utils.noise import get_velocity_noise
from utils.utils import NodeType
from utils.physics import PhysicsResidual
from utils.conservation import ConservationResidual
from utils.source_term import SourceTerm, precompute_source_stats
from utils.integrator import get_integrator


def _normalizer_ready(normalizer, min_accumulations=5):
    """输出归一化器是否已有足够统计量做可靠反归一化。

    训练最初几个 batch 里 normalizer 的 std 还很小/不稳，此时 inverse() 会把
    预测变化量放大成失真的物理量，进而让物理残差虚假巨大。
    未就绪时跳过物理项（纯数据先行），就绪后自然接入。
    """
    try:
        return float(normalizer._num_accumulations.detach().cpu()) >= min_accumulations
    except Exception:
        return True


def compute_loss(model, graph, device, noise_std, training=True,
                 phys=None, cons=None, src=None, epoch=0, integrator=None):
    """单次前向 + 计算 loss（数据 MSE + 可选软物理约束 + 可选源项约束）。

    训练和评估都走 simulator 的 training 分支（预测变化量 vs 真值变化量），
    保证 train_loss 和 val_loss 同口径可比。评估时用 no_grad 包住（见 evaluate）。

    integrator : utils.integrator.Integrator | None
        时间积分格式。'euler'（默认）行为与历史版本完全一致；'ab2' 时：
          · 数据项目标修正为 (2/3)Δu_t + (1/3)Δu_{t−1}（口径与 AB2 rollout 一致）
          · 物理/守恒/源项残差改在**实际施加到状态的增量**上计算（1.5Δ_t − 0.5Δ_{t−1}）

    返回 (total_loss, parts)，parts 含：
        parts['data']  —— 纯数据 MSE（标量 float）
        parts['cont'/'mom'/'energy'] —— 逐点物理残差（float 或 None）
        parts['cint'/'eint']         —— 积分守恒残差（float 或 None）
        parts['src_sup'/'src_cons']  —— 源项监督 / 守恒一致性（float 或 None）
    """
    integrator = get_integrator(integrator) if integrator is not None else get_integrator('euler')
    graph = transformer(graph).to(device)
    node_type = graph.x[:, 0]

    # 物理约束需要「物理单位」的当前状态。simulator.forward 内部会把 graph.x
    # 覆盖成归一化后的特征，所以必须在此之前留存原始副本。
    # 原始布局：x = [node_type(0) | velocity(1:3) | temperature(3) | pressure(4) | time(5)]
    phys_active = (phys is not None and phys.enabled
                   and _normalizer_ready(model._output_normalizer)
                   and phys.weight_scale(epoch) > 0.0)
    cons_active = (cons is not None and cons.enabled
                   and _normalizer_ready(model._output_normalizer)
                   and cons.weight_scale(epoch) > 0.0)
    src_active = (src is not None and src.enabled
                  and _normalizer_ready(model._output_normalizer)
                  and src.weight_scale(epoch) > 0.0)
    any_phys = phys_active or cons_active or src_active
    x_raw = graph.x.clone() if any_phys else None

    if training:
        noise = get_velocity_noise(graph, noise_std=noise_std, device=device)
    else:
        noise = torch.zeros_like(graph.x[:, 1:3], device=device)

    pred, target = model(graph, noise)      # 均为**归一化**的变化量 [Δv(2)|ΔT(1)]

    # ---- AB2：修正数据项目标（直接在归一化空间组合，系数和=1 可交换）----
    prev_delta = getattr(graph, 'prev_delta', None)
    normalizer_ready = _normalizer_ready(model._output_normalizer)
    if integrator.name == 'ab2' and prev_delta is not None and normalizer_ready:
        prev_norm = model._output_normalizer(prev_delta, False)   # 不累计统计量
        target_eff = integrator.training_target(target, prev_norm)
    else:
        target_eff = target

    mask = torch.logical_or(node_type == NodeType.NORMAL, node_type == NodeType.OUTFLOW)
    loss_data = torch.mean(((pred - target_eff) ** 2)[mask])

    parts = {'data': float(loss_data.detach().cpu()),
             'cont': None, 'mom': None, 'energy': None,
             'cint': None, 'eint': None,
             'src_sup': None, 'src_cons': None}

    total = loss_data

    if x_raw is not None:
        # pred 是**归一化**的变化量，反归一化回物理单位才能算残差
        pred_phys = model._output_normalizer.inverse(pred)
        v_cur = x_raw[:, 1:3]      # 当前速度 (N,2) 物理单位
        T_cur = x_raw[:, 3:4]      # 当前温度 (N,1) K
        p_cur = x_raw[:, 4:5]      # 当前压力 (N,1)

        # 物理残差检验的应该是**实际施加到状态上的增量**。
        # euler: 就是 pred；ab2: 1.5Δ_t − 0.5Δ_{t−1}（与 rollout 同口径）。
        if integrator.name == 'ab2' and prev_delta is not None:
            pred_phys_eff = integrator.advance(pred_phys, prev_delta)
        else:
            pred_phys_eff = pred_phys

        if phys_active:
            loss_phys, raw, _terms = phys(pred_phys_eff, v_cur, p_cur, T_cur,
                                          graph, mask, epoch=epoch)
            total = total + loss_phys
            for k, v in raw.items():
                parts[k] = float(v.detach().cpu())

        if cons_active:
            loss_cons, raw_c, _terms = cons(pred_phys_eff, v_cur, T_cur,
                                            graph, mask, epoch=epoch)
            total = total + loss_cons
            for k, v in raw_c.items():
                parts[k] = float(v.detach().cpu())

        if src_active:
            loss_src, raw_s, _terms = src(pred_phys_eff, v_cur, T_cur,
                                          graph, mask, epoch=epoch)
            total = total + loss_src
            for k, v in raw_s.items():
                parts['src_' + k] = float(v.detach().cpu())

    return total, parts


def compute_loss_multistep(model, graph, device, noise_std, k,
                           integrator=None, weights=None,
                           pushforward_mode='detach_all',
                           phys=None, cons=None, src=None, epoch=0):
    """k 步展开训练（pushforward / rollout training）的数据损失。

    与 compute_loss 的关系：k=1 时两者在数学上等价（就是标准的单步训练）。
    k>1 时，模型自己的预测被写回输入、连续前推 k 步，这部分训练信号是
    单步训练**完全看不到**的：它直接惩罚"误差在迭代中如何被放大"，而
    单步训练只惩罚"当前帧猜得准不准"。

    这正是第 4.1 节"维度错配"论断所指向的作用点。若该手段同样不能改善
    长时程精度，则"空间约束无效"可以升级为"单帧层面的任何改动都无效"；
    若有效，则说明失效确实位于时间传播维度，且可以被训练目标捕获。

    pushforward_mode 控制梯度如何在 k 步之间流动（2026-11-25 新增，
    修正此前版本的缺陷：v_cur/T_cur 写回时未 detach，梯度穿透全部 k 步，
    k=8 时相当于约 120 层深的计算图，这很可能是 B3/B5 训练失稳、两极
    分化的真正原因，而不是"展开训练本身无效"——详见
    docs/研究方案_诊断转方法_v1.md 第 2 节）：

    - 'detach_all'（默认）：每一步都计算损失并累加，但写回下一步输入前
      对 v_next/T_next 做 detach，梯度只在当前步内流动，不跨步累积。
      这是对"梯度不要穿透 k 步"这一要求最温和的修正，仍保留逐步损失。
    - 'last_only'：标准 Brandstetter et al. (ICLR 2022) pushforward
      trick。前 k-1 步整体包在 torch.no_grad() 里做纯前向（把模型推到
      它自己会遇到的噪声状态），只有第 k 步纳入梯度与损失。

    旧版本（v_cur/T_cur 不 detach、梯度穿透全部 k 步）不再可选：那是
    一个未被识别的 bug，不是一种合理的训练方式，不设兼容开关。

    phys/cons/src（2026-12-01 新增，详见
    docs/研究方案_A7与物理约束结合_v1.md）：与 compute_loss 共用同一组
    PhysicsResidual/ConservationResidual/SourceTerm 对象。在每一个**纳入
    损失的步**（即 step_no_grad 为 False 的那一步：last_only 模式下只有
    第 k 步，detach_all 模式下每一步），用该步**实际施加到状态上的增量**
    （delta_app，与 compute_loss 的 pred_phys_eff 同口径）和该步更新前的
    v_cur/T_cur/p_cur，调用与单步训练完全相同的残差函数，把物理/守恒/
    源项损失加到该步的数据损失上。这是可行的，因为这些步本身就有梯度
    （否则也不会被纳入损失）；之所以此前被认为"互斥"，是因为旧实现从未
    尝试把这组残差函数接到多步展开的损失步上，而不是因为数学上不可行。
    中间的无梯度步（step_no_grad=True）没有梯度，对其计算残差没有意义，
    因此不涉及。

    返回 (total_loss, parts)；parts['data'] 为平均数据损失，
    parts['step_j'] 为各步损失（last_only 模式下只有最后一步非 None），
    parts['cont'/'mom'/'energy'/'cint'/'eint'/'src_sup'/'src_cons'] 为
    物理/守恒/源项残差（跨纳入损失的步取平均；未启用对应约束时为 None）。
    """
    if pushforward_mode not in ('detach_all', 'last_only'):
        raise ValueError("pushforward_mode 必须是 'detach_all' 或 'last_only'，"
                         f"收到 {pushforward_mode!r}")
    integrator = (get_integrator(integrator) if integrator is not None
                  else get_integrator('euler'))
    graph = transformer(graph).to(device)

    node_type = graph.x[:, 0]
    # 原始物理单位状态（graph.x 会被 update_node_attr 覆盖，先留副本）
    v_cur = graph.x[:, 1:3].clone()
    T_cur = graph.x[:, 3:4].clone()
    p_cur = graph.x[:, 4:5].clone()
    time_vec = graph.x[:, 5:6].clone()
    nt_col = graph.x[:, 0:1].clone()

    future = getattr(graph, 'future', None)
    if future is None:
        raise RuntimeError('多步展开训练需要 graph.future，'
                           '请用 Kiln(..., rollout_k=k) 构造数据集')
    future = future.reshape(k, -1, 3)
    boundary = (node_type == 1)
    mask = torch.logical_or(node_type == NodeType.NORMAL,
                            node_type == NodeType.OUTFLOW)

    if weights is None:
        weights = [1.0] * k

    phys_active = (phys is not None and phys.enabled
                   and _normalizer_ready(model._output_normalizer)
                   and phys.weight_scale(epoch) > 0.0)
    cons_active = (cons is not None and cons.enabled
                   and _normalizer_ready(model._output_normalizer)
                   and cons.weight_scale(epoch) > 0.0)
    src_active = (src is not None and src.enabled
                  and _normalizer_ready(model._output_normalizer)
                  and src.weight_scale(epoch) > 0.0)
    phys_acc = {'cont': [], 'mom': [], 'energy': [], 'cint': [], 'eint': [],
               'src_sup': [], 'src_cons': []}

    parts = {'data': None}
    total = None
    prev_delta = None

    for j in range(k):
        is_last = (j == k - 1)
        # last_only 模式下，前 k-1 步只做无梯度前向把模型推到它自己会遇到
        # 的噪声状态（Brandstetter et al. pushforward trick），只有最后
        # 一步纳入梯度与损失。
        step_no_grad = (pushforward_mode == 'last_only') and (not is_last)
        step_ctx = torch.no_grad() if step_no_grad else contextlib.nullcontext()

        with step_ctx:
            noise = get_velocity_noise(graph, noise_std=noise_std, device=device)
            v_in = v_cur + noise
            node_attr = model.update_node_attr(v_in, T_cur, nt_col)
            g = graph.clone()
            g.x = node_attr
            pred = model.model(g)                             # 归一化增量 (N,3)

            # 反归一化 → 物理增量 → 实际施加（与推理完全同口径）
            delta_phys = model._output_normalizer.inverse(pred)
            if integrator.name == 'ab2' and prev_delta is not None:
                delta_app = integrator.advance(delta_phys, prev_delta)
            else:
                delta_app = delta_phys
            prev_delta = delta_app.detach()

            v_next = v_cur + delta_app[:, 0:2]
            T_next = T_cur + delta_app[:, 2:3]

            # 边界节点强制真值
            v_true = future[j][:, 0:2]
            T_true = future[j][:, 2:3]
            v_next = torch.where(boundary.unsqueeze(-1), v_true, v_next)
            T_next = torch.where(boundary.unsqueeze(-1), T_true, T_next)

        if step_no_grad:
            # 纯前向步：不算损失，只把 detach 后的状态写回，进入下一步
            parts['step_%d' % j] = None
            v_cur, T_cur = v_next.detach(), T_next.detach()
            continue

        # 损失：预测增量 vs 真值增量，在归一化空间算（与单步口径一致）
        target_delta = torch.cat([v_true - v_in, T_true - T_cur], dim=1)
        target_norm = model._output_normalizer(target_delta, False)
        step_loss = torch.mean(((pred - target_norm) ** 2)[mask]) * weights[j]

        # 本步若启用了物理/守恒/源项约束，与 compute_loss 走完全同一套残差
        # 函数：delta_app 是本步实际施加到状态上的增量（与 pred_phys_eff
        # 同口径），v_cur/T_cur 是本步更新前的状态，p_cur 是初始帧压力
        # （本代码库里压力不随 rollout 演化，与单步训练同一假设）。
        if phys_active:
            loss_phys, raw, _ = phys(delta_app, v_cur, p_cur, T_cur,
                                     graph, mask, epoch=epoch)
            step_loss = step_loss + loss_phys
            for kk, vv in raw.items():
                phys_acc[kk].append(float(vv.detach().cpu()))
        if cons_active:
            loss_cons, raw_c, _ = cons(delta_app, v_cur, T_cur,
                                       graph, mask, epoch=epoch)
            step_loss = step_loss + loss_cons
            for kk, vv in raw_c.items():
                phys_acc[kk].append(float(vv.detach().cpu()))
        if src_active:
            loss_src, raw_s, _ = src(delta_app, v_cur, T_cur,
                                     graph, mask, epoch=epoch)
            step_loss = step_loss + loss_src
            for kk, vv in raw_s.items():
                phys_acc['src_' + kk].append(float(vv.detach().cpu()))

        parts['step_%d' % j] = float(step_loss.detach().cpu())
        total = step_loss if total is None else total + step_loss

        # 写回，进入下一步：detach 切断跨步梯度，这是本次修正的核心——
        # 'detach_all' 下每步都在这里切断；'last_only' 下只有最后一步会
        # 走到这里（不会再有下一步），detach 只是防御性的，无实际作用。
        v_cur, T_cur = v_next.detach(), T_next.detach()

    denom = weights[-1] if pushforward_mode == 'last_only' else sum(weights)
    total = total / denom
    parts['data'] = float(total.detach().cpu())
    for kk, vals in phys_acc.items():
        parts[kk] = (sum(vals) / len(vals)) if vals else None
    return total, parts


@torch.no_grad()
def evaluate(model, loader, device, noise_std, phys=None, cons=None, src=None,
             epoch=0, integrator=None):
    """在 valid/test 集上评估平均 loss（走 training 分支口径，但不反传、不加噪声）。

    返回 (avg_data_loss, avg_phys_residuals)。
    注意：评估也会触发 physics/conservation/source 的 EMA 更新，因此这里成对
    快照/恢复，保证训练侧的 EMA 归一化基准不被验证集统计污染。
    """
    # 保持 model.train() 让 forward 走 training 分支（返回变化量），
    # no_grad 确保不反传；noise 传全零避免扰动
    was_training = model.training
    model.train()

    ema_snap = phys.snapshot_ema() if (phys is not None and phys.enabled) else None
    cons_snap = cons.snapshot_ema() if (cons is not None and cons.enabled) else None
    src_snap = src.snapshot_ema() if (src is not None and src.enabled) else None

    data_losses = []
    phys_acc = {'cont': [], 'mom': [], 'energy': [], 'cint': [], 'eint': [],
                'src_sup': [], 'src_cons': []}
    for graph in loader:
        total, parts = compute_loss(model, graph, device, noise_std,
                                    training=False, phys=phys, cons=cons,
                                    src=src, epoch=epoch, integrator=integrator)
        data_losses.append(parts['data'])
        for k in phys_acc:
            if parts[k] is not None:
                phys_acc[k].append(parts[k])

    model.train(was_training)
    if ema_snap is not None:
        phys.restore_ema(ema_snap)
    if cons_snap is not None:
        cons.restore_ema(cons_snap)
    if src_snap is not None:
        src.restore_ema(src_snap)

    avg_data = sum(data_losses) / len(data_losses) if data_losses else float('inf')
    avg_phys = {k: (sum(v) / len(v) if v else None) for k, v in phys_acc.items()}
    return avg_data, avg_phys


def main():
    # 项目根目录（脚本 train_kiln_full.py 位于项目根，故 __file__ 的 dirname 即根目录）
    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default=os.path.join(PROJECT_ROOT, 'data', 'datapkls_120'))
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--noise', type=float, default=2e-2)
    ap.add_argument('--patience', type=int, default=30,
                    help='val_loss 连续多少个 epoch 不改善就早停')
    ap.add_argument('--resume', action='store_true', help='从 checkpoint 断点续训')
    ap.add_argument('--ckpt', default=os.path.join(PROJECT_ROOT, 'checkpoint', 'kiln_simulator.pth'),
                    help='checkpoint 保存路径')
    ap.add_argument('--best_ckpt', default=os.path.join(PROJECT_ROOT, 'checkpoint', 'kiln_best.pth'),
                    help='最佳模型保存路径')
    ap.add_argument('--eval_every', type=int, default=2,
                    help='每 N 个 epoch 评估一次 val_loss')
    ap.add_argument('--integrator', choices=['euler', 'ab2'], default='euler',
                    help='时间积分格式。euler=显式欧拉（一阶，原版 MGN 行为，默认）；'
                         'ab2=二阶 Adams-Bashforth（u_{t+1}=u_t+1.5Δu_t−0.5Δu_{t−1}，'
                         '局部截断误差 O(Δt²)→O(Δt³)）。注意 ab2 时训练目标会同步'
                         '改为中心差分 (Δu_t+Δu_{t−1})/2 以保证训练/推理口径自洽。'
                         '见 utils/integrator.py')
    ap.add_argument('--ab2_target', choices=['centered', 'forward'], default='centered',
                    help='AB2 模式下的训练目标口径。centered=中心差分（二阶，与 AB2 '
                         '自洽，推荐）；forward=保持一阶前向差分目标（口径不一致对照，'
                         '用于消融实验隔离「积分器」与「目标口径」两个因素）')
    ap.add_argument('--seed', type=int, default=None,
                    help='全局随机种子（消融实验可复现性；不设则按 torch/numpy 默认）')
    ap.add_argument('--train_rollout_k', type=int, default=1,
                    help='多步展开训练的展开步数 k（pushforward）。'
                         'k=1 为标准单步训练（默认，与历史版本完全一致）；'
                         'k>1 时把模型自身预测写回输入、连续前推 k 步。'
                         '梯度在步间如何流动由 --pushforward_mode 控制。')
    ap.add_argument('--pushforward_mode', choices=['detach_all', 'last_only'],
                    default='detach_all',
                    help='k>1 时的梯度流动方式（2026-11-25 新增，修正此前'
                         '版本梯度跨步穿透的缺陷，见 docs/研究方案_诊断转'
                         '方法_v1.md 第 2 节）。detach_all=每步都计入损失，'
                         '但 detach 后再写回下一步（默认）；last_only=标准 '
                         'Brandstetter et al. (ICLR 2022) pushforward '
                         'trick，前 k-1 步纯无梯度前向，只在最后一步计损失'
                         '与回传梯度。')

    # ---------------- 软物理约束 ----------------
    g = ap.add_argument_group('软物理约束')
    g.add_argument('--physics', action='store_true',
                   help='启用软物理约束（三档用默认权重 cont=1e-3 mom=1e-2 energy=1e-3）')
    g.add_argument('--w_cont', type=float, default=None, help='连续性残差权重（0=关闭）')
    g.add_argument('--w_mom', type=float, default=None, help='动量残差权重（0=关闭）')
    g.add_argument('--w_energy', type=float, default=None, help='能量残差权重（0=关闭）')
    g.add_argument('--phys_warmup', type=int, default=5,
                   help='物理权重从 0 线性升到目标的 epoch 数（防早期训崩）')
    g.add_argument('--phys_norm', choices=['ema', 'none'], default='ema',
                   help='ema=按运行均值归一化（λ 为相对权重，推荐）；none=原始残差')
    g.add_argument('--phys_robust', choices=['huber', 'none', 'trimmed'], default='huber',
                   help='残差归约方式。实测本数据残差被燃烧器喷口区少数节点主导'
                        '（前5%节点贡献98.5%%动量残差），标准 MSE 会让约束失效；'
                        'huber 抑制坏点后残差降低约 120 倍（推荐）。none=标准MSE')
    g.add_argument('--huber_k', type=float, default=3.0,
                   help='Huber 阈值 δ = k × 残差稳健尺度')
    g.add_argument('--trim_ratio', type=float, default=0.05,
                   help='trimmed 模式丢弃的高残差节点比例')
    g.add_argument('--phys_min_degree', type=int, default=2,
                   help='度数低于此值的节点不参与残差（最小二乘欠定）')
    g.add_argument('--dt', type=float, default=0.2, help='时间步长（秒）')
    g.add_argument('--rho', type=float, default=0.35, help='密度 kg/m³（高温烟气）')
    g.add_argument('--nu', type=float, default=1.5e-4, help='运动粘度 m²/s')
    g.add_argument('--alpha', type=float, default=1.4e-4, help='热扩散系数 m²/s')
    g.add_argument('--p_scale', type=float, default=1.0,
                   help='压力单位换算（若 h5 中是 kPa 传 1000）')
    g.add_argument('--phys_log', default=None,
                   help='把每 epoch 的 data/cont/mom/energy/cint/eint 写入 CSV（供论文画曲线）')

    # ---------------- 守恒形式（积分）约束 ----------------
    g.add_argument('--phys_form', choices=['pointwise', 'integral', 'both'],
                   default='pointwise',
                   help='物理约束形式。pointwise=逐点强形式（原方案）；'
                        'integral=控制体积分守恒（推荐，实测真值残差降低39倍）；'
                        'both=两者同时（消融对比用）')
    g.add_argument('--wc_int', type=float, default=None,
                   help='积分连续性权重（0=关闭；phys_form 含 integral 时默认 1e-3）')
    g.add_argument('--we_int', type=float, default=None,
                   help='积分能量权重（0=关闭；默认 0——能量积分残差=缺失源项，'
                        '需配合可学习源项使用，见 docs/创新点文献调研与论文定位.md）')
    g.add_argument('--cp', type=float, default=1100.0, help='比热 J/(kg·K)')
    g.add_argument('--kcond', type=float, default=None,
                   help='导热系数 W/(m·K)，默认 = alpha*rho*cp')

    # ---------------- 可学习源项 ----------------
    g.add_argument('--source_term', action='store_true',
                   help='启用可学习源项（燃烧放热补偿）。源项目标 = 真值积分能量'
                        '残差（决定性实验证实其就是缺失源项的直接测量）')
    g.add_argument('--w_src_sup', type=float, default=1.0,
                   help='源项监督权重：S_θ(真值态) ≈ R_true（教网络"哪里放热、放多少"，推荐 1.0）')
    g.add_argument('--w_src_cons', type=float, default=0.0,
                   help='守恒一致性权重：IntegralEnergy(预测态) ≈ S_θ(预测态)。'
                        '开启后能量守恒约束"压向源项"而非"压向 0"，约束才可闭合。'
                        '建议与 --phys_form integral --we_int 1e-3 之外单独开启，从 0 开始')
    g.add_argument('--src_hidden', type=int, default=64, help='源项 MLP 宽度')
    g.add_argument('--src_depth', type=int, default=3, help='源项 MLP 深度')
    g.add_argument('--src_lr', type=float, default=1e-3,
                   help='源项网络独立学习率（小网络可以用比主干大的 lr）')
    g.add_argument('--src_stats_frames', type=int, default=60,
                   help='预估源项标准化统计量使用的帧数（训练前秒级完成）')
    g.add_argument('--src_pretrain_steps', type=int, default=1500,
                   help='源项网络单独预训练步数（0=关闭）。源项 99.4%% 的方差是空间'
                        '静态结构，单独预训练秒级即可学到，不应跟主干一起慢速学')
    g.add_argument('--src_pretrain_frames', type=int, default=40,
                   help='预训练使用的帧数（帧内全部节点参与）')
    args = ap.parse_args()

    # 复现性：消融实验要求同种子可比
    if args.seed is not None:
        import random
        import numpy as np
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        print(f'随机种子已固定: {args.seed}')

    integrator = get_integrator(args.integrator, target_mode=args.ab2_target)

    # 权重解析：未显式指定时，--physics 打开则用默认值，否则关闭
    def _w(val, default):
        if val is not None:
            return val
        return default if args.physics else 0.0

    # 逐点强形式（pointwise / both 时启用）
    use_pointwise = args.phys_form in ('pointwise', 'both')
    phys = PhysicsResidual(
        dt=args.dt, rho=args.rho, nu=args.nu, alpha=args.alpha,
        w_cont=_w(args.w_cont, 1e-3) if use_pointwise else 0.0,
        w_mom=_w(args.w_mom, 1e-2) if use_pointwise else 0.0,
        w_energy=_w(args.w_energy, 1e-3) if use_pointwise else 0.0,
        warmup_epochs=args.phys_warmup,
        norm_mode=args.phys_norm,
        min_degree=args.phys_min_degree,
        p_scale=args.p_scale,
        robust=args.phys_robust,
        huber_k=args.huber_k,
        trim_ratio=args.trim_ratio,
        device=torch.device('cpu'),   # 残差常量不上 tensor，占位即可
    )

    # 积分守恒形式（integral / both 时启用）
    use_integral = args.phys_form in ('integral', 'both')
    k_cond = args.kcond if args.kcond is not None else args.alpha * args.rho * args.cp
    cons = ConservationResidual(
        dt=args.dt, rho=args.rho, cp=args.cp, k=k_cond,
        wc_int=_w(args.wc_int, 1e-3) if use_integral else 0.0,
        we_int=_w(args.we_int, 0.0) if use_integral else 0.0,
        warmup_epochs=args.phys_warmup,
        norm_mode=args.phys_norm,
        robust=args.phys_robust,
        huber_k=args.huber_k,
        trim_ratio=args.trim_ratio,
        min_degree=args.phys_min_degree,
        device=torch.device('cpu'),
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 可学习源项（--source_term 时启用）：统计量预估 + 构造
    src = None
    if args.source_term:
        src = SourceTerm(dt=args.dt, rho=args.rho, cp=args.cp, k=k_cond,
                         w_sup=args.w_src_sup, w_cons=args.w_src_cons,
                         hidden=args.src_hidden, depth=args.src_depth,
                         warmup_epochs=args.phys_warmup,
                         norm_mode=args.phys_norm,
                         robust=args.phys_robust, huber_k=args.huber_k,
                         min_degree=args.phys_min_degree).to(device)
        # 训练前从数据集预估标准化统计量 + 取出预训练数据（一次计算，秒级）
        print('预估源项统计量（真值积分能量残差）...')
        n_pre = args.src_pretrain_frames if args.src_pretrain_steps > 0 else 0
        stats = precompute_source_stats(args.dataset, split='train',
                                        dt=args.dt, rho=args.rho, cp=args.cp,
                                        k=k_cond,
                                        max_frames=max(args.src_stats_frames, n_pre))
        src.set_stats(stats['in_mean'], stats['in_std'],
                      stats['out_mean'], stats['out_std'])
        print(f'  源项目标量级: mean={stats["out_mean"]:.3e}, std={stats["out_std"]:.3e} (W/m)')
        _S = stats['S']
        print(f'  源项分布: 精确为 0 的节点占 {100.0 * (_S == 0).mean():.1f}%'
              f'（零膨胀 → Huber 尺度用 75% 分位估计，见 utils/source_term.robust_scale）')

        # 源项网络单独预训练（不经过主干，秒级完成；见 SourceTerm.pretrain 文档）
        if args.src_pretrain_steps > 0:
            print(f'源项网络预训练（{args.src_pretrain_steps} 步，{n_pre} 帧）...')
            src.pretrain(stats['feat'][-n_pre:], stats['S'][-n_pre:],
                         steps=args.src_pretrain_steps, lr=args.src_lr,
                         verbose=True,
                         log_every=max(1, args.src_pretrain_steps // 5))

    print(f'device={device}, dataset={args.dataset}, batch={args.batch}, epochs={args.epochs}')
    print(integrator.describe())
    print(phys.describe())
    print(cons.describe())
    if src is not None:
        print(src.describe())
    if phys.enabled:
        print(f'  物理参数: dt={args.dt}s ρ={args.rho}kg/m³ ν={args.nu}m²/s α={args.alpha}m²/s '
              f'p_scale={args.p_scale}')
        print(f'  warmup={args.phys_warmup} epoch, norm={args.phys_norm}, '
              f'min_degree={args.phys_min_degree}')

    simulator = Simulator(message_passing_num=15, node_input_size=12,
                          edge_input_size=3, device=device,
                          model_dir=args.ckpt)
    optimizer = torch.optim.Adam(simulator.parameters(), lr=args.lr)
    # 源项小网络用独立优化器：学习率可以比主干大（收敛快、互不干扰）
    src_opt = (torch.optim.Adam(src.parameters(), lr=args.src_lr)
               if src is not None and src.enabled else None)

    # 确保 checkpoint 目录存在
    os.makedirs(os.path.dirname(args.ckpt), exist_ok=True)
    os.makedirs(os.path.dirname(args.best_ckpt), exist_ok=True)

    start_epoch = 0
    best_val_loss = float('inf')
    patience_counter = 0

    # 断点续训
    if args.resume and os.path.isfile(args.ckpt):
        ckpt = torch.load(args.ckpt, map_location=device)
        simulator.load_state_dict(ckpt['model'])
        # 恢复 normalizer 状态
        for key in ['_output_normalizer', '_node_normalizer']:
            if key in ckpt:
                for para, value in ckpt[key].items():
                    obj = getattr(simulator, key)
                    setattr(obj, para, value)
        if 'optimizer' in ckpt:
            optimizer.load_state_dict(ckpt['optimizer'])
        if 'source_net' in ckpt and src is not None:
            src.net.load_state_dict(ckpt['source_net'])
            src._stats_ready = True
            print('已恢复源项网络权重与统计量')
        start_epoch = ckpt.get('epoch', 0)
        best_val_loss = ckpt.get('best_val_loss', float('inf'))
        # 若续训时的物理配置与保存时不一致，明确提示（best_val_loss 不可跨配置比较）
        prev_phys = ckpt.get('phys_config')
        cur_phys = {'form': args.phys_form,
                    'integrator': args.integrator,
                    'ab2_target': args.ab2_target,
                    'w_cont': phys.w_cont, 'w_mom': phys.w_mom,
                    'w_energy': phys.w_energy,
                    'wc_int': cons.wc_int, 'we_int': cons.we_int,
                    'warmup': phys.warmup_epochs,
                    'norm': phys.norm_mode, 'robust': phys.robust,
                    'src_sup': src.w_sup if src else 0.0,
                    'src_cons': src.w_cons if src else 0.0}
        if prev_phys and prev_phys != cur_phys:
            print(f'⚠ 物理约束配置已变化（原 {prev_phys} → 现 {cur_phys}），'
                  f'best_val_loss 将不可跨配置比较，建议使用新的 --ckpt/--best_ckpt 路径')
        print(f'已从 {args.ckpt} 恢复，从 epoch {start_epoch} 继续，best_val={best_val_loss:.4e}')

    # 数据加载：train 用 max_epochs=1（外层手动控制 epoch 数），每 epoch 重建 loader
    # valid 固定 max_epochs=1
    train_ds = Kiln(dataset_dir=args.dataset, split='train', max_epochs=1,
                    rollout_k=args.train_rollout_k)
    valid_ds = Kiln(dataset_dir=args.dataset, split='valid', max_epochs=1)
    valid_loader = DataLoader(valid_ds, batch_size=args.batch, num_workers=0)

    global transformer
    transformer = T.Compose([T.Cartesian(norm=False), T.Distance(norm=False)])

    # 物理残差日志（可选）
    _LOG_KEYS = ('cont', 'mom', 'energy', 'cint', 'eint', 'src_sup', 'src_cons')
    log_f = None
    log_w = None
    if args.phys_log and (phys.enabled or cons.enabled
                          or (src is not None and src.enabled)):
        os.makedirs(os.path.dirname(os.path.abspath(args.phys_log)), exist_ok=True)
        log_f = open(args.phys_log, 'w', newline='', encoding='utf-8')
        log_w = csv.writer(log_f)
        log_w.writerow(['epoch', 'train_data', 'val_data',
                        *[f'train_{k}' for k in _LOG_KEYS],
                        *[f'val_{k}' for k in _LOG_KEYS],
                        'lambda_scale'])
        print(f'物理残差日志: {args.phys_log}')

    print(f'开始训练，总计 {args.epochs} 个 epoch，patience={args.patience}')
    epoch = start_epoch

    def _fmt_phys(d):
        """格式化物理残差字典为紧凑字符串。"""
        items = [f'{k}={v:.3e}' for k, v in d.items() if v is not None]
        return ('  | ' + ' '.join(items)) if items else ''

    while epoch < args.epochs:
        epoch += 1
        train_loader = DataLoader(train_ds, batch_size=args.batch, num_workers=0)
        train_data_losses = []
        train_phys = {'cont': [], 'mom': [], 'energy': [], 'cint': [], 'eint': [],
                      'src_sup': [], 'src_cons': []}

        for graph in train_loader:
            optimizer.zero_grad()
            if src_opt is not None:
                src_opt.zero_grad()
            if args.train_rollout_k > 1:
                # 多步展开 + 可选物理/守恒/源项约束（2026-12-01 起支持叠加，
                # 见 compute_loss_multistep 文档字符串与
                # docs/研究方案_A7与物理约束结合_v1.md）：约束残差加在
                # 纳入损失的那一步（last_only 时即第 k 步）实际施加的增量上。
                loss, parts = compute_loss_multistep(
                    simulator, graph, device, args.noise, args.train_rollout_k,
                    integrator=integrator, pushforward_mode=args.pushforward_mode,
                    phys=phys, cons=cons, src=src, epoch=epoch)
                for kk in train_phys:
                    parts.setdefault(kk, None)
            else:
                loss, parts = compute_loss(simulator, graph, device, args.noise,
                                           training=True, phys=phys, cons=cons,
                                           src=src, epoch=epoch, integrator=integrator)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(simulator.parameters(), 1.0)
            optimizer.step()
            if src_opt is not None:
                src_opt.step()

            train_data_losses.append(parts['data'])
            for k in train_phys:
                if parts[k] is not None:
                    train_phys[k].append(parts[k])

        avg_train = sum(train_data_losses) / len(train_data_losses) if train_data_losses else float('nan')
        avg_train_phys = {k: (sum(v) / len(v) if v else None) for k, v in train_phys.items()}
        # λ_scale：取所有开启模块中最大的 warmup 调度系数（三者共用同一 warmup 参数，
        # 只开源项时不应显示物理约束的调度值）
        _scales = [phys.weight_scale(epoch), cons.weight_scale(epoch)]
        if src is not None and src.enabled:
            _scales.append(src.weight_scale(epoch))
        lam = max(_scales)
        any_constraint = (phys.enabled or cons.enabled
                          or (src is not None and src.enabled))

        # 评估 val_loss
        if epoch % args.eval_every == 0:
            avg_val, avg_val_phys = evaluate(simulator, valid_loader, device,
                                             args.noise, phys=phys, cons=cons,
                                             src=src, epoch=epoch,
                                             integrator=integrator)
            phys_note = f'  | λ_scale={lam:.2f}' if any_constraint else ''
            print(f'Epoch {epoch:3d}: train_loss={avg_train:.4e}  val_loss={avg_val:.4e}'
                  + _fmt_phys(avg_train_phys) + phys_note)

            if any_constraint:
                val_note = _fmt_phys(avg_val_phys)
                if val_note:
                    print(f'         val 物理残差{val_note}')

            # 保存 best
            if avg_val < best_val_loss:
                best_val_loss = avg_val
                patience_counter = 0
                torch.save({
                    'model': simulator.state_dict(),
                    '_output_normalizer': simulator._output_normalizer.get_variable(),
                    '_node_normalizer': simulator._node_normalizer.get_variable(),
                    'optimizer': optimizer.state_dict(),
                    'epoch': epoch,
                    'best_val_loss': best_val_loss,
                    'phys_config': {'form': args.phys_form,
                                    'integrator': args.integrator,
                                    'ab2_target': args.ab2_target,
                                    'w_cont': phys.w_cont, 'w_mom': phys.w_mom,
                                    'w_energy': phys.w_energy,
                                    'wc_int': cons.wc_int, 'we_int': cons.we_int,
                                    'warmup': phys.warmup_epochs,
                                    'norm': phys.norm_mode,
                                    'robust': phys.robust,
                                    'src_sup': src.w_sup if src else 0.0,
                                    'src_cons': src.w_cons if src else 0.0},
                    **({'source_net': src.net.state_dict()} if src is not None else {}),
                }, args.best_ckpt)
                print(f'  ✅ 新最佳模型已保存 (val_loss={best_val_loss:.4e})')
            else:
                patience_counter += 1
                print(f'  val_loss 未改善 ({patience_counter}/{args.patience})')

            # 早停
            if patience_counter >= args.patience:
                print(f'早停触发：连续 {args.patience} epoch val_loss 未改善')
                break

            # 定期保存断点（每 eval_every*10 epoch 存一次，防止中断丢失）
            if epoch % (args.eval_every * 10) == 0:
                torch.save({
                    'model': simulator.state_dict(),
                    '_output_normalizer': simulator._output_normalizer.get_variable(),
                    '_node_normalizer': simulator._node_normalizer.get_variable(),
                    'optimizer': optimizer.state_dict(),
                    'epoch': epoch,
                    'best_val_loss': best_val_loss,
                    'phys_config': {'form': args.phys_form,
                                    'integrator': args.integrator,
                                    'ab2_target': args.ab2_target,
                                    'w_cont': phys.w_cont, 'w_mom': phys.w_mom,
                                    'w_energy': phys.w_energy,
                                    'wc_int': cons.wc_int, 'we_int': cons.we_int,
                                    'warmup': phys.warmup_epochs,
                                    'norm': phys.norm_mode,
                                    'robust': phys.robust,
                                    'src_sup': src.w_sup if src else 0.0,
                                    'src_cons': src.w_cons if src else 0.0},
                    **({'source_net': src.net.state_dict()} if src is not None else {}),
                }, args.ckpt)
                print(f'  💾 断点已保存到 {args.ckpt}')

            # 写物理残差日志
            if log_w is not None:
                log_w.writerow([epoch, f'{avg_train:.6e}', f'{avg_val:.6e}',
                                *[('' if avg_train_phys[k] is None else f'{avg_train_phys[k]:.6e}')
                                  for k in _LOG_KEYS],
                                *[('' if avg_val_phys[k] is None else f'{avg_val_phys[k]:.6e}')
                                  for k in _LOG_KEYS],
                                f'{lam:.4f}'])
                log_f.flush()
        else:
            print(f'Epoch {epoch:3d}: train_loss={avg_train:.4e}' + _fmt_phys(avg_train_phys))

    if log_f is not None:
        log_f.close()

    print(f'\n训练结束。最佳 val_loss = {best_val_loss:.4e}')
    print(f'最佳模型保存在: {args.best_ckpt}')
    if phys.enabled:
        print(f'逐点残差均值（末尾 EMA）: {phys.ema_state()}')
    if cons.enabled:
        print(f'守恒残差均值（末尾 EMA）: {cons.ema_state()}')
    if src is not None and src.enabled:
        print(f'源项损失均值（末尾 EMA）: {src.ema_state()}')


if __name__ == '__main__':
    main()
