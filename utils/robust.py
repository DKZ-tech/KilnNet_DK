#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
robust.py —— 残差稳健尺度估计（physics / conservation / source_term 共用）
============================================================================
为什么需要单独一个模块：

三个物理约束模块都用 Huber 归约抑制「数值坏点」，而 Huber 的阈值 δ 需要
按残差的**稳健尺度** σ 自适应设定。最常用的估计是
        δ ≈ 1.4826 · median(|r|)          （正态一致估计）
但这个估计在本项目的数据上会**彻底失效**：

⚠ 实测坑（2026-10-11，源项模块最先暴露，2026-10-12 推广修复）：
  本项目残差存在**零膨胀**——相当大比例的节点残差**精确等于 0**
  （数学原因：对偶控制体内的线性场净通量恒为 0；离散上表现为精确 0）。
  实测源项目标有 51.7% 的节点残差 == 0，于是 median(|r|) = 0，
  若再乘 1.4826 并 clamp_min(1e-8)，δ 会退化到 1e-8 ——
  所有残差都落在 Huber 的线性区，损失尺度错 11 个数量级、梯度几乎消失。
  症状：约束项日志长期不动（源项监督损失 3 个 epoch 只降 0.5%）。

对策（本模块统一实现）：
  1. median(|r|) > 0 → 用 1.4826·median（标准做法，抗坏点）
  2. median == 0  → 回退 **75% 分位**（正态一致估计 σ ≈ q75 / 0.6745），
     分位数对零膨胀稳健（只要不足 25% 的样本为 0 就有意义）
  3. 仍为 0      → 用 mean(|r|)·1.4826 兜底
  4. 最后 clamp_min(1e-8) 保证数值安全（全零残差本身就无需约束）

对外接口：
    robust_scale(r) -> float            # 稳健尺度 σ
    huber_delta(r, k=3.0) -> float      # δ = k·σ（Huber 阈值）
    huber_loss(r, delta) -> Tensor      # Huber 归约（供模块间复用）
"""

import torch

# 数值下限：全零残差的场景下 δ 无意义，取一个极小数避免除零/NaN
_EPS = 1e-8

# 正态分布下 中位数(|x|) = 0.6745σ，故 σ ≈ median(|x|)/0.6745 = 1.4826·median(|x|)
_MEDIAN_TO_SIGMA = 1.4826
# 正态分布下 75% 分位(|x|) = 0.6745σ → σ ≈ q75/0.6745
_Q75_TO_SIGMA = 0.6745


def zero_inflated_fraction(r):
    """残差中「精确为 0」的比例（诊断用，判断是否触发零膨胀回退）。"""
    a = r.detach().reshape(-1)
    return float((a == 0).float().mean())


def robust_scale(r, eps=_EPS):
    """残差的稳健尺度估计 σ（对「零膨胀 + 重尾」目标不能用中位数）。

    r : Tensor，任意形状，会被展平处理
    返回 float（Python 标量，可直接喂给 torch.where 的阈值）

    估计口径（按优先级）：
      ① median(|r|) > 0        → 1.4826 · median(|r|)
      ② q75(|r|)  > 0          → q75 / 0.6745        ← 零膨胀时的正确回退
      ③ 兜底                    → 1.4826 · mean(|r|)
      ④ clamp_min(eps)
    """
    a = r.detach().abs().reshape(-1)
    if a.numel() == 0:
        return eps

    med = float(a.median())
    if med > 0.0:
        return max(med * _MEDIAN_TO_SIGMA, eps)

    # ---- 零膨胀回退：中位数为 0 时用 75% 分位 ----
    try:
        q75 = float(torch.quantile(a, 0.75))
    except Exception:                       # 极老版本 torch 无 quantile
        q75 = float(a.max())
    if q75 > 0.0:
        return max(q75 / _Q75_TO_SIGMA, eps)

    return max(float(a.mean()) * _MEDIAN_TO_SIGMA, eps)


def huber_delta(r, k=3.0, eps=_EPS):
    """Huber 阈值 δ = k · σ（k=3 表示 3σ 之外转线性，抑制坏点）。"""
    return max(float(k) * robust_scale(r, eps=eps), eps)


def huber_loss(r, delta):
    """Huber 归约（返回标量标量损失，可直接 .backward()）。

    |r| <= δ → r²（与 MSE 一致，保留梯度）
    |r| >  δ → 2δ|r| − δ²（线性，梯度有界，坏点不再主导）
    """
    a = r.abs()
    return torch.where(a <= delta, r ** 2, 2.0 * delta * a - delta ** 2).mean()


def trimmed_loss(r, ratio):
    """截尾归约：丢弃 |r| 最大的 ratio 比例节点后再算 MSE。

    ratio 需在 (0, 0.5) 内，否则退化为标准 MSE。
    """
    flat = r.reshape(-1)
    if not (0.0 < ratio < 0.5):
        return (flat ** 2).mean()
    k = int(flat.numel() * ratio)
    if 0 < k < flat.numel():
        thresh = torch.topk(flat.detach().abs(), k, largest=True).values.min()
        keep = flat.detach().abs() < thresh
        if keep.any():
            return (flat[keep] ** 2).mean()
    return (flat ** 2).mean()
