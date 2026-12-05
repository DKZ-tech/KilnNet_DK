#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
test_integrator.py —— 时间积分格式（euler / AB2）正确性测试
==============================================================
不需要 GPU、不需要数据集，秒级跑完。

测试1  欧拉：advance/training_target 均为恒等映射
测试2  AB2 推进系数：(1.5, −0.5)，首步无历史退化为欧拉
测试3  AB2 训练目标：中心差分 (Δ_t + Δ_{t−1})/2；无历史时退化为 Δ_t
测试4  **训练/推理自洽性（核心）**：
       若网络完美输出中心差分 d_t = Δt·f(t)，则 AB2 推进对 u = t² 精确复现 Δ_t
测试5  **二阶精度数值验证**：在 u = sin(t) 上，
       AB2(euler) 的整体误差随 Δt 的收敛阶 —— 欧拉 1 阶、AB2+中心差分 2 阶
测试6  稳态不变性：Δ_t ≡ c 时两种格式结果相同（不引入稳态漂移）
测试7  与线性归一化可交换（系数和 = 1 的推论，保证实现里能在归一化空间组合）
测试8  参数校验与工厂函数
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.integrator import (AB2_A, AB2_B, AB2_TGT_A, AB2_TGT_B,
                              Integrator, effective_coeffs,
                              get_integrator)  # noqa: E402

PASS, FAIL = [], []


def check(name, ok, detail=''):
    (PASS if ok else FAIL).append(name)
    print(f'  [{"PASS" if ok else "FAIL"}] {name}' + (f'  {detail}' if detail else ''))


# ---------------------------------------------------------------------
# 数值实验：用「已知解析解」检验积分格式的收敛阶
#
# 标准做法（与数值分析教材一致）：把网络的输出 d_t 视为 Δt·f(t_t) 的估计，
# 用解析导数喂进去，误差就完全来自积分格式本身。
#   · euler         : u_{t+1} = u_t + d_t                    → 一阶 O(Δt)
#   · ab2           : u_{t+1} = u_t + 1.5d_t − 0.5d_{t−1}    → 二阶 O(Δt²)
# 多步法启动：前两步用精确值（标准 startup），不把启动误差算进格式误差。
# ---------------------------------------------------------------------
def integrate_with_analytic_derivative(scheme, dt, n_steps, f_exact, u_exact):
    """完美导数估计 d_t = Δt·f(t_t) 下，各格式的积分误差（末步相对误差）。"""
    t = np.arange(n_steps + 1) * dt
    u_true = u_exact(t)
    d = dt * f_exact(t)                       # 网络"完美"输出（导数 × 步长）

    I = get_integrator(scheme.split(':')[0],
                       target_mode=('forward' if 'forward' in scheme else 'centered'))

    u = np.zeros(n_steps + 1)
    u[0], u[1] = u_true[0], u_true[1]         # 多步法标准启动
    for k in range(1, n_steps):
        u[k + 1] = u[k] + I.advance(d[k], d[k - 1])
    return abs(u[n_steps] - u_true[n_steps]) / max(abs(u_true[n_steps]), 1e-12)


def sampled_scheme_error(scheme, dt, n_steps, u_exact, lag=0.0):
    """只用相邻帧差分（真实 MGN 的处境），并可选注入「相位滞后」型模型误差。

    lag : 模型误差模型——网络输出对应的是 lag·Δt 之前时刻的差分
          （自回归学习型仿真器最常见的系统性误差就是相位滞后/数值耗散）
    """
    t = np.arange(n_steps + 2) * dt
    u_lag = lambda tt: u_exact(tt - lag * dt)
    fwd = np.diff(u_lag(t))                    # 滞后口径的前向差分 Δ_k
    I = get_integrator(scheme.split(':')[0],
                       target_mode=('forward' if 'forward' in scheme else 'centered'))
    d = np.empty_like(fwd)                     # 网络输出 = 训练目标（完美拟合该目标）
    d[0] = fwd[0]
    for k in range(1, len(fwd)):
        d[k] = I.training_target(fwd[k], fwd[k - 1])

    u = np.zeros(n_steps + 1)
    u[0], u[1] = u_exact(t[0]), u_exact(t[1])  # 多步法标准启动
    for k in range(1, n_steps):
        u[k + 1] = u[k] + I.advance(d[k], d[k - 1])
    return abs(u[n_steps] - u_exact(t[n_steps])) / max(abs(u_exact(t[n_steps])), 1e-12)


def convergence_order(scheme, t_end=2.0, n_steps_list=(20, 40, 80, 160),
                      mode='analytic', lag=0.0):
    """用两套步长的误差比估计收敛阶：ord ≈ log2(e(dt) / e(dt/2))。"""
    u_exact = lambda tt: np.sin(1.7 * tt)
    f_exact = lambda tt: 1.7 * np.cos(1.7 * tt)
    if mode == 'analytic':
        errs = [integrate_with_analytic_derivative(scheme, t_end / n, n,
                                                   f_exact, u_exact)
                for n in n_steps_list]
    else:
        errs = [sampled_scheme_error(scheme, t_end / n, n, u_exact, lag=lag)
                for n in n_steps_list]
    order = float(np.log2(errs[-2] / errs[-1])) if errs[-1] > 0 else float('inf')
    return errs, order


def main():
    print('=' * 70)
    print('时间积分格式测试（euler / AB2）')
    print('=' * 70)

    dev = torch.device('cpu')

    # ---------- 测试1: 欧拉恒等 ----------
    print('测试1: 欧拉格式（应为恒等映射）')
    Ie = get_integrator('euler')
    x = torch.randn(10, 3, device=dev)
    y = torch.randn(10, 3, device=dev)
    check('advance 为恒等映射',
          torch.allclose(Ie.advance(x, y), x), '')
    check('training_target 为恒等映射',
          torch.allclose(Ie.training_target(x, y), x), '')
    check('order=1, 不需要历史', Ie.order == 1 and not Ie.requires_history, '')

    # ---------- 测试2: AB2 推进系数 ----------
    print('测试2: AB2 推进系数 (1.5, −0.5)')
    Ia = get_integrator('ab2')
    d_now = torch.tensor([[2.0, 4.0]])
    d_prev = torch.tensor([[1.0, 2.0]])
    expect = 1.5 * d_now + (-0.5) * d_prev
    check('advance 系数正确', torch.allclose(Ia.advance(d_now, d_prev), expect),
          f'1.5*{d_now.tolist()} − 0.5*{d_prev.tolist()} = {Ia.advance(d_now, d_prev).tolist()}')
    check('首步无历史退化为欧拉',
          torch.allclose(Ia.advance(d_now, None), d_now), '')
    check('order=2, 需要历史', Ia.order == 2 and Ia.requires_history, '')

    # ---------- 测试3: AB2 训练目标（中心差分）----------
    print('测试3: AB2 训练目标 = 中心差分 (Δ_t + Δ_{t−1})/2')
    t_now = torch.tensor([[3.0, 6.0]])
    t_prev = torch.tensor([[1.0, 2.0]])
    exp_t = 0.5 * t_now + 0.5 * t_prev
    check('training_target = 0.5Δ_t + 0.5Δ_{t−1}',
          torch.allclose(Ia.training_target(t_now, t_prev), exp_t),
          f'期望 {exp_t.tolist()} vs 实际 {Ia.training_target(t_now, t_prev).tolist()}')
    check('无历史时退化为 Δ_t（不喂脏标签）',
          torch.allclose(Ia.training_target(t_now, None), t_now), '')
    check('forward 口径下目标保持前向差分',
          torch.allclose(get_integrator('ab2', target_mode='forward')
                         .training_target(t_now, t_prev), t_now), '')

    # ---------- 测试4: 训练/推理自洽性（核心）----------
    # 网络只能看到相邻帧差分。用「采样得到的中心差分」当网络输出，
    # AB2 推进应对 u = t² 精确复现（多步法用标准 2 步启动，避免把启动误差
    # 混进格式本身的性质里）。
    print('测试4: 训练/推理自洽性（采样中心差分 + AB2 对 u = t² 应精确）')
    dt = 0.2
    t = np.arange(0, 30) * dt
    u = t ** 2
    fwd = np.diff(u)                                  # 前向差分 Δ_t（长度 29）
    d_cen = np.concatenate([[fwd[0]], 0.5 * (u[2:] - u[:-2])])   # k>=1 为中心差分

    u_hat = np.zeros_like(u)
    u_hat[0], u_hat[1], u_hat[2] = u[0], u[1], u[2]   # 多步法标准启动
    for k in range(2, len(u) - 1):
        u_hat[k + 1] = u_hat[k] + AB2_A * d_cen[k] + AB2_B * d_cen[k - 1]
    err = np.abs(u_hat - u).max()
    check('AB2 递推对 u=t² 精确（误差 ~ 机器精度）', err < 1e-9,
          f'max|u_hat−u| = {err:.3e}')

    # 启动项的影响：首帧无历史，训练时退化为中心差分→前向差分（一阶估计），
    # 只引入一次 O(Δt²) 的偏移，**不随步数增长** —— 这是多步法的标准启动行为。
    u_hat1 = np.zeros_like(u)
    u_hat1[0], u_hat1[1] = u[0], u[1]
    for k in range(1, len(u) - 1):
        u_hat1[k + 1] = u_hat1[k] + AB2_A * d_cen[k] + AB2_B * d_cen[k - 1]
    e1 = np.abs(u_hat1 - u)
    check('启动误差为常数偏移、不随步数增长',
          e1[2] > 0 and abs(e1[-1] - e1[2]) < 1e-9 and e1[-1] < 1e-8 + e1[2],
          f'第2步误差 {e1[2]:.3e} → 末步误差 {e1[-1]:.3e}（不增长）')

    # 反例：口径不一致（网络仍输出前向差分，却用 AB2 推进）→ 应产生明显偏差
    u_hat2 = np.zeros_like(u)
    u_hat2[0], u_hat2[1], u_hat2[2] = u[0], u[1], u[2]
    for k in range(2, len(u) - 1):
        u_hat2[k + 1] = u_hat2[k] + AB2_A * fwd[k] + AB2_B * fwd[k - 1]
    err2 = np.abs(u_hat2 - u).max()
    check('口径不一致会引入明显偏差（验证自洽性设计的必要性）', err2 > 10 * max(err1 := err, 1e-12),
          f'前向差分+AB2 的 max|误差| = {err2:.3e}（比自洽口径大 '
          f'{err2 / max(err1, 1e-12):.1e} 倍）')

    # 顺带验证：中心差分确实是 Δt·f 的二阶精度估计（口径正确性）
    d_true = dt * 2.0 * t[1:-1]                       # u=t² 时 Δt·f = 2t·Δt
    rel = np.abs(d_cen[1:] - d_true).max() / max(np.abs(d_true).max(), 1e-12)
    check('中心差分 = Δt·f 的二阶精度估计（u=t² 应精确）', rel < 1e-12,
          f'相对偏差 = {rel:.2e}')

    # ---------- 测试5: 收敛阶数值验证 ----------
    print('测试5: 收敛阶验证（u = sin(1.7t)，解析导数口径）')
    errs_e, ord_e = convergence_order('euler')
    errs_a, ord_a = convergence_order('ab2:centered')
    check('欧拉为一阶（实测阶数 ≈ 1）', 0.8 < ord_e < 1.3,
          f'误差 {["%.2e" % e for e in errs_e]} → 阶 {ord_e:.2f}')
    check('AB2 为二阶（实测阶数 ≈ 2）', 1.7 < ord_a < 2.4,
          f'误差 {["%.2e" % e for e in errs_a]} → 阶 {ord_a:.2f}')
    check('细步长下 AB2 误差小于欧拉（积分器本身的性质）', errs_a[-1] < errs_e[-1],
          f'AB2={errs_a[-1]:.3e} vs euler={errs_e[-1]:.3e}'
          f'（小 {errs_e[-1] / max(errs_a[-1], 1e-30):.1f} 倍）')

    # ---------- 测试5b: 诚实的适用边界（结论固化，防止论文过度声称）----------
    # ⚠ 关键认识：MGN 网络输出的是**单步流映射**（下一帧增量）而非时间导数。
    #   在「完美模型」极限下，欧拉口径（前向差分目标 + 欧拉推进）是**精确**的，
    #   AB2 反而引入 O(Δt²) 截断误差。因此 AB2 的收益只能来自「不完美模型」
    #   的误差结构，必须由消融实验判定（run_ablation.py 的 A5），不能预设结论。
    print('测试5b: 适用边界（诚实结论，防止过度声称）')
    e0, _ = convergence_order('euler', mode='sampled', lag=0.0)
    a0, _ = convergence_order('ab2:centered', mode='sampled', lag=0.0)
    check('完美流映射下欧拉精确（AB2 有截断误差）',
          e0[-1] < 1e-12 and a0[-1] > 0,
          f'理想模型误差: euler={e0[-1]:.2e}, ab2={a0[-1]:.2e}')

    lag = 0.5
    el, _ = convergence_order('euler', mode='sampled', lag=lag)
    al, _ = convergence_order('ab2:centered', mode='sampled', lag=lag)
    ratio = al[-1] / max(el[-1], 1e-30)
    check('相位滞后误差下 AB2 与欧拉同量级（仅边际改善，不是数量级胜利）',
          0.5 < ratio < 1.5,
          f'lag={lag}Δt: euler={el[-1]:.3e}, ab2={al[-1]:.3e}（比值 {ratio:.3f}）')

    # 口径不一致（forward + AB2）才是有害的：既非流映射也不是导数 → 明显更差
    a_fw, _ = convergence_order('ab2:forward', mode='sampled', lag=0.0)
    check('口径不一致（forward 目标 + AB2 推进）显著更差',
          a_fw[-1] > 10 * a0[-1],
          f'forward+AB2={a_fw[-1]:.2e} vs centered+AB2={a0[-1]:.2e}')

    # ---------- 测试6: 稳态不变性 ----------
    print('测试6: 稳态场下两种格式结果相同（不引入稳态漂移）')
    c = torch.tensor([[1.3, -0.7, 5.0]])
    check('Δ_t = Δ_{t−1} 时 advance 相同',
          torch.allclose(Ie.advance(c, c), Ia.advance(c, c)),
          f'euler={Ie.advance(c, c).tolist()} vs ab2={Ia.advance(c, c).tolist()}')

    # ---------- 测试7: 与线性归一化可交换 ----------
    print('测试7: 与线性归一化可交换（系数和 = 1 的推论）')
    mean = torch.tensor([0.7, -1.2, 3.0])
    std = torch.tensor([2.0, 0.5, 1.5])
    norm = lambda z: (z - mean) / std
    a, b = torch.tensor([[2.0, 4.0, 6.0]]), torch.tensor([[1.0, 1.5, 3.0]])
    lhs = Ia.advance(norm(a), norm(b))                  # 先归一化再组合
    rhs = norm(Ia.advance(a, b))                        # 先组合再归一化
    check('先归一化再组合 == 先组合再归一化（advance）',
          torch.allclose(lhs, rhs, atol=1e-5),
          f'max|diff|={(lhs - rhs).abs().max():.2e}')
    lhs_t = Ia.training_target(norm(a), norm(b))
    rhs_t = norm(Ia.training_target(a, b))
    check('训练目标同样可交换',
          torch.allclose(lhs_t, rhs_t, atol=1e-5),
          f'max|diff|={(lhs_t - rhs_t).abs().max():.2e}')

    # ---------- 测试8: 系数与参数校验 ----------
    print('测试8: 系数定义与参数校验')
    (pa, pb), (ta, tb) = effective_coeffs('ab2')
    check('推进系数和 = 1（一致性条件）', abs(pa + pb - 1.0) < 1e-12,
          f'{pa} + {pb} = {pa + pb}')
    check('目标系数和 = 1（一致性条件）', abs(ta + tb - 1.0) < 1e-12,
          f'{ta} + {tb} = {ta + tb}')
    check('AB2 常量定义与类实现一致',
          abs(AB2_A - 1.5) < 1e-12 and abs(AB2_B + 0.5) < 1e-12
          and abs(AB2_TGT_A - 0.5) < 1e-12 and abs(AB2_TGT_B - 0.5) < 1e-12, '')
    try:
        Integrator('rk4')
        bad = False
    except ValueError:
        bad = True
    check('非法积分器名报错', bad, "Integrator('rk4') → ValueError")
    check('工厂函数透传实例', get_integrator(Ia) is Ia, '')
    print(f'  · {Ie.describe()}')
    print(f'  · {Ia.describe()}')

    # ---------- 汇总 ----------
    print('\n' + '=' * 70)
    print(f'结果: {len(PASS)} 项通过, {len(FAIL)} 项失败')
    if FAIL:
        print('失败项: ' + ', '.join(FAIL))
        sys.exit(1)
    print('全部通过 —— 时间积分模块可用')
    print('=' * 70)


if __name__ == '__main__':
    main()
