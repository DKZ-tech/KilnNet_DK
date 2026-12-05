#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
utils/integrator.py —— 时间积分格式（显式欧拉 / 二阶 Adams-Bashforth）
============================================================================
【问题的来源】

MeshGraphNets 学的是**单步流映射**（flow map）：网络看当前状态 u_t，输出增量
    Δu_t = u_{t+1} − u_t
rollout 时按某个时间格式把增量累加到状态上。原版 MGN 用最朴素的显式欧拉：

    u_{t+1} = u_t + Δu_t^pred                             （一阶格式，O(Δt²)）

网络输出 Δu 的真值来自**一阶前向差分**，这等价于把 Δu 当作 Δt·f(t) 的一阶估计：

    Δu_t = Δt·f(t) + (Δt²/2)·u'' + O(Δt³)

即网络学到的导数估计**带 O(Δt) 偏差**。单步看无所谓（差分与真值自洽），
但长时程 rollout 时这个偏差会随步数持续累积。

本模块提供**二阶 Adams-Bashforth（AB2）**：

    u_{t+1} = u_t + 1.5·Δu_t − 0.5·Δu_{t−1}                （二阶格式，O(Δt³)）

它用前两步的导数信息做线性外推，把局部截断误差从 O(Δt²) 降到 O(Δt³)，
**不增加模型参数、不增加单步推理成本**（只多缓存一步历史增量）。

【关键设计：训练目标必须与推理积分器自洽】

如果只在 rollout 换 AB2、训练仍用「一阶前向差分」目标，就出现**口径不一致**：
AB2 这个公式的数学前提是「网络输出 ≈ Δt·f(t)（导数 × 步长）」，
而前向差分 Δu_t = Δt·f + (Δt²/2)u'' 带着 O(Δt²) 的系统偏差，
两者拼在一起时偏差不会被抵消，反而可能被放大。

因此 AB2 模式下训练目标改为**中心差分**（二阶精度的导数估计）：

    d_t = (Δu_t + Δu_{t−1}) / 2 = (u_{t+1} − u_{t−1}) / 2 = Δt·f(t) + O(Δt³)

即网络学「t 时刻的中心差分导数」，推理时用 AB2 积分。两者都是二阶，
合起来的复合算子在 u 局部二次变化时**精确**（见 test_integrator.py 的数值验证）：
对 u = t²，d_t = Δt·f(t) 无误差，AB2 推进恰好复现 Δu_t。

【实现要点：与归一化可交换】

两个格式的系数之和恒为 1（一阶/二阶一致性条件）：
    推进 1.5 + (−0.5) = 1     目标 0.5 + 0.5 = 1
因此线性组合与**逐维线性归一化**可交换，因为归一化是 norm(x) = (x − m)/s：

    norm(a·x₁ + b·x₂) = a·norm(x₁) + b·norm(x₂) + (a+b−1)·m/s = a·norm(x₁) + b·norm(x₂)

于是实现**直接在归一化空间做线性组合**即可，无需反归一化，简单且无精度损失。
另一个直接推论：**稳态场（Δu_t = Δu_{t−1}）下 AB2 与欧拉给出相同结果**
（1.5c − 0.5c = c），即 AB2 不会在稳态引入漂移。

【诚实的适用边界（论文里必须写清楚，勿过度声称）】

⚠ 最重要的认识：MGN 网络输出的是**单步流映射**（下一帧增量），不是时间导数。
因此在「完美模型」极限下，欧拉口径（前向差分目标 + 欧拉推进）本身就是**精确**的，
而 AB2 反而引入 O(Δt²) 的截断误差。AB2 的收益**只可能**来自真实模型的误差结构。

已做的数值探查（test_integrator.py 测试5b 固化了这些结论）：
  · 完美流映射：     euler 误差 = 0（机器精度），ab2 = 1.0e-04  → AB2 更差
  · 相位滞后 0.5Δt： euler = 8.183e-2，ab2 = 8.173e-2         → 仅改善 0.1%
  · 口径不一致（forward 目标 + AB2 推进）：8.19e-2            → 显著更差（必须避免）
也就是说：**AB2 在理论上是一个正确但收益边际的设计**，其是否改善长时程精度
必须由真实数据上的消融实验判定（见 run_ablation.py 的 A6 档）。
论文中应把 A6 作为「时间离散格式的消融/探索」呈现并如实报告结果——
负结果同样是可发表的贡献（说明时间积分阶数不是本问题的瓶颈）。

本模块的价值在于：把两条口径都实现**正确、可切换、可验证**，
避免「随便套个高阶积分器」导致的口径不一致（那会让精度显著变差）。

【用法】
    from utils.integrator import get_integrator
    I = get_integrator('ab2')                       # 或 Integrator('euler')
    target_eff = I.training_target(target_norm, prev_delta_norm)   # 训练目标
    delta_applied = I.advance(delta_now, delta_prev)               # 实际施加增量
"""

# AB2 推进系数：u_{t+1} = u_t + A·Δ_t + B·Δ_{t−1}
AB2_A = 1.5
AB2_B = -0.5
# AB2 训练目标系数：d_t = A·Δ_t + B·Δ_{t−1}（中心差分，二阶精度的 Δt·f 估计）
AB2_TGT_A = 0.5
AB2_TGT_B = 0.5

# --ab2_target 可选口径
TARGET_CENTERED = 'centered'   # 与 AB2 自洽（推荐）
TARGET_FORWARD = 'forward'     # 保持一阶前向差分目标（用于消融"口径不一致"的影响）


class Integrator(object):
    """时间积分格式。所有方法对张量形状不敏感（(N,C) 或标量均可）。

    系数之和恒为 1（一致性条件），因此
      · 与线性归一化可交换（可直接在归一化空间组合）
      · 稳态场下与欧拉给出相同结果（不引入稳态漂移）
    """

    def __init__(self, name='euler', target_mode=TARGET_CENTERED):
        name = (name or 'euler').lower()
        if name not in ('euler', 'ab2'):
            raise ValueError(f'未知积分器: {name}（可选 euler / ab2）')
        if target_mode not in (TARGET_CENTERED, TARGET_FORWARD):
            raise ValueError(f'未知 target_mode: {target_mode}')
        self.name = name
        self.target_mode = target_mode

    # ---------------- 基本属性 ----------------
    @property
    def order(self):
        """时间精度阶数：euler=1，ab2=2。"""
        return 1 if self.name == 'euler' else 2

    @property
    def requires_history(self):
        """是否需要上一步的增量（rollout 时要缓存）。"""
        return self.name == 'ab2'

    def __repr__(self):
        return (f'Integrator({self.name}, order={self.order}, '
                f'target={self.target_mode})')

    def describe(self):
        if self.name == 'euler':
            return ('时间积分: 显式欧拉（一阶，O(Δt²)）  u_{t+1} = u_t + Δu_t'
                    '  训练目标: 前向差分 Δu_t')
        tgt = ('中心差分 (Δu_t+Δu_{t−1})/2（与 AB2 自洽）'
               if self.target_mode == TARGET_CENTERED
               else '前向差分 Δu_t（口径不一致对照组）')
        return ('时间积分: Adams-Bashforth 2（二阶，O(Δt³)）  '
                f'u_{{t+1}} = u_t + 1.5Δu_t − 0.5Δu_{{t−1}}  训练目标: {tgt}')

    # ---------------- 训练：目标修正 ----------------
    def training_target(self, target, prev_delta):
        """把一阶前向差分真值 Δu_t，修正为该积分格式对应的训练目标。

        target     : 当前步增量真值 Δu_t（归一化或物理单位，须与 prev 同口径）
        prev_delta : 上一步增量 Δu_{t−1}（同口径）。
                     无历史时请传 Δu_t 本身 → 组合自动退化，避免脏标签：
                       centered: 0.5Δ+0.5Δ = Δ
                       forward : Δ
        """
        if self.name == 'euler' or self.target_mode == TARGET_FORWARD:
            return target
        if prev_delta is None:
            return target
        return AB2_TGT_A * target + AB2_TGT_B * prev_delta

    # ---------------- 训练 / 推理：状态推进 ----------------
    def advance(self, delta_now, delta_prev=None):
        """返回**实际施加到状态上的增量**。

        训练时用它算出被物理残差检验的那个增量（保证与 rollout 同口径）；
        推理时直接累加到状态上。

        delta_prev 为 None（首步无历史）时退化为欧拉。
        """
        if self.name == 'euler' or delta_prev is None:
            return delta_now
        return AB2_A * delta_now + AB2_B * delta_prev


def get_integrator(name, target_mode=TARGET_CENTERED):
    """工厂函数（也接受已构造的 Integrator 实例，便于透传）。"""
    if isinstance(name, Integrator):
        return name
    return Integrator(name, target_mode=target_mode)


def effective_coeffs(name):
    """返回 (推进系数 A,B) 与 (目标系数 A,B)，供文档/日志打印。"""
    I = get_integrator(name)
    if I.name == 'euler':
        return (1.0, 0.0), (1.0, 0.0)
    tgt = ((AB2_TGT_A, AB2_TGT_B) if I.target_mode == TARGET_CENTERED
           else (1.0, 0.0))
    return (AB2_A, AB2_B), tgt
