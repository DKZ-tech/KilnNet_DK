# -*- coding: utf-8 -*-
"""
utils/conservation.py —— 守恒形式（控制体积分）物理约束
==================================================================
背景（为什么不用逐点残差，见 docs/关键发现与创新方向备忘.md 四条实证）：
    逐点（强形式）残差在本项目数据上被证明失效——
    ① 残差被燃烧器喷口 5% 坏点主导（贡献 98.5%）
    ② 残差有数据固有下界（CFD 真值自身都不满足逐点方程）
    ④ 平滑化陷阱（预测更平滑 → 梯度更小 → 残差更小，反向信号）

本模块改用**有限体积（FVM）积分形式**——这正是 Fluent 自身的离散格式：

    对每个节点 i 的对偶控制体做通量平衡：

    质量守恒（不可压截面近似）:
        Rᵢ = Σ_f ρ (v_f · n̂_f) L_f  ≈ 0
    能量守恒:
        Rᵢ = Σ_f [ ρ·cp·T̄_f (v_f·n̂_f) L_f − k (∇T·n̂)_f L_f ] + ρ·cp·Aᵢ·∂Tᵢ/∂t  ≈ Sᵢ

其中 f 遍历节点 i 的 median-dual 对偶面（由网格三角形的中点-重心段构成），
    s_f : 面向量（外法向×面长，Green-Gauss 格式）
    v_f, T̄_f : 面平均速度/温度（两端节点平均）
    Vᵢ : 对偶单元面积 = Σ_{t∋i} A_t/3（精确几何量）

为什么积分形式能绕开四条失效发现：
    · Fluent 本身就是 FVM，真值数据在**积分意义**上满足守恒远好于逐点方程
      → 直接压缩发现②的"数据固有下界"（实测真值残差降低 39 倍）
    · 面通量是两端节点平均 + 面段积分 → 单点数值噪声被稀释
      → 化解发现①的坏点主导（实测前5%贡献 96%→51%）
    · 守恒偏差是"净通量失衡"，对场的整体平滑不敏感（不像梯度类残差
      会被平滑化压低）→ 化解发现④的反向信号
    · Green-Gauss 格式对线性场精确、对偶单元闭合 → 均匀场残差恒为 0

用法：
    from utils.conservation import ConservationResidual
    cons = ConservationResidual(dt=0.2, rho=0.35, cp=1100.0,
                                wc_int=1e-3, we_int=1e-3,
                                warmup_epochs=5, robust='huber')
    total, raw, terms = cons(pred_change, v_cur, T_cur, graph, mask, epoch)
"""

import torch

from utils.physics import _seg_sum, lsq_gradient, node_degree
from utils.robust import robust_scale, trimmed_loss

_EPS = 1e-12


# =====================================================================
# 一、对偶控制体几何（中点-重心 median-dual 构造）
# =====================================================================

def _find_triangles(edge_index):
    """从边拓扑枚举所有三角形（3-环），去重。

    返回 (T,3) int 张量，每行一个三角形的顶点（未排序方向）。
    """
    und_a = torch.minimum(edge_index[0], edge_index[1]).long()
    und_b = torch.maximum(edge_index[0], edge_index[1]).long()
    pairs = torch.unique(torch.stack([und_a, und_b], dim=1), dim=0)
    a, b = pairs[:, 0], pairs[:, 1]

    # 邻接表（排序后用 searchsorted 求交集，GPU/CPU 都高效）
    adj_src = torch.cat([a, b])
    adj_dst = torch.cat([b, a])
    order = torch.argsort(adj_src)
    adj_src, adj_dst = adj_src[order], adj_dst[order]

    tris = []
    for k in range(pairs.shape[0]):
        x, y = int(a[k]), int(b[k])
        # x 的邻居
        lo1 = torch.searchsorted(adj_src, torch.tensor(x, device=a.device))
        hi1 = torch.searchsorted(adj_src, torch.tensor(x + 1, device=a.device))
        nx = adj_dst[lo1:hi1]
        # y 的邻居
        lo2 = torch.searchsorted(adj_src, torch.tensor(y, device=a.device))
        hi2 = torch.searchsorted(adj_src, torch.tensor(y + 1, device=a.device))
        ny = adj_dst[lo2:hi2]
        # 公共邻居（小集合，直接集合运算）
        common = set(nx.tolist()) & set(ny.tolist())
        for c in common:
            tris.append((x, y, c))
    if not tris:
        return torch.zeros((0, 3), dtype=torch.long, device=edge_index.device)
    t = torch.tensor(tris, dtype=torch.long, device=edge_index.device)
    # 三角形去重（每个三角形会从 3 条边各枚举一次；torch1.9 无 unique(return_index)，用排序法）
    key = torch.sort(t, dim=1)[0]
    key_code = key[:, 0] * (int(edge_index.max()) + 1) ** 2 + key[:, 1] * (int(edge_index.max()) + 1) + key[:, 2]
    sorted_code, sort_idx = torch.sort(key_code)
    first = torch.ones_like(sorted_code, dtype=torch.bool)
    first[1:] = sorted_code[1:] != sorted_code[:-1]
    return t[sort_idx[first]]


def build_dual(pos, edge_index, cache=None):
    """构造 median-dual 对偶几何（真实有限体积网格）。

    对每个三角形 t=(i,j,k)（按逆时针排列），节点 i 的对偶单元在 t 内的
    边界段 = 从边 (i,j) 中点 m 指向三角形重心 c 的线段。
    该段的**面向量** s = R(−90°)·(c − m)（外法向 × 面长合成向量）。

    关键性质（Green-Gauss 精确性）：
      · 对线性场精确：div(v)_i = Σ_f (v_f·s_f) / V_i
      · 每个对偶单元闭合 → Σ_f s_f = 0 → 均匀场残差恒等于 0
      · V_i = Σ_{t∋i} A_t/3（标准 median-dual 体积）

    返回 dict：
      ea, eb    : (M,)  每个 CCW 有向边 (u=ea → v=eb)
      s_med     : (M,2) 中点-重心段面向量（u 侧外向；v 侧取负）
      s_half_u  : (M,2) 半边段面向量（u 侧：u→m）
      s_half_v  : (M,2) 半边段面向量（v 侧：m→v）
      V         : (N,1) 对偶单元面积
    """
    key = ('dual', pos.shape[0], edge_index.shape[1], str(pos.device), str(pos.dtype))
    if cache is not None and key in cache:
        return cache[key]

    tris = _find_triangles(edge_index)                      # (T,3)
    N = pos.shape[0]

    if tris.shape[0] == 0:
        dual = {'ea': torch.zeros(0, dtype=torch.long, device=pos.device),
                'eb': torch.zeros(0, dtype=torch.long, device=pos.device),
                's_med': torch.zeros((0, 2), device=pos.device, dtype=pos.dtype),
                's_half_u': torch.zeros((0, 2), device=pos.device, dtype=pos.dtype),
                's_half_v': torch.zeros((0, 2), device=pos.device, dtype=pos.dtype),
                'V': torch.zeros((N, 1), device=pos.device, dtype=pos.dtype)}
        if cache is not None:
            cache[key] = dual
        return dual

    # 统一成逆时针（signed area > 0）
    p = pos[tris]                                           # (T,3,2)
    cross = ((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
             - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0]))
    flip = cross < 0
    tris = tris.clone()
    tris[flip] = tris[flip][:, [0, 2, 1]]                   # 翻转成 CCW

    A_tri = 0.5 * cross.abs().clamp_min(1e-16)              # (T,) 三角形面积

    # 对偶单元面积 V_i = Σ_{t∋i} A_t/3
    A3 = (A_tri / 3.0).unsqueeze(-1)                        # (T,1)
    tri_nodes = torch.cat([tris[:, 0], tris[:, 1], tris[:, 2]])
    V = _seg_sum(torch.cat([A3, A3, A3]), tri_nodes, N)     # (N,1)

    centroid = pos[tris].mean(dim=1)                        # (T,2)

    # 三个 CCW 有向边：(0→1), (1→2), (2→0)
    u_idx = torch.cat([tris[:, 0], tris[:, 1], tris[:, 2]])
    v_idx = torch.cat([tris[:, 1], tris[:, 2], tris[:, 0]])
    t_of = torch.arange(tris.shape[0], device=pos.device).repeat(3)

    m = 0.5 * (pos[u_idx] + pos[v_idx])                     # (3T,2) 边中点
    c = centroid[t_of]                                      # (3T,2) 重心

    def r90(d):                                             # R(−90°)：外法向×面长
        return torch.stack([d[:, 1], -d[:, 0]], dim=1)

    s_med = r90(c - m)                                      # 中点→重心段（u 侧外向）
    s_half_u = r90(m - pos[u_idx])                          # 半边段 u→m
    s_half_v = r90(pos[v_idx] - m)                          # 半边段 m→v

    # 去掉退化段
    keep = s_med.norm(dim=1) > 1e-12
    dual = {'ea': u_idx[keep], 'eb': v_idx[keep],
            's_med': s_med[keep].to(pos.dtype),
            's_half_u': s_half_u[keep].to(pos.dtype),
            's_half_v': s_half_v[keep].to(pos.dtype),
            'V': V.to(pos.dtype)}
    if cache is not None:
        cache[key] = dual
    return dual


# =====================================================================
# 二、积分守恒残差（独立函数，供诊断脚本直接调用）
# =====================================================================

def integral_continuity(v, edge_index, pos, cache=None):
    """积分连续性残差（逐节点净质量外流，Green-Gauss 精确到线性场）。

    v : (N,2) 速度（物理单位）
    返回 (N,) 每个节点对偶体的净外流通量（量纲 m²/s）。
    不可压 → 应≈0；均匀场 → 精确为 0。
    """
    dual = build_dual(pos, edge_index, cache=cache)
    ea, eb = dual['ea'], dual['eb']
    s_med, s_hu, s_hv = dual['s_med'], dual['s_half_u'], dual['s_half_v']

    v_f = 0.5 * (v[ea] + v[eb])                        # (M,2) 面平均速度
    q_med = (v_f * s_med).sum(dim=1)                   # (M,) 共享段通量
    q_u = q_med + (v[ea] * s_hu).sum(dim=1)            # u 侧总外流
    q_v = -q_med + (v[eb] * s_hv).sum(dim=1)           # v 侧总外流

    N = v.shape[0]
    return _seg_sum(q_u, ea, N) + _seg_sum(q_v, eb, N)  # (N,)


def integral_energy(v, T, dTdt, gradT, edge_index, pos,
                    rho=0.35, cp=1100.0, k=0.054, cache=None):
    """积分能量残差（逐节点净热外流 + 存储速率，Green-Gauss 格式）。

    v     : (N,2)   速度
    T     : (N,1)   温度（K，取"下一帧"场做空间通量）
    dTdt  : (N,1)   温度时间变化率（K/s）
    gradT : (N,2)   温度梯度（K/m，可由 utils.physics.lsq_gradient 得到）
    k     : 导热系数 W/(m·K)（= alpha·rho·cp）

    返回 (N,)：净热外流 + 存储（W/m，单位厚度）。无源时应≈0；
    燃烧放热区 S>0（这正是后续"可学习源项"要学的东西）。
    """
    dual = build_dual(pos, edge_index, cache=cache)
    ea, eb = dual['ea'], dual['eb']
    s_med, s_hu, s_hv = dual['s_med'], dual['s_half_u'], dual['s_half_v']
    V = dual['V'].squeeze(-1)                          # (N,)

    T_f = 0.5 * (T[ea] + T[eb]).squeeze(-1)            # (M,) 面平均温度
    v_f = 0.5 * (v[ea] + v[eb])                        # (M,2)
    gT_f = 0.5 * (gradT[ea] + gradT[eb])               # (M,2) 面平均梯度

    # 共享段（中点-重心）：u 侧外流为正，v 侧取反
    qm_conv = (v_f * s_med).sum(dim=1)                 # 通量核
    qm_diff = (gT_f * s_med).sum(dim=1)
    q_u = (rho * cp * T_f * qm_conv - k * qm_diff
           + rho * cp * T[ea].squeeze(-1) * (v[ea] * s_hu).sum(dim=1)
           - k * (gradT[ea] * s_hu).sum(dim=1))
    q_v = (-rho * cp * T_f * qm_conv + k * qm_diff
           + rho * cp * T[eb].squeeze(-1) * (v[eb] * s_hv).sum(dim=1)
           - k * (gradT[eb] * s_hv).sum(dim=1))

    N = v.shape[0]
    r = _seg_sum(q_u, ea, N) + _seg_sum(q_v, eb, N)              # 净热外流
    r = r + (rho * cp * V) * dTdt.squeeze(-1)                    # + 存储速率
    return r                                           # (N,)


# =====================================================================
# 三、可接入训练的守恒约束模块
# =====================================================================

class ConservationResidual(torch.nn.Module):
    """守恒形式物理约束：积分连续性 + 积分能量，Huber 鲁棒归约 + EMA 归一化 + warmup。

    参数
    ----
    dt, rho : 同 PhysicsResidual
    cp      : 比热 J/(kg·K)（高温烟气 ~1100）
    k       : 导热系数 W/(m·K)（= alpha·rho·cp；高温烟气 ~0.054）
    wc_int / we_int : 两项权重（0=关闭）。默认全 0。
    warmup_epochs / norm_mode / ema_decay : 同 PhysicsResidual 语义
    robust / huber_k / trim_ratio : 鲁棒归约（同 PhysicsResidual 语义）
    min_degree : 度数低于此值的节点不参与残差
    """

    def __init__(self, dt=0.2, rho=0.35, cp=1100.0, k=0.054,
                 wc_int=0.0, we_int=0.0,
                 warmup_epochs=5, norm_mode='ema', ema_decay=0.99,
                 robust='huber', huber_k=3.0, trim_ratio=0.0,
                 min_degree=2, device='cpu'):
        super().__init__()
        self.dt = float(dt)
        self.rho = float(rho)
        self.cp = float(cp)
        self.k = float(k)
        self.wc_int = float(wc_int)
        self.we_int = float(we_int)
        self.warmup_epochs = int(warmup_epochs)
        self.norm_mode = str(norm_mode)
        self.ema_decay = float(ema_decay)
        self.robust = str(robust)
        self.huber_k = float(huber_k)
        self.trim_ratio = float(trim_ratio)
        self.min_degree = int(min_degree)
        self.device = device

        self._cache = {}
        self._ema = {'cint': None, 'eint': None}
        self._delta_cache = {}
        self.last_raw = {}
        self.last_node_res = {}     # 逐节点残差（诊断用，detach 后保存）

    # ---------------- 开关与调度 ----------------
    @property
    def enabled(self):
        return (self.wc_int > 0.0) or (self.we_int > 0.0)

    def weight_scale(self, epoch):
        if self.warmup_epochs <= 0:
            return 1.0
        if epoch <= self.warmup_epochs:
            return 0.0
        return float(min((epoch - self.warmup_epochs) / float(self.warmup_epochs), 1.0))

    def _normalize(self, name, r):
        if self.norm_mode == 'none':
            return r
        prev = self._ema.get(name)
        r_det = r.detach()
        if prev is None:
            self._ema[name] = r_det.clone()
            return r / (r_det + _EPS)
        denom = prev
        self._ema[name] = self.ema_decay * prev + (1.0 - self.ema_decay) * r_det
        return r / (denom + _EPS)

    def _reduce(self, name, r):
        """鲁棒归约（与 PhysicsResidual 同语义：huber / trimmed / none）。

        ⚠ 2026-10-12 修复：δ 统一改用 utils.robust.robust_scale 估计
          （零膨胀残差下 median=0 会让 δ 退化到 1e-8），并真正乘上 huber_k。
        """
        if self.robust == 'huber':
            if name not in self._delta_cache:
                with torch.no_grad():
                    self._delta_cache[name] = robust_scale(r) * float(self.huber_k)
            delta = self._delta_cache[name]
            a = r.abs()
            return torch.where(a <= delta, r ** 2, 2.0 * delta * a - delta ** 2).mean()

        if self.robust == 'trimmed':
            return trimmed_loss(r, self.trim_ratio)

        return (r ** 2).mean()

    # ---------------- 前向 ----------------
    def forward(self, pred_change, v_cur, T_cur, graph, mask, epoch=0):
        """计算守恒形式物理损失。

        参数（物理单位）
        ----
        pred_change : (N,3)  模型预测变化量 [Δv(2) | ΔT(1)]
        v_cur  : (N,2)       当前速度
        T_cur  : (N,1)       当前温度 K
        graph  : 需含 pos (N,2) 与 edge_index (2,E)
        mask   : (N,) bool   参与残差的节点
        epoch  : int

        返回 (total, raw, terms)，结构与 PhysicsResidual.forward 一致。
        """
        pos = graph.pos
        edge_index = graph.edge_index
        N = pos.shape[0]

        if self.min_degree > 1:
            deg = node_degree(edge_index, N)
            mask = mask & (deg >= self.min_degree)

        dv = pred_change[:, 0:2]
        dT = pred_change[:, 2:3]
        v_next = v_cur + dv
        T_next = T_cur + dT
        dTdt = dT / self.dt

        raw = {}
        node_res = {}

        # ---- 积分连续性：净质量外流 ≈ 0 ----
        if self.wc_int > 0.0:
            r_node = integral_continuity(v_next, edge_index, pos, cache=self._cache)
            node_res['cint'] = r_node.detach()
            raw['cint'] = self._reduce('cint', r_node[mask])

        # ---- 积分能量：净热外流 + 存储 ≈ 源项（当前视为未知，残差即"应被源项吸收的量"）----
        if self.we_int > 0.0:
            gradT = lsq_gradient(T_next, edge_index, pos, cache=self._cache)[:, :, 0]
            r_node = integral_energy(v_next, T_next, dTdt, gradT, edge_index, pos,
                                     rho=self.rho, cp=self.cp, k=self.k,
                                     cache=self._cache)
            node_res['eint'] = r_node.detach()
            raw['eint'] = self._reduce('eint', r_node[mask])

        scale = self.weight_scale(epoch)
        terms = {}
        for name, r in raw.items():
            w = self.we_int if name == 'eint' else self.wc_int
            terms[name] = w * scale * self._normalize(name, r)

        total = sum(terms.values()) if terms else torch.zeros((), device=pos.device)
        self.last_raw = {k: float(v.detach().cpu()) for k, v in raw.items()}
        self.last_node_res = node_res
        return total, {k: v.detach() for k, v in raw.items()}, terms

    # ---------------- 辅助 ----------------
    def describe(self):
        if not self.enabled:
            return '守恒约束: 关闭'
        parts = []
        if self.wc_int > 0:
            parts.append(f'cint={self.wc_int:.1e}')
        if self.we_int > 0:
            parts.append(f'eint={self.we_int:.1e}')
        return (f'守恒约束(积分形式): 开启 [{" ".join(parts)}] '
                f'dt={self.dt} ρ={self.rho} cp={self.cp} k={self.k} '
                f'warmup={self.warmup_epochs}ep norm={self.norm_mode} robust={self.robust}')

    def ema_state(self):
        return {k: (None if v is None else float(v.cpu()))
                for k, v in self._ema.items()}

    def snapshot_ema(self):
        return {k: (None if v is None else v.detach().clone())
                for k, v in self._ema.items()}

    def restore_ema(self, snap):
        self._ema = {k: (None if v is None else v.detach().clone())
                     for k, v in snap.items()}
