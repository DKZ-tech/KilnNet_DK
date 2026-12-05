# -*- coding: utf-8 -*-
"""
utils/physics.py —— 软物理约束（Soft Physics Constraints）核心模块
==================================================================
把 CFD 的守恒方程残差作为损失罚项，加在纯数据 MSE 之上：

    loss = loss_data + λ_cont·R_cont + λ_mom·R_mom + λ_energy·R_energy

物理方程（回转窑平面截面，2D）：
    R_cont   : ∂vx/∂x + ∂vy/∂y = 0                          （连续性，不可压）
    R_mom    : ∂v/∂t + (v·∇)v + (1/ρ)∇p − ν∇²v = 0          （动量守恒 N-S）
    R_energy : ∂T/∂t + v·∇T − α∇²T = 0                      （能量守恒；未含燃烧源项）

非结构网格上如何算 ∇ 和 ∇²
---------------------------
Fluent 网格是非结构的，没有规则差分方向，统一用**邻居最小二乘（Least-Squares）**：

    ∇φ_i = argmin Σ_j w_ij·(φ_j − φ_i − ∇φ_i·d_ij)²
         = M_i⁻¹ · b_i
    M_i  = Σ_j w_ij·d_ij⊗d_ij      （2×2，仅依赖几何，可缓存）
    b_i  = Σ_j w_ij·(φ_j−φ_i)·d_ij
    w_ij = 1/|d_ij|                 （越近的邻居权重越大）
    d_ij = pos_i − pos_j

拉普拉斯用同一算子的两次作用（∇²φ = ∇·∇φ），保证离散一致性：

    ∇²φ_c = ∂/∂x(∂φ_c/∂x) + ∂/∂y(∂φ_c/∂y) = [∇(∇φ_c)]_xx + [∇(∇φ_c)]_yy

权重自适应（norm_mode='ema'，默认）
----------------------------------
三项残差的物理量级可差 1000 倍（动量 ~10、能量 ~100、连续性 ~1），手工调 λ 极难。
默认把每项残差除以其自身运行 EMA 均值，使各项量级统一，λ 退化为「相对权重」：

    R̂_k = R_k / (EMA(R_k) + ε)

于是 λ 直接按"我希望这一项占多大比重"来设，不必再猜量级。

用法（在 train_kiln_full.py 中）
--------------------------------
    from utils.physics import PhysicsResidual
    phys = PhysicsResidual(dt=0.2, rho=0.35, nu=1.5e-4, alpha=1.4e-4,
                           w_cont=1e-3, w_mom=1e-2, w_energy=1e-3,
                           warmup_epochs=5, norm_mode='ema', device=device)
    total, raw, terms = phys(pred_change_phys, v_cur, p_cur, T_cur, graph, mask, epoch)

作者说明：本模块是「定制约束」的地基——旋转窑体壁面剪切、燃烧放热源项等
回转窑特有物理项，后续通过 source_term 回调注入（见下文 hook）。
"""

import torch

from utils.robust import robust_scale, trimmed_loss

# 数值安全下限
_EPS = 1e-12
_DIST_EPS = 1e-8
_DET_EPS = 1e-20


def _seg_sum(src, index, dim_size):
    """按 index 沿第 0 维分段求和（等价 torch_scatter.scatter_add，但支持多维 src）。

    torch_scatter 对 (E,C1,C2) 这类多维 src 的 index 广播不兼容，
    这里用 PyTorch 原生 index_add_，无需额外依赖，行为确定。
    """
    out = torch.zeros((dim_size,) + tuple(src.shape[1:]),
                      dtype=src.dtype, device=src.device)
    out.index_add_(0, index, src)
    return out


# =====================================================================
# 一、非结构网格微分算子
# =====================================================================

def _edge_vectors(edge_index, pos):
    """返回 (d_ij, |d_ij|)，其中 d_ij = pos_i − pos_j（由邻居指向本节点）。

    约定与 PyG / blocks.py 一致：edge_index[0]=sender(邻居 j)，edge_index[1]=receiver(本节点 i)。
    """
    src, dst = edge_index[0], edge_index[1]
    d = pos[dst] - pos[src]                                  # (E,2)
    dist = d.norm(dim=1, keepdim=True).clamp_min(_DIST_EPS)   # (E,1)
    return d, dist


def lsq_gradient(phi, edge_index, pos, cache=None):
    """邻居最小二乘梯度。

    参数
    ----
    phi : (N, C) 或 (N,)  节点场（可多通道，例如速度 2 通道）
    edge_index : (2, E)   真实网格拓扑
    pos : (N, 2)          节点坐标（物理单位）
    cache : dict | None   几何缓存（同一网格复用可显著加速）

    返回
    ----
    (N, 2, C)  每个节点的 [∂φ/∂x, ∂φ/∂y]
    """
    if phi.dim() == 1:
        phi = phi.unsqueeze(-1)

    N = phi.shape[0]
    C = phi.shape[1]
    src, dst = edge_index[0], edge_index[1]

    d, dist = _edge_vectors(edge_index, pos)          # (E,2), (E,1)
    w = 1.0 / dist                                     # (E,1) 距离倒数权重
    dphi = phi[dst] - phi[src]                         # (E,C) 邻居差分

    dtype = pos.dtype
    # ---- 取/建 M⁻¹（仅依赖几何，缓存）----
    key = ('Minv', N, edge_index.shape[1], str(pos.device), str(dtype))
    Minv = cache.get(key) if cache is not None else None

    if Minv is None:
        # M = Σ w·d⊗d  → (N,2,2)
        M = _seg_sum(w[:, :, None] * d[:, :, None] * d[:, None, :], dst, N)
        # 正则化：度<2 的节点（如角点）无法定解，靠 eps·I 兜底成"梯度≈0"而非 NaN
        eye = torch.eye(2, device=M.device, dtype=M.dtype).expand(N, 2, 2)
        M = M + 1e-8 * eye

        det = (M[:, 0, 0] * M[:, 1, 1] - M[:, 0, 1] * M[:, 1, 0]).clamp_min(_DET_EPS)
        # 2×2 闭式求逆（torch 1.9 兼容，避免依赖 torch.linalg.solve）
        inv00 = M[:, 1, 1] / det
        inv01 = -M[:, 0, 1] / det
        inv10 = -M[:, 1, 0] / det
        inv11 = M[:, 0, 0] / det
        Minv = (inv00, inv01, inv10, inv11)
        if cache is not None:
            cache[key] = Minv

    inv00, inv01, inv10, inv11 = Minv

    # b = Σ w·(φ_j−φ_i)·d  → (N,2,C)
    # 注意 w 已是 (E,1)，用 [:, :, None] 得到 (E,1,1)，与 d(E,2,1)、dphi(E,1,C) 广播成 (E,2,C)
    b = _seg_sum(w[:, :, None] * d[:, :, None] * dphi[:, None, :], dst, N)

    gx = inv00[:, None] * b[:, 0, :] + inv01[:, None] * b[:, 1, :]      # (N,C)
    gy = inv10[:, None] * b[:, 0, :] + inv11[:, None] * b[:, 1, :]      # (N,C)
    return torch.stack([gx, gy], dim=1)                                 # (N,2,C)


def lsq_laplacian(phi, edge_index, pos, cache=None):
    """拉普拉斯 ∇²φ，对最小二乘梯度再做一次散度（同一算子，一致性最好）。

    参数同 lsq_gradient；返回 (N, C)。
    """
    if phi.dim() == 1:
        phi = phi.unsqueeze(-1)
    N, C = phi.shape

    grad = lsq_gradient(phi, edge_index, pos, cache=cache)   # (N,2,C)
    gf = grad.reshape(N, 2 * C)                              # 展平：索引 = a*C + c
    gg = lsq_gradient(gf, edge_index, pos, cache=cache)      # (N,2,2C)

    # ∂²/∂x² + ∂²/∂y²  → 取 gg 的 x 方向对 x 通道、y 方向对 y 通道
    lap = gg[:, 0, 0:C] + gg[:, 1, C:2 * C]                  # (N,C)
    return lap


def node_degree(edge_index, num_nodes):
    """每个节点的入边数（度数）。"""
    return torch.bincount(edge_index[1], minlength=num_nodes)


# =====================================================================
# 二、软物理约束模块
# =====================================================================

class PhysicsResidual(torch.nn.Module):
    """软物理约束：计算连续性 / 动量 / 能量三类残差并加权求和。

    参数
    ----
    dt : float            时间步长（秒）。回转窑数据 = 0.2
    rho : float           密度 kg/m³（高温烟气 ~0.35）
    nu : float            运动粘度 m²/s（高温烟气 ~1.5e-4）
    alpha : float         热扩散系数 m²/s = k/(ρ·cp)（~1.4e-4）
    w_cont/w_mom/w_energy : float
                          三项残差权重（0 = 关闭该项）。默认全 0，即纯数据驱动。
    warmup_epochs : int   λ 从 0 线性升到目标值的过渡 epoch 数（防早期训崩）
    norm_mode : str       'ema'（默认，按运行均值归一化，λ 为相对权重）
                          'none'（原始残差，λ 需自己按量级调）
    ema_decay : float     运行均值衰减率
    min_degree : int      度数低于此值的节点不参与残差（梯度不可解）
    p_scale : float       压力单位换算系数（若 h5 里是 kPa 则设 1000）
    device : torch.device
    """

    def __init__(self, dt=0.2, rho=0.35, nu=1.5e-4, alpha=1.4e-4,
                 w_cont=0.0, w_mom=0.0, w_energy=0.0,
                 warmup_epochs=5, norm_mode='ema', ema_decay=0.99,
                 min_degree=2, p_scale=1.0, device='cpu',
                 robust='none', huber_k=3.0, trim_ratio=0.0, huber_delta=None):
        """
        robust : str  残差归约方式，对「少数坏点主导残差」的鲁棒处理
                      'none'    —— 标准 MSE（mean r²），对极端值最敏感
                      'huber'   —— Huber 损失：|r|>δ 时转为线性，抑制坏点【推荐】
                      'trimmed' —— 丢弃残差最大的 trim_ratio 比例节点后再取 MSE
        huber_k : float  Huber 阈值 δ = k × 稳健尺度（尺度过自适应估计）
        trim_ratio : float  'trimmed' 模式下丢弃的高残差节点比例（如 0.05）
        huber_delta : float | None  直接指定 δ（不指定则自动估计）
        """
        super().__init__()
        self.dt = float(dt)
        self.rho = float(rho)
        self.nu = float(nu)
        self.alpha = float(alpha)
        self.w_cont = float(w_cont)
        self.w_mom = float(w_mom)
        self.w_energy = float(w_energy)
        self.warmup_epochs = int(warmup_epochs)
        self.norm_mode = str(norm_mode)
        self.ema_decay = float(ema_decay)
        self.min_degree = int(min_degree)
        self.p_scale = float(p_scale)
        self.device = device
        # 鲁棒归约
        self.robust = str(robust)
        self.huber_k = float(huber_k)
        self.trim_ratio = float(trim_ratio)
        self.huber_delta = huber_delta
        self._delta_cache = {}

        # 几何缓存（M⁻¹ 等），跨 step 复用
        self._cache = {}
        # 运行残差均值（用于 ema 归一化）
        self._ema = {'cont': None, 'mom': None, 'energy': None}
        # 最近一次各分项原始残差（供日志打印）
        self.last_raw = {}

    # ---------------- 开关与调度 ----------------
    @property
    def enabled(self):
        """是否启用（三项权重全 0 则整体关闭，训练行为与纯数据驱动完全一致）。"""
        return (self.w_cont > 0.0) or (self.w_mom > 0.0) or (self.w_energy > 0.0)

    def weight_scale(self, epoch):
        """warmup 调度：先纯数据冷却，再平滑引入物理约束。

        epoch <= warmup_epochs      → 0.0   纯数据阶段
                                      （让输出归一化器与网络先稳定下来，
                                       否则反归一化失真会让物理残差虚假巨大）
        warmup < epoch <= 2*warmup  → 线性 0 → 1，平滑引入
        epoch > 2*warmup            → 1.0

        设 warmup_epochs=0 则全程为 1（不加冷却，适合已验证稳定的场景）。
        """
        if self.warmup_epochs <= 0:
            return 1.0
        if epoch <= self.warmup_epochs:
            return 0.0
        return float(min((epoch - self.warmup_epochs) / float(self.warmup_epochs), 1.0))

    def _normalize(self, name, r):
        """按运行 EMA 归一化残差，使三项量级可比。"""
        if self.norm_mode == 'none':
            return r
        prev = self._ema.get(name)
        r_det = r.detach()
        if prev is None:
            self._ema[name] = r_det.clone()
            return r / (r_det + _EPS)
        # 用历史均值做分母（detach，不回传），更新 EMA
        denom = prev
        self._ema[name] = self.ema_decay * prev + (1.0 - self.ema_decay) * r_det
        return r / (denom + _EPS)

    def _reduce(self, name, r):
        """把逐节点残差归约为标量损失。

        为什么需要鲁棒归约：
        工业 CFD 截面数据上，残差往往被极少数「数值坏点」主导
        （实测：燃烧器喷口附近 5% 的节点贡献了 98.5% 的动量残差，
          其残差量级是全局均值的百倍以上，连 CFD 真值自身都无法满足方程）。
        标准 MSE 会让这些无法改善的离散噪声主导梯度方向，使约束失效。

        'huber'   把小残差按平方、大残差转线性，自动抑制坏点（推荐）
        'trimmed' 直接丢弃残差最大的若干比例节点
        """
        if self.robust == 'huber':
            if self.huber_delta is not None:
                delta = self.huber_delta
            else:
                # δ = k · σ，σ 用 utils.robust.robust_scale 估计并缓存固定，
                # 避免每步波动。
                # ⚠ 2026-10-12 修复：原先直接写 median×1.4826，遇到「零膨胀」残差
                #   （大量节点残差精确为 0，本项目实测源项 51.7%）会让 δ 退化到
                #   1e-8，Huber 全部落入线性区、梯度失真。robust_scale 在中位数
                #   为 0 时自动回退 75% 分位。
                if name not in self._delta_cache:
                    with torch.no_grad():
                        self._delta_cache[name] = robust_scale(r) * float(self.huber_k)
                delta = self._delta_cache[name]
            a = r.abs()
            # |r|<=δ → r²（与 MSE 一致）；|r|>δ → 2δ|r|−δ²（线性，梯度有界）
            return torch.where(a <= delta, r ** 2, 2.0 * delta * a - delta ** 2).mean()

        if self.robust == 'trimmed':
            return trimmed_loss(r, self.trim_ratio)

        return (r ** 2).mean()

    # ---------------- 原始残差计算 ----------------
    def forward(self, pred_change, v_cur, p_cur, T_cur, graph, mask, epoch=0):
        """计算物理损失。

        参数（全部为**物理单位**，不要传归一化后的量）
        ----
        pred_change : (N,3)  模型预测的变化量 [Δv(2) | ΔT(1)]
        v_cur  : (N,2)       当前速度（物理单位）
        p_cur  : (N,1)       当前压力（物理单位）
        T_cur  : (N,1)       当前温度（物理单位 K）
        graph  : Data/Batch  需含 pos (N,2) 与 edge_index (2,E)
        mask   : (N,) bool   参与残差的节点（内部流动节点）
        epoch  : int         当前 epoch（用于 warmup 调度）

        返回
        ----
        total : Tensor                     加权总物理损失（可直接加进 loss）
        raw   : dict[str, Tensor]          各分项**原始残差**（detach，供打印）
        terms : dict[str, Tensor]          各分项加权后的损失项
        """
        pos = graph.pos
        edge_index = graph.edge_index
        N = pos.shape[0]

        # 度数过滤：度<2 的节点二阶信息不足，梯度不可靠，排除
        if self.min_degree > 1:
            deg = node_degree(edge_index, N)
            mask = mask & (deg >= self.min_degree)

        dv = pred_change[:, 0:2]                  # (N,2) Δv
        dT = pred_change[:, 2:3]                  # (N,1) ΔT
        v_next = v_cur + dv                       # 模型认为的下一帧速度（物理单位）
        T_next = T_cur + dT                       # 模型认为的下一帧温度

        raw = {}

        # ---- R_cont：∇·v = 0 ----
        if self.w_cont > 0.0:
            gv = lsq_gradient(v_next, edge_index, pos, cache=self._cache)   # (N,2,2)
            div_v = gv[:, 0, 0] + gv[:, 1, 1]                               # ∂vx/∂x+∂vy/∂y
            raw['cont'] = self._reduce('cont', div_v[mask])

        # ---- R_mom：∂v/∂t + (v·∇)v + (1/ρ)∇p − ν∇²v = 0 ----
        if self.w_mom > 0.0:
            gv = lsq_gradient(v_next, edge_index, pos, cache=self._cache)         # (N,2,2)
            adv = (v_next.unsqueeze(-1) * gv).sum(dim=-2)                         # (N,2) 对流项
            gp = lsq_gradient(p_cur * self.p_scale, edge_index, pos,
                              cache=self._cache)[:, :, 0]                         # (N,2) ∇p
            lap_v = lsq_laplacian(v_next, edge_index, pos, cache=self._cache)     # (N,2)
            acc = dv / self.dt                                                    # (N,2) ∂v/∂t
            rvec = acc + adv + gp / self.rho - self.nu * lap_v
            raw['mom'] = self._reduce('mom', rvec[mask])

        # ---- R_energy：∂T/∂t + v·∇T − α∇²T = 0 ----
        if self.w_energy > 0.0:
            gT = lsq_gradient(T_next, edge_index, pos, cache=self._cache)[:, :, 0]  # (N,2)
            conv_T = (v_next * gT).sum(dim=-1)                                      # (N,) v·∇T
            lap_T = lsq_laplacian(T_next, edge_index, pos, cache=self._cache)[:, 0]  # (N,)
            dTdt = dT[:, 0] / self.dt                                               # ∂T/∂t
            rvec = dTdt + conv_T - self.alpha * lap_T
            raw['energy'] = self._reduce('energy', rvec[mask])

        # ---- 加权求和 ----
        scale = self.weight_scale(epoch)
        terms = {}
        for name, r in raw.items():
            w = getattr(self, 'w_' + name)
            terms[name] = w * scale * self._normalize(name, r)

        total = sum(terms.values()) if terms else torch.zeros((), device=pos.device)
        self.last_raw = {k: float(v.detach().cpu()) for k, v in raw.items()}
        return total, {k: v.detach() for k, v in raw.items()}, terms

    # ---------------- 辅助 ----------------
    def describe(self):
        """返回配置摘要字符串，便于训练日志打印。"""
        if not self.enabled:
            return '物理约束: 关闭（纯数据驱动）'
        parts = [f'{k}={getattr(self, "w_" + k):.1e}'
                 for k in ('cont', 'mom', 'energy')
                 if getattr(self, 'w_' + k) > 0]
        return (f'物理约束: 开启 [{" ".join(parts)}] '
                f'dt={self.dt} ρ={self.rho} ν={self.nu} α={self.alpha} '
                f'warmup={self.warmup_epochs}ep norm={self.norm_mode} '
                f'robust={self.robust}'
                + (f'(k={self.huber_k})' if self.robust == 'huber' else '')
                + (f'({self.trim_ratio})' if self.robust == 'trimmed' else ''))

    def ema_state(self):
        """返回当前运行残差均值（供日志/调试）。"""
        return {k: (None if v is None else float(v.cpu()))
                for k, v in self._ema.items()}

    def snapshot_ema(self):
        """快照 EMA 状态。

        用途：在验证集上评估时会再次调用 forward，从而把验证集的残差统计
        混进训练侧的 EMA 基准。评估前后用本方法成对保存/恢复，避免污染。
        """
        return {k: (None if v is None else v.detach().clone())
                for k, v in self._ema.items()}

    def restore_ema(self, snap):
        """恢复由 snapshot_ema() 保存的 EMA 状态。"""
        self._ema = {k: (None if v is None else v.detach().clone())
                     for k, v in snap.items()}
