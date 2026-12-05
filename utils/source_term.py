# -*- coding: utf-8 -*-
"""
utils/source_term.py —— 可学习燃烧源项（Learnable Source Term）
================================================================================
动机（见 docs/关键发现与创新方向备忘.md 与 docs/创新点文献调研与论文定位.md）：
    2D 截面能量方程天然缺失 3D 燃烧放热 / 辐射 / 固气耦合等源项：

        ρ·cp·∂T/∂t + ρ·cp·v·∇T = k·∇²T + S(x)          （S 被丢掉了）

    之前的所有物理约束（逐点 / 积分）都把 S 当"未知误差"硬压向 0 ——
    这在物理上是错的，也是「发现②：残差有数据固有下界」的根源。

决定性实验（validate_conservation.py，论文核心素材）：
    积分能量残差在 CFD 真值场上 ≈ 缺失源项 S 的**直接测量**：
        R_true = IntegralEnergy(v*, T*, ∂T*/∂t, ∇T*)
    高残差区（燃烧器火焰带）均温 1249 K vs 其余区域 1049 K，
    残差空间分布与喷口位置（x≈−2.8, z≈2.3）一致。
    → S 有现成监督信号，无需任何额外标注！

本模块三个损失组件（可独立开关，权重均先经 EMA 归一化再乘 λ）：
    ① 源项监督  src_sup :
          ‖ S_θ(v*, T*, x) − R_true ‖      （Huber 鲁棒）
       教会小网络"哪里放热、放多少"——把"燃烧器在喷口区"这一场景先验
       参数化进网络，成为可迁移的模型组件（论文创新点之一）。
    ② 守恒一致性 src_cons :
          ‖ IntegralEnergy(v̂, T̂, ∂T̂/∂t, ∇T̂) − S_θ(v̂, T̂, x) ′‖
       把能量约束从"硬压到 0"改为"压到源项网络预测值"——
       约束方程终于**可闭合**（之前该残差存在数据固有下界，压不下去）。
    ③ warmup + EMA 归一化 + Huber，与 PhysicsResidual / ConservationResidual
       完全同语义（同一套防崩机制）。

网络结构（刻意保持小，避免与主干 MGN 抢容量/显存）：
    输入 6 维 [x, z, T, vx, vz, node_type]
      → MLP(hidden×depth, SiLU) → 标量 S（物理单位 W/m，单位厚度）
    · 输入标准化 + 输出反标准化：统计量默认由 precompute_source_stats()
      在训练开始前从数据集预估（确定性、与 batch 无关）；
      若未提供则从首个 batch 惰性初始化（兜底）。
    · 不把时间 t 作为输入：避免 rollout 超出训练时间范围时外推失控；
      火焰位置在数据时段内准稳态，场景先验足够。

用法（train_kiln_full.py 已封装）：
    python train_kiln_full.py --source_term --phys_form integral --we_int 1e-3
    # 或只用源项监督（最稳的第一步）：
    python train_kiln_full.py --source_term --w_src_cons 0

依赖：utils/physics.py（lsq_gradient / node_degree / _seg_sum）
      utils/conservation.py（integral_energy / build_dual 缓存机制）
"""

import os

import torch
import torch.nn as nn

from utils.physics import lsq_gradient, node_degree
from utils.conservation import integral_energy
# 稳健尺度估计已抽到公共模块（physics / conservation / source_term 共用同一口径）
from utils.robust import robust_scale, trimmed_loss

_EPS = 1e-12


# =====================================================================
# 一、源项网络（小 MLP）
# =====================================================================

class SourceNet(nn.Module):
    """S_θ(x, z, T, vx, vz, node_type) → 标量源项（物理单位）。

    · 输入内部标准化（in_mean/in_std buffer），输出反标准化
      （S = out_std·MLP(z) + out_mean），保证任意量纲下训练稳定。
    · 统计量 buffer 会随 state_dict 一起保存/恢复，checkpoint 自包含。
    """

    def __init__(self, in_dim=6, hidden=64, depth=3):
        super().__init__()
        self.in_dim, self.hidden, self.depth = in_dim, hidden, depth
        layers = []
        d = in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        layers += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*layers)

        # 标准化统计量（惰性填充，随 checkpoint 保存）
        self.register_buffer('in_mean', torch.zeros(in_dim))
        self.register_buffer('in_std', torch.ones(in_dim))
        self.register_buffer('out_mean', torch.zeros(1))
        self.register_buffer('out_std', torch.ones(1))

    @classmethod
    def from_state_dict(cls, sd):
        """从 state_dict 自动推断结构并构造（评估脚本加载 checkpoint 用）。

        为什么需要：评估时不该让用户手动传 --src_hidden/--src_depth 去"猜"
        训练时的结构（猜错就 size mismatch，实测踩过）。这里直接从权重形状读。
        """
        in_dim = int(sd['in_mean'].shape[0])
        # net 里 Linear 的顺序编号为 0,2,4,...（中间夹 SiLU），最后一个输出 1 维
        lin_idx = sorted({int(k.split('.')[1]) for k in sd
                          if k.startswith('net.') and k.endswith('.weight')})
        hidden = int(sd[f'net.{lin_idx[0]}.weight'].shape[0])
        depth = len(lin_idx) - 1
        net = cls(in_dim=in_dim, hidden=hidden, depth=depth)
        net.load_state_dict(sd)
        return net

    def forward(self, feat):
        """feat : (N,6) [x, z, T, vx, vz, node_type] → (N,) 物理单位源项"""
        z = (feat - self.in_mean) / self.in_std.clamp_min(1e-8)
        s = self.net(z).squeeze(-1)                    # (N,) 标准化输出
        return s * self.out_std + self.out_mean        # 反标准化到物理单位


# =====================================================================
# 二、数据集级统计量预估（训练前跑一次，秒级）
# =====================================================================

def precompute_source_stats(dataset_dir, split='train', dt=0.2,
                            rho=0.35, cp=1100.0, k=0.054, max_frames=60):
    """从数据集 H5 预估源项网络的输入/输出统计量（确定性，与 batch 无关）。

    做三件事：
      1. 对前 max_frames 个「帧对」计算真值积分能量残差 R_true（=源项目标），
         统计其均值/标准差 → out_mean / out_std
      2. 对参与特征 [x, z, T, vx, vz, node_type] 统计均值/标准差
         → in_mean / in_std
      3. 返回 dict（含 R_true 数组，供诊断/画图复用）

    只需 CPU 几秒（LSQ 梯度对 5066 节点毫秒级），训练前自动调用一次。
    """
    import h5py
    import os.path as osp
    import numpy as np

    h5_path = osp.join(dataset_dir, split + '.h5')
    assert os.path.isfile(h5_path), f'{h5_path} 不存在'
    with h5py.File(h5_path, 'r') as f:
        pos = torch.as_tensor(f['pos'][:], dtype=torch.float32)          # (N,2)
        node_type = torch.as_tensor(f['node_type'][:], dtype=torch.float32)
        edge_index = torch.as_tensor(f['edge_index'][:], dtype=torch.long)
        velocity = torch.as_tensor(f['velocity'][:], dtype=torch.float32)    # (T,N,2)
        temperature = torch.as_tensor(f['temperature'][:], dtype=torch.float32)  # (T,N)

    T_frames = velocity.shape[0]
    n = T_frames - 1 if max_frames is None else min(max_frames, T_frames - 1)
    nt = node_type.reshape(-1, 1)
    cache = {}

    S_list, feat_list = [], []
    for i in range(n):
        # 源项定义在「下一帧」状态上（与守恒残差评估口径一致）
        v_true = velocity[i + 1]                                   # (N,2)
        T_true = temperature[i + 1].reshape(-1, 1)                 # (N,1)
        dTdt = ((temperature[i + 1] - temperature[i]) / dt).reshape(-1, 1)
        gradT = lsq_gradient(T_true, edge_index, pos, cache=cache)[:, :, 0]
        S_list.append(integral_energy(v_true, T_true, dTdt, gradT,
                                      edge_index, pos, rho=rho, cp=cp, k=k,
                                      cache=cache))
        feat_list.append(torch.cat([pos, T_true, v_true, nt], dim=1))  # (N,6)

    S = torch.stack(S_list)            # (n,N)
    F_all = torch.stack(feat_list)     # (n,N,6)
    F = F_all.reshape(-1, 6)
    return {
        'in_mean': F.mean(dim=0).numpy(),
        'in_std': F.std(dim=0).clamp_min(1e-6).numpy(),
        'out_mean': float(S.mean()),
        'out_std': float(S.std().clamp_min(1e-6)),
        'S': S.numpy(),                # (n,N) 源项目标，供诊断/预训练复用
        'feat': F_all.numpy(),         # (n,N,6) 对应特征，供 SourceTerm.pretrain 复用
    }


# =====================================================================
# 三、可接入训练的源项约束模块
# =====================================================================

class SourceTerm(torch.nn.Module):
    """可学习源项约束：src_sup（监督）+ src_cons（守恒一致性）。

    参数
    ----
    dt, rho, cp, k   : 物理常数（与 ConservationResidual 同口径）
    w_sup            : 源项监督权重（S_θ(真值态) ≈ R_true）。0=关闭
    w_cons           : 守恒一致性权重（IntegralEnergy(预测态) ≈ S_θ(预测态)）。0=关闭
    hidden / depth   : 源项 MLP 宽度/深度（默认 64×3，参数量 ~1.3 万，显存可忽略）
    warmup_epochs    : λ 从 0 线性升到目标的过渡 epoch 数（同其他模块）
    norm_mode        : 'ema'（推荐，λ 为相对权重）/ 'none'
    robust           : 'huber'（推荐）/ 'none' / 'trimmed'
    min_degree       : 度数低于此值的节点不参与残差
    """

    def __init__(self, dt=0.2, rho=0.35, cp=1100.0, k=0.054,
                 w_sup=1.0, w_cons=0.0, hidden=64, depth=3,
                 warmup_epochs=5, norm_mode='ema', ema_decay=0.99,
                 robust='huber', huber_k=3.0, min_degree=2):
        super().__init__()
        self.dt = float(dt)
        self.rho = float(rho)
        self.cp = float(cp)
        self.k = float(k)
        self.w_sup = float(w_sup)
        self.w_cons = float(w_cons)
        self.warmup_epochs = int(warmup_epochs)
        self.norm_mode = str(norm_mode)
        self.ema_decay = float(ema_decay)
        self.robust = str(robust)
        self.huber_k = float(huber_k)
        self.min_degree = int(min_degree)

        self.net = SourceNet(hidden=hidden, depth=depth)
        self._cache = {}                       # 几何缓存（对偶单元 / M⁻¹）
        self._ema = {'sup': None, 'cons': None}
        self._delta_cache = {}
        self._stats_ready = False
        self.last_raw = {}
        self.last_node_res = {}                # 逐节点残差（诊断用，detach）

    # ---------------- 开关与调度 ----------------
    @property
    def enabled(self):
        return (self.w_sup > 0.0) or (self.w_cons > 0.0)

    def weight_scale(self, epoch):
        if self.warmup_epochs <= 0:
            return 1.0
        if epoch <= self.warmup_epochs:
            return 0.0
        return float(min((epoch - self.warmup_epochs) / float(self.warmup_epochs), 1.0))

    # ---------------- 统计量 ----------------
    def set_stats(self, in_mean, in_std, out_mean, out_std):
        """用 precompute_source_stats() 的结果设置标准化统计量（推荐）。"""
        with torch.no_grad():
            dev = self.net.in_mean.device
            self.net.in_mean.copy_(torch.as_tensor(in_mean, dtype=torch.float32).reshape(-1).to(dev))
            self.net.in_std.copy_(torch.as_tensor(in_std, dtype=torch.float32).reshape(-1).clamp_min(1e-6).to(dev))
            self.net.out_mean.fill_(float(out_mean))
            self.net.out_std.fill_(float(max(out_std, 1e-6)))
        self._stats_ready = True

    def _maybe_init_stats(self, feat, target):
        """兜底：未 set_stats 时从首个 batch 惰性初始化（N=5066 样本足够稳定）。"""
        if self._stats_ready:
            return
        with torch.no_grad():
            self.net.in_mean.copy_(feat.detach().mean(dim=0))
            self.net.in_std.copy_(feat.detach().std(dim=0).clamp_min(1e-6))
            self.net.out_mean.fill_(float(target.detach().mean()))
            self.net.out_std.fill_(float(target.detach().std().clamp_min(1e-6)))
        self._stats_ready = True

    # ---------------- 源项网络预训练（强烈推荐，秒级）----------------
    def pretrain(self, feat, target, steps=1500, lr=1e-3, batch_frames=8,
                 verbose=True, log_every=250):
        """在源项数据上**单独**预训练 S_θ，不经过主干网络（因此极快）。

        为什么必须单独预训练（2026-10-11 实测）：
          源项目标的方差 **99.4% 是空间静态结构**（0.6% 时间脉动），
          即 S 本质上是一张由喷口位置决定的"稳态放热地图"。
          若只在训练循环里跟着主干一起学，每个 epoch 只有 ~18 步梯度更新
          （受 MGN 前反向速度限制），10 个 epoch = 180 步远远不够——
          实测 src_sup 10 个 epoch 仅下降 2.9%，而单独预训练可在秒级完成同等步数。

        参数
        ----
        feat   : (n,N,6) 特征数组（precompute_source_stats(...)['feat']）
        target : (n,N)   源项目标（同函数的 ['S']）
        steps  : 预训练步数（默认 1500，CPU 上约 10~30 秒）
        lr     : 预训练学习率
        batch_frames : 每步随机取多少帧（帧内全部节点参与，保持空间覆盖）
        verbose/log_every : 打印进度与 in-sample R²
        """
        import numpy as np

        dev = self.net.in_mean.device
        F = torch.as_tensor(np.asarray(feat), dtype=torch.float32, device=dev)
        Y = torch.as_tensor(np.asarray(target), dtype=torch.float32,
                            device=dev).reshape(F.shape[0], -1)
        n = F.shape[0]
        if n == 0:
            return

        if not self._stats_ready:
            self.set_stats(F.reshape(-1, 6).mean(0).cpu().numpy(),
                           F.reshape(-1, 6).std(0).clamp_min(1e-6).cpu().numpy(),
                           float(Y.mean()), float(Y.std()))

        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        nbf = max(1, min(int(batch_frames), n))
        y_flat, f_flat = Y.reshape(-1), F.reshape(-1, 6)
        y_mean = y_flat.mean()

        for it in range(1, int(steps) + 1):
            idx = torch.randperm(n, device=dev)[:nbf]
            loss = ((self.net(F[idx].reshape(-1, 6)) - Y[idx].reshape(-1)) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if verbose and (it % log_every == 0 or it == 1):
                with torch.no_grad():
                    p = self.net(f_flat)
                    r2 = 1.0 - (((p - y_flat) ** 2).sum()
                                / ((y_flat - y_mean) ** 2).sum().clamp_min(1e-30))
                print(f'  [源项预训练] step {it:5d}/{steps}  MSE={float(loss):.3e}  '
                      f'R²(in-sample)={float(r2):.4f}', flush=True)
        return float(loss.detach().cpu())

    # ---------------- 归一化 / 鲁棒归约（与其他模块同语义）----------------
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
        if self.robust == 'huber':
            if name not in self._delta_cache:
                self._delta_cache[name] = self.huber_k * robust_scale(r)
            delta = self._delta_cache[name]
            a = r.abs()
            return torch.where(a <= delta, r ** 2, 2.0 * delta * a - delta ** 2).mean()
        # trimmed 不用于源项：目标本身是积分量，坏点已被面平均稀释
        return (r ** 2).mean()

    # ---------------- 特征构造 ----------------
    def _feat(self, pos, T, v, node_type):
        """[x, z, T, vx, vz, node_type] → (N,6)。顺序与 precompute_source_stats 严格一致。"""
        return torch.cat([pos, T, v, node_type.reshape(-1, 1)], dim=1)

    # ---------------- 前向 ----------------
    def forward(self, pred_change, v_cur, T_cur, graph, mask, epoch=0):
        """计算源项损失（监督 + 守恒一致性）。

        参数（物理单位）
        ----
        pred_change : (N,3)  模型预测变化量 [Δv(2) | ΔT(1)]（已反归一化）
        v_cur / T_cur : 当前速度 / 温度（物理单位，K）
        graph       : Data/Batch。需含 pos, edge_index，且 y = 下一帧真值
                      [v_next(2) | T_next(1)]（Kiln 数据集自带）
        mask        : (N,) bool 参与残差的流体节点
        epoch       : int（warmup 调度）

        返回 (total, raw, terms)，raw 含 'sup' / 'cons'（detach 标量）。
        """
        pos = graph.pos
        edge_index = graph.edge_index
        N = pos.shape[0]

        if self.min_degree > 1:
            deg = node_degree(edge_index, N)
            mask = mask & (deg >= self.min_degree)

        node_type = graph.x[:, 0].detach()
        dv = pred_change[:, 0:2]
        dT = pred_change[:, 2:3]
        v_next = v_cur + dv                      # 模型认为的下一帧速度
        T_next = T_cur + dT                      # 模型认为的下一帧温度
        dTdt = dT / self.dt

        raw = {}
        node_res = {}

        # ---- ① 源项监督：S_θ(真值下一帧态) ≈ R_true ----
        if self.w_sup > 0.0:
            v_true = graph.y[:, 0:2]                       # 下一帧真值速度
            T_true = graph.y[:, 2:3]                       # 下一帧真值温度 K
            dTdt_true = (T_true - T_cur) / self.dt
            gradT_true = lsq_gradient(T_true, edge_index, pos,
                                      cache=self._cache)[:, :, 0]
            R_true = integral_energy(v_true, T_true, dTdt_true, gradT_true,
                                     edge_index, pos, rho=self.rho, cp=self.cp,
                                     k=self.k, cache=self._cache)   # (N,) 缺失源项
            feat_true = self._feat(pos, T_true, v_true, node_type)
            self._maybe_init_stats(feat_true, R_true)
            S_at_true = self.net(feat_true)                # (N,)
            r_sup = S_at_true - R_true.squeeze(-1)
            node_res['sup'] = r_sup.detach()
            raw['sup'] = self._reduce('sup', r_sup[mask])

        # ---- ② 守恒一致性：IntegralEnergy(预测态) ≈ S_θ(预测态) ----
        if self.w_cons > 0.0:
            if not self._stats_ready:
                # 只开 cons 时的兜底初始化（用真值目标估计量纲）
                v_true = graph.y[:, 0:2]
                T_true = graph.y[:, 2:3]
                self._maybe_init_stats(
                    self._feat(pos, T_true, v_true, node_type),
                    torch.zeros(1, device=pos.device))
            gradT_pred = lsq_gradient(T_next, edge_index, pos,
                                      cache=self._cache)[:, :, 0]
            R_pred = integral_energy(v_next, T_next, dTdt, gradT_pred,
                                     edge_index, pos, rho=self.rho, cp=self.cp,
                                     k=self.k, cache=self._cache)
            S_at_pred = self.net(self._feat(pos, T_next, v_next, node_type))
            r_cons = R_pred - S_at_pred
            node_res['cons'] = r_cons.detach()
            raw['cons'] = self._reduce('cons', r_cons[mask])

        # ---- 加权求和（warmup + EMA 归一化）----
        scale = self.weight_scale(epoch)
        terms = {}
        for name, r in raw.items():
            w = self.w_sup if name == 'sup' else self.w_cons
            terms[name] = w * scale * self._normalize(name, r)

        total = sum(terms.values()) if terms else torch.zeros((), device=pos.device)
        self.last_raw = {k: float(v.detach().cpu()) for k, v in raw.items()}
        self.last_node_res = node_res
        return total, {k: v.detach() for k, v in raw.items()}, terms

    # ---------------- 辅助 ----------------
    def describe(self):
        if not self.enabled:
            return '可学习源项: 关闭'
        parts = []
        if self.w_sup > 0:
            parts.append(f'sup={self.w_sup:.1e}')
        if self.w_cons > 0:
            parts.append(f'cons={self.w_cons:.1e}')
        n_par = sum(p.numel() for p in self.net.parameters())
        return (f'可学习源项: 开启 [{" ".join(parts)}] '
                f'MLP({n_par}参数) warmup={self.warmup_epochs}ep '
                f'norm={self.norm_mode} robust={self.robust}')

    def source_field_at(self, pos, v, T, node_type):
        """同上，但显式传 pos（推荐接口）。"""
        with torch.no_grad():
            feat = self._feat(pos, T, v, node_type)
            if not self._stats_ready:
                self._maybe_init_stats(feat, torch.zeros(1, device=pos.device))
            return self.net(feat)

    def ema_state(self):
        return {k: (None if v is None else float(v.cpu()))
                for k, v in self._ema.items()}

    def snapshot_ema(self):
        return {k: (None if v is None else v.detach().clone())
                for k, v in self._ema.items()}

    def restore_ema(self, snap):
        self._ema = {k: (None if v is None else v.detach().clone())
                     for k, v in snap.items()}
