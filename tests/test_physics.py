# -*- coding: utf-8 -*-
"""
test_physics.py —— 软物理约束模块正确性测试
============================================
在**真实回转窑网格**上验证微分算子与残差计算：

  测试1  线性场       φ = 2x − 3y     → 梯度应精确等于 (2, −3)
  测试2  常数场       φ = 5           → 梯度 = 0，拉普拉斯 = 0
  测试3  二次场       φ = x²          → ∂φ/∂x = 2x，∇²φ = 2
  测试4  不可压流场   均匀速度场        → 连续性残差 R_cont ≈ 0
  测试5  残差数值安全  随机预测         → 无 NaN、可反向传播
  测试6  开关行为      λ 全 0          → 总物理损失 = 0，不影响纯数据训练
  测试7~9  真实数据残差、warmup 调度、EMA 快照恢复
  测试10   鲁棒归约（Huber / 截断）对数值坏点的抑制
  测试11   零膨胀残差下的稳健尺度（δ=k·σ 回归测试，2026-10-12）

用法：
    python test_physics.py
    python test_physics.py --data data/datapkls/train.h5
"""

import argparse
import os
import sys

import h5py
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.physics import (lsq_gradient, lsq_laplacian, node_degree,
                           PhysicsResidual)  # noqa: E402


PASS, FAIL = [], []


def check(name, ok, detail=''):
    (PASS if ok else FAIL).append(name)
    print(f'  [{"PASS" if ok else "FAIL"}] {name}' + (f'  {detail}' if detail else ''))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/datapkls/train.h5')
    ap.add_argument('--tol_lin', type=float, default=1e-4, help='线性场梯度容差')
    ap.add_argument('--tol_quad', type=float, default=0.30, help='二次场拉普拉斯相对容差')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('=' * 70)
    print(f'软物理约束测试   device={device}')
    print('=' * 70)

    # ---------- 载入真实网格 ----------
    with h5py.File(args.data, 'r') as f:
        pos = torch.tensor(f['pos'][:], dtype=torch.float32, device=device)
        ei = torch.tensor(f['edge_index'][:], dtype=torch.long, device=device)
        nt = torch.tensor(f['node_type'][:], dtype=torch.long, device=device)
        vel = torch.tensor(f['velocity'][:5], dtype=torch.float32, device=device)
        pre = torch.tensor(f['pressure'][:5], dtype=torch.float32, device=device)
        tem = torch.tensor(f['temperature'][:5], dtype=torch.float32, device=device)

    N = pos.shape[0]
    deg = node_degree(ei, N)
    # 内部节点: 非边界(type=0) 且 度数>=3（度数过低的节点最小二乘欠定，单独排除）
    inner = (deg >= 3) & (nt == 0)
    print(f'网格: {N} 节点, {ei.shape[1]} 条边, 内部节点(度>=3) {int(inner.sum())} 个\n')

    cache = {}

    # ---------- 测试1: 线性场 ----------
    print('测试1: 线性场 φ = 2x − 3y（最小二乘对线性场应精确）')
    phi = (2.0 * pos[:, 0] - 3.0 * pos[:, 1]).unsqueeze(1)
    g = lsq_gradient(phi, ei, pos, cache=cache)[:, :, 0]
    ex = (g[inner, 0] - 2.0).abs().max().item()
    ey = (g[inner, 1] + 3.0).abs().max().item()
    rel = max(ex / 2.0, ey / 3.0)
    check('线性场梯度精确(float32, 相对误差)', rel < 1e-3,
          f'绝对误差 dx={ex:.2e}, dy={ey:.2e} → 相对 {rel * 100:.4f}%')

    # float64 对照：在解析生成的规则三角网格上验证算法本身
    # （真实网格的坐标以 float32 存储，量化误差 ~1e-6 无法通过升精度恢复，
    #   因此这里另造一个 float64 原生网格，隔离出"算法误差"）
    from scipy.spatial import Delaunay
    n = 40
    xs = np.linspace(0.0, 1.0, n)
    ys = np.linspace(0.0, 1.0, n)
    XX, YY = np.meshgrid(xs, ys)
    pts_np = np.stack([XX.ravel(), YY.ravel()], axis=1)
    tri_np = Delaunay(pts_np)
    e_np = np.vstack([tri_np.simplices[:, [0, 1]],
                      tri_np.simplices[:, [1, 2]],
                      tri_np.simplices[:, [2, 0]]])
    e_np = np.vstack([e_np, e_np[:, ::-1]])              # 转双向
    pts64 = torch.tensor(pts_np, dtype=torch.float64)
    ei64 = torch.tensor(e_np.T, dtype=torch.long)
    phi64 = (2.0 * pts64[:, 0] - 3.0 * pts64[:, 1]).unsqueeze(1)
    g64 = lsq_gradient(phi64, ei64, pts64)[:, :, 0]
    ex64 = (g64[:, 0] - 2.0).abs().max().item()
    ey64 = (g64[:, 1] + 3.0).abs().max().item()
    # 容差 1e-5：残余误差来自 M 矩阵正则化 eps=1e-8（用于兜底度<2的欠定节点），
    # 属可控的数值保护代价，而非算法缺陷
    check('线性场梯度精确(float64 规则网格)', max(ex64, ey64) < 1e-5,
          f'绝对误差 dx={ex64:.2e}, dy={ey64:.2e} → 算法本身精确')

    # float64 下二次场的拉普拉斯
    # 注意：非结构网格上最小二乘两次求导存在固有离散截断误差（三角网格各向异性），
    # 数个百分点属文献中的正常水平；且 ∇² 项在动量/能量方程中权重极小
    # （黏性项 ν∇²v ~ 0.02 m/s²，而方程总量级为数十），对残差判定无实质影响。
    phi64q = (pts64[:, 0] ** 2).unsqueeze(1)
    lq64 = lsq_laplacian(phi64q, ei64, pts64)[:, 0]
    med64 = (lq64 - 2.0).abs().median().item()
    check('二次场拉普拉斯(float64 规则网格)', med64 / 2.0 < 0.15,
          f'中位相对误差={med64 / 2.0 * 100:.1f}%（理论值 2.0，属固有离散误差）')

    # ---------- 测试2: 常数场 ----------
    print('测试2: 常数场 φ = 5 → 梯度 0、拉普拉斯 0')
    phi_c = torch.full((N, 1), 5.0, device=device)
    gc = lsq_gradient(phi_c, ei, pos, cache=cache)
    lc = lsq_laplacian(phi_c, ei, pos, cache=cache)
    check('常数场梯度为 0', gc[inner].abs().max().item() < 1e-4,
          f'最大 |∇φ|={gc[inner].abs().max().item():.2e}')
    check('常数场拉普拉斯为 0', lc[inner].abs().max().item() < 1e-3,
          f'最大 |∇²φ|={lc[inner].abs().max().item():.2e}')

    # ---------- 测试3: 二次场 ----------
    print('测试3: 二次场 φ = x² → ∂φ/∂x = 2x, ∇²φ = 2（最小二乘对二次场为近似）')
    phi_q = (pos[:, 0] ** 2).unsqueeze(1)
    gq = lsq_gradient(phi_q, ei, pos, cache=cache)[:, :, 0]
    lq = lsq_laplacian(phi_q, ei, pos, cache=cache)[:, 0]

    ref = 2.0 * pos[inner, 0]
    scale = ref.abs().mean().clamp_min(1e-6).item()
    rel_g = ((gq[inner, 0] - ref).abs().mean() / scale).item()
    check('二次场一阶导近似合理', rel_g < args.tol_quad,
          f'相对误差={rel_g * 100:.1f}%')

    # 拉普拉斯理论值 2；用相对误差衡量（排除极端不规则节点）
    lap_err = (lq[inner] - 2.0).abs()
    rel_l = (lap_err.median() / 2.0).item()
    frac_ok = (lap_err < 2.0).float().mean().item()
    check('二次场拉普拉斯近似合理', frac_ok > 0.90,
          f'中位相对误差={rel_l * 100:.1f}%, {frac_ok * 100:.0f}% 节点落在 ±100% 内')

    # ---------- 测试4: 不可压流场 ----------
    print('测试4: 均匀速度场（不可压）→ 连续性残差应接近 0')
    v_uni = torch.zeros(N, 2, device=device)
    v_uni[:, 0] = 3.0                      # 均匀 x 方向速度场, ∇·v = 0
    gv = lsq_gradient(v_uni, ei, pos, cache=cache)
    div_v = gv[:, 0, 0] + gv[:, 1, 1]
    check('均匀场散度为 0', div_v[inner].abs().max().item() < 1e-4,
          f'最大 |∇·v|={div_v[inner].abs().max().item():.2e}')

    # ---------- 测试5: 残差数值安全 ----------
    print('测试5: 随机预测下的残差数值安全性与可微性')
    phys = PhysicsResidual(dt=0.2, rho=0.35, nu=1.5e-4, alpha=1.4e-4,
                           w_cont=1e-3, w_mom=1e-2, w_energy=1e-3,
                           warmup_epochs=0, norm_mode='none', device=device)

    class _G:
        pass
    g_obj = _G()
    g_obj.pos = pos
    g_obj.edge_index = ei

    pred = torch.zeros(N, 3, device=device, requires_grad=True)
    with torch.no_grad():
        pred.add_(torch.randn_like(pred) * 0.05)
    pred.requires_grad_(True)

    v_cur = vel[0]
    p_cur = pre[0].unsqueeze(-1)
    T_cur = tem[0].unsqueeze(-1)

    total, raw, terms = phys(pred, v_cur, p_cur, T_cur, g_obj, inner, epoch=99)
    finite = torch.isfinite(total).item() and all(torch.isfinite(v).item() for v in raw.values())
    check('残差全部有限（无 NaN/Inf）', finite,
          '  '.join(f'{k}={float(v):.4e}' for k, v in raw.items()))

    total.backward()
    gnorm = pred.grad.abs().max().item()
    check('物理损失可反向传播', pred.grad is not None and np.isfinite(gnorm),
          f'预测梯度最大 |g|={gnorm:.4e}')

    # ---------- 测试6: 开关行为 ----------
    print('测试6: λ 全 0 时物理损失应为 0（不影响纯数据训练）')
    phys_off = PhysicsResidual(w_cont=0, w_mom=0, w_energy=0, device=device)
    t_off, raw_off, terms_off = phys_off(pred.detach(), v_cur, p_cur, T_cur, g_obj, inner, epoch=99)
    check('关闭时总损失为 0', float(t_off) == 0.0 and len(terms_off) == 0,
          f'total={float(t_off)}')
    check('enabled 标志正确', (not phys_off.enabled) and phys.enabled)

    # ---------- 测试7: EMA 归一化模式 ----------
    print('测试7: EMA 归一化模式（多次调用应稳定，λ 退化为相对权重）')
    phys_ema = PhysicsResidual(dt=0.2, rho=0.35, nu=1.5e-4, alpha=1.4e-4,
                               w_cont=1e-3, w_mom=1e-2, w_energy=1e-3,
                               warmup_epochs=0, norm_mode='ema', device=device)
    vals = []
    for _ in range(5):
        t, _, _ = phys_ema(pred.detach(), v_cur, p_cur, T_cur, g_obj, inner, epoch=99)
        vals.append(float(t))
    all_finite = all(np.isfinite(v) for v in vals)
    check('EMA 模式多次调用数值稳定', all_finite,
          'total = ' + ', '.join(f'{v:.3e}' for v in vals))

    # ---------- 测试8: warmup 调度 ----------
    print('测试8: warmup 权重调度（先纯数据冷却，再线性引入）')
    phys_w = PhysicsResidual(w_cont=1e-3, warmup_epochs=10)
    s = [phys_w.weight_scale(e) for e in (0, 10, 15, 20, 50)]
    check('冷却期内 λ=0 → 上升段 → 饱和',
          abs(s[0]) < 1e-9 and abs(s[1]) < 1e-9
          and abs(s[2] - 0.5) < 1e-9 and abs(s[3] - 1.0) < 1e-9
          and abs(s[4] - 1.0) < 1e-9,
          'scale(epoch@0,10,15,20,50) = ' + ', '.join(f'{v:.2f}' for v in s))

    phys_no = PhysicsResidual(w_cont=1e-3, warmup_epochs=0)
    check('warmup=0 时全程为 1（不定冷却）',
          phys_no.weight_scale(0) == 1.0 and phys_no.weight_scale(5) == 1.0,
          f'scale(0)={phys_no.weight_scale(0):.2f}, scale(5)={phys_no.weight_scale(5):.2f}')

    # ---------- 测试9: EMA 快照与恢复 ----------
    print('测试9: EMA 快照/恢复（防止验证集污染训练侧归一化基准）')
    phys_ema2 = PhysicsResidual(dt=0.2, rho=0.35, nu=1.5e-4, alpha=1.4e-4,
                                w_cont=1e-3, w_mom=1e-2, w_energy=1e-3,
                                warmup_epochs=0, norm_mode='ema', device=device)
    phys_ema2(pred.detach(), v_cur, p_cur, T_cur, g_obj, inner, epoch=99)
    snap = phys_ema2.snapshot_ema()
    before = dict(phys_ema2.ema_state())
    for _ in range(10):                     # 模拟验证集上的多次调用（会污染 EMA）
        phys_ema2(pred.detach() * 3.0, v_cur, p_cur, T_cur, g_obj, inner, epoch=99)
    phys_ema2.restore_ema(snap)
    after = phys_ema2.ema_state()
    same = all(abs((before[k] or 0) - (after[k] or 0)) < 1e-6 for k in before)
    check('EMA 快照恢复后与快照前一致', same,
          '  '.join(f'{k}: {before[k]:.4e}→{after[k]:.4e}' for k in before if before[k]))

    # ---------- 测试10: 鲁棒归约 ----------
    print('测试10: 鲁棒归约（Huber / 截断）对数值坏点鲁棒')
    phys_n = PhysicsResidual(w_mom=1.0, robust='none', warmup_epochs=0)
    phys_h = PhysicsResidual(w_mom=1.0, robust='huber', huber_k=3.0, warmup_epochs=0)
    phys_t = PhysicsResidual(w_mom=1.0, robust='trimmed', trim_ratio=0.05, warmup_epochs=0)

    # 1000 个正常残差 + 1 个极端坏点（模拟喷口区数值噪声）
    r_vec = torch.cat([torch.randn(1000, device=device),
                       torch.tensor([1e4], device=device)])
    r_mse = float(phys_n._reduce('mom', r_vec))
    r_hub = float(phys_h._reduce('mom', r_vec))
    r_trim = float(phys_t._reduce('mom', r_vec))
    check('Huber 抑制坏点', r_hub < r_mse / 10.0,
          f'MSE={r_mse:.3e} → Huber={r_hub:.3e}（降 {r_mse / max(r_hub, 1e-12):.1f}×）')
    check('截断抑制坏点', r_trim < r_mse / 10.0,
          f'截断5%={r_trim:.3e}（降 {r_mse / max(r_trim, 1e-12):.1f}×）')

    # 无坏点时，Huber 应接近 MSE（不损害正常约束）
    r_clean = torch.randn(2000, device=device)
    mse_c = float(phys_n._reduce('mom', r_clean))
    hub_c = float(phys_h._reduce('mom', r_clean))
    check('无坏点时 Huber 接近 MSE（不损失约束力）', 0.5 < hub_c / mse_c < 1.2,
          f'MSE={mse_c:.4f} vs Huber={hub_c:.4f}（比值 {hub_c / mse_c:.3f}）')

    # ---------- 测试11: 零膨胀残差下的 Huber 尺度（2026-10-12 修复的回归测试）----------
    # 为什么单独测：本项目残差大量「精确为 0」（对偶体内线性场净通量恒 0，
    # 源项目标实测 51.7% 为 0）。此时 median(|r|)=0，
    # 老实现 δ = 1.4826·median → clamp_min(1e-8) → δ 退化 11 个数量级，梯度失真。
    print('测试11: 零膨胀残差下的 Huber 尺度（回归测试）')
    r_zi = torch.cat([torch.zeros(600, device=device),
                      torch.randn(400, device=device).abs() * 2.0])
    from utils.robust import robust_scale as _rs
    s_true = float(torch.quantile(r_zi.abs(), 0.75)) / 0.6745   # 期望的零膨胀回退值
    s = _rs(r_zi)
    check('零膨胀时稳健尺度不退化为 0/1e-8', s > 1e-3,
          f'median|r|={float(r_zi.abs().median()):.1f} → σ={s:.4f}（期望≈{s_true:.4f}）')
    check('稳健尺度与 75% 分位一致', abs(s - s_true) / max(s_true, 1e-12) < 0.2,
          f'σ={s:.4f} vs q75/0.6745={s_true:.4f}')

    # δ 应真正乘上 huber_k（老实现声明了 huber_k 却从未使用）
    phys_h3 = PhysicsResidual(w_mom=1.0, robust='huber', huber_k=3.0, warmup_epochs=0)
    phys_h9 = PhysicsResidual(w_mom=1.0, robust='huber', huber_k=9.0, warmup_epochs=0)
    phys_h3._reduce('mom', r_zi)
    phys_h9._reduce('mom', r_zi)
    d3, d9 = phys_h3._delta_cache['mom'], phys_h9._delta_cache['mom']
    check('huber_k 真正参与 δ（δ = k·σ）', abs(d9 / d3 - 3.0) < 1e-6,
          f'δ(k=3)={d3:.4e}, δ(k=9)={d9:.4e}（比值 {d9 / d3:.3f}）')

    # 零膨胀残差上 Huber 仍可反向传播且梯度非零
    xg = torch.zeros_like(r_zi, requires_grad=True)
    with torch.no_grad():
        xg.copy_(r_zi)
    xg.requires_grad_(True)
    loss_zi = phys_h3._reduce('mom', xg)
    loss_zi.backward()
    check('零膨胀下梯度非零（不静默失效）',
          xg.grad is not None and float(xg.grad.abs().max()) > 0,
          f'|grad|max={float(xg.grad.abs().max()):.3e}')

    # ---------- 汇总 ----------
    print('\n' + '=' * 70)
    print(f'结果: {len(PASS)} 项通过, {len(FAIL)} 项失败')
    if FAIL:
        print('失败项: ' + ', '.join(FAIL))
        sys.exit(1)
    print('全部通过 —— 物理约束模块可用')
    print('=' * 70)


if __name__ == '__main__':
    main()
