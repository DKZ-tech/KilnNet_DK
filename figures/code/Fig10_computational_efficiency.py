# -*- coding: utf-8 -*-
"""
Fig10_computational_efficiency.py —— 图 10 计算效率：代理模型 vs 三维全窑 CFD
=============================================================================
输出：../Fig10_computational_efficiency.png / .pdf

  (a) 单个物理时间步（Δt = 0.2 s）的墙钟耗时，对数坐标
  (b) 实时因子（墙钟 / 物理时间），红线为 real-time = 1

设计原则：只保留两个"互不重复"的比较轴——绝对耗时与实时可行性。
整条序列的加速比与单步完全相同（同一条 517 帧），不另设面板；
对比条件以两行小字脚注给出，不占版面。

数据：result/benchmark/speed_v100_A5_s42_cuda.json（benchmark_speed.py 生成）

运行：
    python Fig10_computational_efficiency.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np                                                     # noqa: E402
import matplotlib.pyplot as plt                                        # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter, FuncFormatter  # noqa: E402

from _common import (C_BLUE, C_GREY, DOUBLE_W, PROJECT_ROOT,          # noqa: E402
                     axis_arrows, panel, save, setup_style)

BENCH = os.path.join(PROJECT_ROOT, 'result', 'benchmark',
                     'speed_v100_A5_s42_cuda.json')


def _fmt_time(sec):
    if sec < 1e-3:
        return f'{sec * 1e6:.0f} µs'
    if sec < 1.0:
        return f'{sec * 1e3:.1f} ms'
    if sec < 100:
        return f'{sec:.2f} s'
    if sec < 600:
        return f'{sec:.1f} s'
    if sec < 36000:
        return f'{sec / 60:.1f} min'
    return f'{sec / 3600:.2f} h'


def _fmt_factor(v):
    if v >= 100:
        return f'{v:,.0f}×'
    if v >= 1:
        return f'{v:.1f}×'
    return f'{v:.3f}×'


def _log_time_axis(ax, vmin):
    ax.set_xscale('log')
    ax.set_xlim(vmin, 3e3)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda v, _: {0.01: '10 ms', 1: '1 s',
                                    100: '100 s'}.get(v, '')))
    ax.xaxis.set_major_locator(FixedLocator([0.01, 1, 100]))


def main():
    setup_style()
    with open(BENCH, 'r', encoding='utf-8') as f:
        D = json.load(f)

    step_cfd = float(D['sec_per_step_cfd'])
    step_mod = float(D['step_ms']) / 1000.0        # step_ms 是毫秒
    rtf_cfd = float(D['cfd_realtime_factor'])
    rtf_mod = float(D['model_realtime_factor'])
    speedup = float(D['speedup_per_step'])
    seq_cfd_h = float(D['time_full_sequence_cfd_s']) / 3600.0
    seq_mod_s = float(D['time_full_sequence_model_s'])
    gpu_short = 'V100'
    n_cells = 157428
    n_nodes = int(D['device']['n_nodes'])
    n_frames = int(D['n_frames'])
    dt = float(D['dt'])

    fig = plt.figure(figsize=(DOUBLE_W, 3.05))
    gs = fig.add_gridspec(1, 2, wspace=0.62, left=0.105, right=0.972,
                          top=0.845, bottom=0.300)
    ax1, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])

    xpos = np.array([0.0, 1.0])
    lbl = ['CFD\n(3D full kiln)', 'Surrogate\n(2D section)']
    cols = [C_GREY, C_BLUE]

    def _vbar(ax, vals, ylim, ymajor, fmt, fmt_tick, ylabel, title, letter,
              label_dx=(0.0, 0.0)):
        ax.bar(xpos, np.array(vals), bottom=ylim[0], width=0.48,
               color=cols, edgecolor='none')
        for xi, v, c, dx in zip(xpos, vals, ['#222222', C_BLUE], label_dx):
            ax.text(xi + dx, v * 1.45, fmt(v), ha='center', va='bottom',
                    fontsize=7.4, fontweight='bold', color=c)
        ax.set_yscale('log')
        ax.set_ylim(*ylim)
        ax.set_xlim(-0.62, 1.62)
        ax.set_xticks(xpos)
        ax.set_xticklabels(lbl, fontsize=7.0)
        ax.yaxis.set_major_locator(FixedLocator(ymajor))
        ax.yaxis.set_major_formatter(FuncFormatter(fmt_tick))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis='y', labelsize=6.8)
        ax.set_ylabel(ylabel, fontsize=7.5)
        ax.set_title(title, fontsize=7.5, pad=6)
        ax.grid(axis='y', color='#ECECEC', lw=0.5)
        ax.set_axisbelow(True)
        axis_arrows(ax)
        panel(ax, letter)

    # ---------------- (a) 单步墙钟耗时 ----------------
    _vbar(ax1, [step_cfd, step_mod], (4e-3, 4e3),
          [1e-2, 1e-1, 1, 10, 100, 1000],
          _fmt_time,
          lambda v, _: {0.01: '10 ms', 0.1: '0.1', 1: '1 s', 10: '10',
                        100: '100 s', 1000: '1000'}.get(v, ''),
          'Wall time per step (s, log)',
          f'single step,  $\\Delta t$ = {dt:.1f} s', 'a')
    # 加速比用双箭头跨接两根柱，直接指出"谁比谁快"
    ax1.annotate('', xy=(0.24, step_mod * 3.0), xytext=(0.24, step_cfd),
                 arrowprops=dict(arrowstyle='<->', lw=0.9, color=C_BLUE,
                                 shrinkA=1, shrinkB=1))
    ax1.text(0.30, np.sqrt(step_mod * step_cfd), f'{speedup:,.0f}×',
             fontsize=8.5, fontweight='bold', color=C_BLUE,
             ha='left', va='center',
             bbox=dict(boxstyle='round,pad=0.16', fc='white', ec='none'))

    # ---------------- (b) 实时因子 ----------------
    _vbar(ax2, [rtf_cfd, rtf_mod], (2e-2, 4e3),
          [0.1, 1, 10, 100, 1000],
          _fmt_factor,
          lambda v, _: {0.1: '0.1', 1: '1', 10: '10',
                        100: '100', 1000: '1000'}.get(v, ''),
          'Real-time factor\n(computation time / simulated time)',
          'real-time capability', 'b',
          label_dx=(0.0, -0.58))
    ax2.axhline(1.0, color='#C1272D', lw=0.9, zorder=5)
    ax2.text(1.56, 1.15, 'real time', fontsize=6.4, color='#C1272D',
             ha='right', va='bottom')
    # "快于实时"的说明：用竖箭头从代理柱顶指到 real-time 线，文字放在箭头右侧，
    # 避开柱顶的数值标签（两者若都居中会重叠）
    ax2.annotate('', xy=(1.0, 1.0), xytext=(1.0, rtf_mod * 1.9),
                 arrowprops=dict(arrowstyle='<->', lw=0.9, color=C_BLUE,
                                 shrinkA=1, shrinkB=1))
    ax2.text(1.13, np.sqrt(rtf_mod * 1.0), f'{1 / rtf_mod:.1f}× faster\nthan real time',
             fontsize=6.6, fontweight='bold', color=C_BLUE,
             ha='left', va='center')

    # ---------------- 脚注（两行小字，替代原大说明框） ----------------
    note1 = (f'CFD: 3D full kiln, {n_cells:,} cells, 7 MPI ranks;  '
             f'217.6 s = median per-step interval incl. 155 MB/frame export (upper bound).')
    note2 = (f'Surrogate: 2D centre section, {n_nodes:,} nodes, '
             f'{D["device"]["params"] / 1e6:.2f} M parameters; '
             f'23.9 ms end-to-end on {gpu_short}; full {n_frames}-frame transient '
             f'{seq_cfd_h:.2f} h → {seq_mod_s:.2f} s. '
             f'The {speedup:,.0f}× combines model speed with the 3D→2D reduction.')
    fig.text(0.012, 0.135, note1, fontsize=5.9, va='top', ha='left', color='#444444')
    fig.text(0.012, 0.072, note2, fontsize=5.9, va='top', ha='left', color='#444444')

    save(fig, 'Fig10_computational_efficiency')


if __name__ == '__main__':
    main()
