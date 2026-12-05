# -*- coding: utf-8 -*-
"""
Fig09_residual_comparison_v2.py -- corrected Table 7 / Figure 9 (unit-consistent)
===================================================================================
Supersedes recompute_table4.py and Fig2_pointwise_vs_conservation.py, which
compared the pointwise residual (units 1/s) against the RAW, unnormalized
control-volume flux sum R_i (units m^2/s, per Eq. 5) under a shared "s^-1"
label, and included the ~49% of interior nodes with no valid control-volume
triangle (R_i = 0 structurally, not physically) in the same statistics. That
produced the now-withdrawn "490x / 3389x" reduction and "96.5% -> 67.1%"
concentration claims.

This script:
  1. Restricts every statistic and every figure panel to the 2,213 interior
     nodes that actually have >=1 valid dual-cell triangle (V_i > 0).
  2. Reports the control-volume residual as R_i / V_i (units 1/s), the only
     form that is dimensionally comparable to the pointwise residual.
  3. Uses the same 20 uniformly-sampled reference-CFD frame pairs as the
     original recompute_table4.py (load_data(frames=20)), same interior-node
     definition (degree>=3 & node_type==0, 4,343 nodes total).
  4. Node ranking for the top-5% concentration share: nodes are ranked by
     squared per-node residual (same convention as the original Fig2c), in
     strictly descending order; ties broken by node index (stable sort);
     the "top 5%" cutoff is floor(0.05 * n_valid) nodes, n_valid=2,213 ->
     110 nodes. Temporal aggregation: per-node residual is first averaged
     (plain mean, not RMS) across the 20 frames, then squared for the
     concentration-share computation and ranking (identical order of
     operations to the original script: mean-over-frames, then analysis).

Outputs:
  - Printed, markdown-ready replacement rows for Table 7.
  - Fig09_pointwise_vs_conservation.png / .pdf (overwrites the figure path
    referenced by manuscript_en.md; the pre-existing file is archived first
    by run_and_archive() below, not overwritten silently).
  - Fig09_residual_comparison_v2_stats.json: the full underlying numbers,
    for traceability.

Run:
    python Fig09_residual_comparison_v2.py
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np                                                     # noqa: E402
import matplotlib.pyplot as plt                                        # noqa: E402
import matplotlib.colors as mcolors                                    # noqa: E402
from matplotlib.collections import PolyCollection                      # noqa: E402

from _common import (C_BLUE, C_VERM, C_GREY, DOUBLE_W, FIG_DIR,        # noqa: E402
                     axis_arrows, grid_y, kiln_cells, load_data, panel,
                     save, setup_style, to_t)
from utils.physics import lsq_gradient, node_degree                    # noqa: E402
from utils.conservation import build_dual, integral_continuity         # noqa: E402


def compute_stats():
    D = load_data(frames=20)
    pos = D['pos']
    ei = to_t(D['ei'])
    nt = to_t(D['nt'])
    pos_t = to_t(pos)

    interior = ((node_degree(ei, pos.shape[0]) >= 3) & (nt == 0)).numpy()
    dual = build_dual(pos_t, ei)
    V = dual['V'].squeeze(-1).numpy()          # (N,) dual-cell area; 0 = untouched
    touched = V > 0
    valid = interior & touched                  # the 2,213-node comparison set
    n_interior = int(interior.sum())
    n_valid = int(valid.sum())

    cache = {}
    pw_frames, iv_raw_frames = [], []
    for t in D['idx']:
        if t + 1 >= D['vel'].shape[0]:
            continue
        v = to_t(D['vel'][t + 1])
        g = lsq_gradient(v, ei, pos_t, cache=cache)
        pw_frames.append(np.abs((g[:, 0, 0] + g[:, 1, 1]).numpy()))
        iv_raw_frames.append(np.abs(integral_continuity(v, ei, pos_t, cache=cache).numpy()))

    pw_mean_field = np.mean(pw_frames, axis=0)              # (N,) 1/s, all nodes
    iv_raw_mean_field = np.mean(iv_raw_frames, axis=0)      # (N,) m^2/s, all nodes
    with np.errstate(divide='ignore', invalid='ignore'):
        iv_norm_mean_field = np.where(V > 0, iv_raw_mean_field / np.maximum(V, 1e-300), np.nan)

    pw_v = pw_mean_field[valid]
    iv_raw_v = iv_raw_mean_field[valid]
    iv_norm_v = iv_norm_mean_field[valid]

    def top5_share(x):
        s = np.sort(x ** 2)[::-1]
        k = max(1, int(np.floor(0.05 * len(s))))
        return 100.0 * s[:k].sum() / s.sum(), k

    pw_top5, k_top5 = top5_share(pw_v)
    iv_top5, _ = top5_share(iv_norm_v)

    stats = dict(
        n_interior=n_interior, n_valid=n_valid, n_untouched=n_interior - n_valid,
        coverage_pct=100.0 * n_valid / n_interior,
        n_frames=len(D['idx']),
        top5_node_count=k_top5,
        pointwise_mean=float(pw_v.mean()), pointwise_median=float(np.median(pw_v)),
        cv_raw_mean=float(iv_raw_v.mean()), cv_raw_median=float(np.median(iv_raw_v)),
        cv_norm_mean=float(iv_norm_v.mean()), cv_norm_median=float(np.median(iv_norm_v)),
        pointwise_top5_pct=float(pw_top5), cv_norm_top5_pct=float(iv_top5),
    )
    fields = dict(pos=pos, ei=D['ei'], nt=D['nt'], valid=valid, interior=interior,
                  pw_field=pw_mean_field, iv_norm_field=iv_norm_mean_field)
    return stats, fields


def print_table(stats):
    print(f"样本: {stats['n_frames']} 帧 x {stats['n_valid']} 个有效内部节点 "
          f"(共 {stats['n_interior']} 个内部节点, 覆盖率 {stats['coverage_pct']:.2f}%, "
          f"{stats['n_untouched']} 个无有效对偶体)\n")
    print('| Statistic | Pointwise | Area-normalized control-volume |')
    print('| --- | --- | --- |')
    print(f"| Mean (s$^{{-1}}$) | {stats['pointwise_mean']:.4f} | {stats['cv_norm_mean']:.3f} |")
    print(f"| Median (s$^{{-1}}$) | {stats['pointwise_median']:.4f} | {stats['cv_norm_median']:.3f} |")
    print(f"| Share from top 5% of nodes ({stats['top5_node_count']} nodes) | "
          f"{stats['pointwise_top5_pct']:.1f}% | {stats['cv_norm_top5_pct']:.1f}% |")
    print(f"\n(raw, unnormalized control-volume flux for reference, NOT directly "
          f"comparable in units: mean={stats['cv_raw_mean']:.6f} m^2/s, "
          f"median={stats['cv_raw_median']:.2e} m^2/s)")


def make_figure(fields):
    setup_style()
    pos, ei, nt = fields['pos'], fields['ei'], fields['nt']
    valid = fields['valid']
    pw = fields['pw_field']
    ivn = fields['iv_norm_field']

    rings, (xd, zd) = kiln_cells(pos[:, 0], pos[:, 1], mirror_x=True)

    shared_vmin = max(1e-6, float(np.nanmin([pw[valid].min(), ivn[valid].min()])))
    shared_vmax = float(np.nanmax([pw[valid].max(), ivn[valid].max()]))
    norm = mcolors.LogNorm(vmin=shared_vmin, vmax=shared_vmax)
    cmap = plt.get_cmap('OrRd').copy()

    def cell_vals_valid_only(values):
        """Per-cell mean over ONLY the valid (touched) member nodes.
        Cells with zero valid member nodes get NaN (drawn flat grey, no
        nearest-neighbour imputation -- an invalid node must never be
        displayed as if it had a residual value)."""
        out = np.full(len(rings), np.nan)
        for k, ring in enumerate(rings):
            sel = [i for i in ring if valid[i]]
            if sel:
                out[k] = float(np.mean(values[sel]))
        return out

    def draw_panel(ax, values, letter, title):
        cvals = cell_vals_valid_only(values)
        ok = np.isfinite(cvals)
        P = np.column_stack([xd, zd])
        verts_ok = [P[list(r)] for r, o in zip(rings, ok) if o]
        verts_bad = [P[list(r)] for r, o in zip(rings, ok) if not o]
        if verts_bad:
            pc_bad = PolyCollection(verts_bad, facecolor='#D9D9D9', edgecolors='none',
                                    zorder=1, label='Not evaluated')
            ax.add_collection(pc_bad)
        pc = PolyCollection(verts_ok, cmap=cmap, norm=norm, edgecolors='none', zorder=2)
        pc.set_array(cvals[ok])
        ax.add_collection(pc)
        ax.update_datalim(P)
        ax.autoscale_view()
        ax.set_aspect('equal')
        ax.set_xlabel('x (m)')
        if letter == 'a':
            ax.set_ylabel('z (m)')
        ax.set_xticks([-9, -6, -3, 0, 3])
        ax.set_yticks([0, 5, 10, 15])
        axis_arrows(ax)
        panel(ax, letter, title)
        return pc

    fig = plt.figure(figsize=(DOUBLE_W, 2.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.12], wspace=0.46)

    ax_a = fig.add_subplot(gs[0, 0])
    draw_panel(ax_a, pw, 'a', 'Pointwise $|\\nabla\\cdot\\mathbf{v}|$')

    ax_b = fig.add_subplot(gs[0, 1])
    pc_b = draw_panel(ax_b, ivn, 'b', 'Control-volume $|R_i|/V_i$')
    cb = fig.colorbar(pc_b, ax=[ax_a, ax_b], fraction=0.044, pad=0.03)
    cb.ax.tick_params(labelsize=6)
    cb.outline.set_linewidth(0.5)
    cb.set_label('s$^{-1}$ (shared scale)', fontsize=6.5, labelpad=2)

    grey_patch = plt.Rectangle((0, 0), 1, 1, fc='#D9D9D9')
    ax_b.legend([grey_patch], ['Not evaluated'], loc='lower left',
               fontsize=6, frameon=False, bbox_to_anchor=(0.0, -0.02))

    ax_c = fig.add_subplot(gs[0, 2])
    pw_v, ivn_v = pw[valid], ivn[valid]
    label_offsets = [(13, -16), (13, 6)]
    for (r, c, lab), (dx, dy) in zip(
            [(pw_v, C_BLUE, 'Pointwise'), (ivn_v, C_VERM, 'Control volume (norm.)')],
            label_offsets):
        s = np.sort(r ** 2)[::-1]
        cum = np.cumsum(s) / s.sum() * 100
        frac = np.arange(1, len(s) + 1) / len(s) * 100
        ax_c.plot(frac, cum, '-', color=c, lw=1.3, label=lab)
        at5 = cum[max(0, int(np.floor(0.05 * len(s))) - 1)]
        ax_c.plot([5], [at5], 'o', color=c, ms=3, zorder=5)
        ax_c.annotate(f'{at5:.1f}%', xy=(5, at5), xytext=(5 + dx, at5 + dy),
                     fontsize=6.5, color=c,
                     arrowprops=dict(arrowstyle='-', color=c, lw=0.6,
                                      shrinkA=1, shrinkB=1))
    ax_c.axvline(5, color=C_GREY, lw=0.7, ls='--')
    ax_c.text(7, 20, 'top 5% nodes\n(of 2,213 valid)', fontsize=6, color='#555555',
             rotation=90, va='bottom')
    ax_c.set_xlabel('Nodes ranked by residual (%)')
    ax_c.set_ylabel('Cumulative residual share (%)')
    ax_c.set_xlim(0, 100)
    ax_c.set_ylim(0, 104)
    grid_y(ax_c)
    ax_c.legend(loc='lower right', bbox_to_anchor=(1.0, 0.02),
               handlelength=1.6, fontsize=6.5)
    axis_arrows(ax_c)
    panel(ax_c, 'c')

    return fig


def run_and_archive():
    target_png = os.path.join(FIG_DIR, 'Fig09_pointwise_vs_conservation.png')
    target_pdf = os.path.join(FIG_DIR, 'Fig09_pointwise_vs_conservation.pdf')
    archive_dir = os.path.join(FIG_DIR, '_archive_fig9_v1')
    os.makedirs(archive_dir, exist_ok=True)
    for src in (target_png, target_pdf):
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(archive_dir, os.path.basename(src)))
    print(f'  archived previous Fig09 (if present) -> {archive_dir}')

    stats, fields = compute_stats()
    print_table(stats)

    with open(os.path.join(HERE, 'Fig09_residual_comparison_v2_stats.json'), 'w') as f:
        json.dump(stats, f, indent=2)
    print('  saved Fig09_residual_comparison_v2_stats.json')

    fig = make_figure(fields)
    save(fig, 'Fig09_pointwise_vs_conservation')


if __name__ == '__main__':
    run_and_archive()
