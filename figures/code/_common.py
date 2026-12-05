# -*- coding: utf-8 -*-
"""
_common.py —— 论文插图的共享样式与几何工具
================================================================
所有 FigN_*.py 都从这里取样式、配色、保存、坐标轴箭头与网格剖分，
保证七张图在字体、线宽、色板、面板编号上完全一致。

SCIENTIFIC FIGURE CONVENTIONS (applied here)
--------------------------------------------
1. Font: Arial 7–9 pt (most journals: sans-serif 8 pt for labels).
2. Size: single column 3.5 in (89 mm), double column 7.1 in (180 mm).
3. Line width: axes 0.7–1.0 pt; data lines 1.0–1.6 pt; markers >= 3 pt.
4. Axis arrows: the L-shaped spine carries arrowheads at both ends,
   which is what "带箭头的坐标轴" means in most SCI style guides.
   Implemented by axis_arrows() — call it on every Axes with data.
5. Colour: Okabe–Ito colour-blind safe palette, fixed assignment order.
6. No top/right box; inward ticks; horizontal grid only, very light.
7. Panel labels bold (a), (b), … placed above the axis title line.

Notes on the kiln geometry
--------------------------
The kiln cross-section is an L-shaped, non-convex point cloud, and it is
displayed MIRRORED (x -> -x) everywhere, matching Fig.7 and render_kiln.py.
Triangulation uses an occupancy grid rather than an edge-length cut: a
length threshold deletes genuine coarse triangles in the vertical column
and leaves white bands. See mesh_triangulation().
"""

import os
import sys
import warnings

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import matplotlib.tri as mtri
from scipy.spatial import Delaunay, cKDTree

# ---------------------------------------------------------------- paths
# NOTE (public-release relocation): in the original project tree this file
# lived at docs/Pictures/paper_figures/code/_common.py, three directory
# levels under the project root, hence three '..' hops below. In this
# release it lives at figures/code/_common.py, one level under the
# github_code/ root, so PROJECT_ROOT only needs one hop up from FIG_DIR.
# Place the companion Zenodo archive's data/result directories under
# github_code/ (see README.md) for DATA_H5/ABL_DIR to resolve.
HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.dirname(HERE)                      # github_code/figures
PROJECT_ROOT = os.path.abspath(os.path.join(FIG_DIR, '..'))
DATA_H5 = os.path.join(PROJECT_ROOT, 'data', 'datapkls', 'train.h5')
ABL_DIR = os.path.join(PROJECT_ROOT, 'result', 'ablation')
GIF_T = os.path.join(PROJECT_ROOT, 'videos', 'kiln_rollout_temperature.gif')

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ------------------------------------------------------------- palette
C_BLUE = '#0072B2'
C_VERM = '#D55E00'
C_GREEN = '#009E73'
C_ORANGE = '#E69F00'
C_SKY = '#56B4E9'
C_PURPLE = '#CC79A7'
C_GREY = '#8C8C8C'
INK = '#222222'
GRID = '#E6E6E6'

ARM_COLOR = {'A0': C_GREY, 'A1': C_SKY, 'A2': C_GREEN,
             'A3': C_PURPLE, 'A4': C_ORANGE, 'A5': C_VERM, 'A6': C_BLUE}
# 线型只在折线图里用；A6 同时用蓝色 + 虚线，与灰色基线 A0 形成双重视觉区分
# （原 A6 用 #6E6E6E，与 A0 的 #8C8C8C 同为灰色，肉眼几乎无法分辨）
ARM_LS = {'A0': '-', 'A1': '-', 'A2': '-', 'A3': '-',
          'A4': '-', 'A5': '-', 'A6': (0, (4, 1.6))}
ARM_LABEL = {'A0': 'A0 data-only', 'A1': 'A1 pointwise',
             'A2': 'A2 pointwise+Huber', 'A3': 'A3 control-volume',
             'A4': 'A4 +source sup.', 'A5': 'A5 +source cons.',
             'A6': 'A6 +AB2'}

SINGLE_W = 3.5
DOUBLE_W = 7.1


# --------------------------------------------------------------- style
def setup_style():
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'font.size': 8,
        'axes.titlesize': 8,
        'axes.labelsize': 8,
        'xtick.labelsize': 7,
        'ytick.labelsize': 7,
        'legend.fontsize': 7,
        'axes.linewidth': 0.8,
        'axes.edgecolor': INK,
        'axes.labelcolor': INK,
        'xtick.color': INK,
        'ytick.color': INK,
        'text.color': INK,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.width': 0.7,
        'ytick.major.width': 0.7,
        'xtick.major.size': 3,
        'ytick.major.size': 3,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.02,
        'axes.unicode_minus': False,
        'legend.frameon': False,
    })


def axis_arrows(ax, size=7, lw=0.8, color=None):
    """在 x/y 轴末端画箭头，形成带箭头的坐标轴（SCI 常用样式）。

    只画箭头，不动刻度与标签；对 log 轴同样有效（箭头在轴端，与数据无关）。
    """
    color = color or INK
    kw = dict(arrowstyle='-|>', mutation_scale=size, lw=lw, color=color,
              shrinkA=0, shrinkB=0, clip_on=False, zorder=10)
    ax.annotate('', xy=(1.018, 0), xytext=(0.995, 0), xycoords='axes fraction',
                arrowprops=kw)
    ax.annotate('', xy=(0, 1.018), xytext=(0, 0.995), xycoords='axes fraction',
                arrowprops=kw)


def panel(ax, letter, title=None):
    """面板编号 (a)(b)… 置于标题上一行，窄面板也不会与标题相撞。"""
    if title:
        ax.set_title(title, pad=13, fontsize=8)
        ax.text(-0.02, 1.075, f'({letter})', transform=ax.transAxes,
                fontsize=9, fontweight='bold', va='bottom', ha='right')
    else:
        ax.text(-0.02, 1.02, f'({letter})', transform=ax.transAxes,
                fontsize=9, fontweight='bold', va='bottom', ha='right')


def save(fig, name):
    """同时输出 300 dpi PNG 与矢量 PDF，文件名与脚本同名。"""
    os.makedirs(FIG_DIR, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(FIG_DIR, f'{name}.{ext}'))
    plt.close(fig)
    print(f'  saved {name}.png / {name}.pdf')


def grid_y(ax):
    ax.grid(axis='y', color=GRID, lw=0.5)
    ax.set_axisbelow(True)


# ---------------------------------------------------------- kiln geometry
def mirror(x):
    """回转窑图统一水平镜像（x -> -x），与 Fig.7 及 render_kiln.py 一致。"""
    return -np.asarray(x)


_TOPO_CACHE = {}


def _mesh_topology(n, edge_index):
    """邻接表 + 边集合。"""
    adj = [set() for _ in range(n)]
    for u, v in zip(edge_index[0], edge_index[1]):
        u, v = int(u), int(v)
        if u != v:
            adj[u].add(v)
            adj[v].add(u)
    E = {(min(u, v), max(u, v)) for u in range(n) for v in adj[u]}
    return adj, E


def _cell_rings(pos, edge_index, max_edge=None):
    """提取可用于着色的单元三角形，返回 (T,3) 索引数组。

    为什么不直接用 Delaunay：全局 Delaunay 会连接互不相邻的节点，在 L 形
    截面的凹角处多包出一层三角形——图上就是"真实截面外还有一圈网格"。

    为什么也不能只用拓扑：本数据的邻接图是**断开的**（8 个互不相连的子块，
    在 z≈1.8、3.1–5.6 处有接缝）。只在各子块内部按 3-团/4-环取单元，
    接缝处就没有任何单元，必然留下白色条带。

    现方案：**对每个连通子块单独做 Delaunay**，只保留三个顶点都属于同一
    子块的三角形（因此绝不会跨越接缝连到别的子块），再用"最长边"过滤掉
    凹角处的细长三角形。这样接缝两侧都能铺满，边界又严格贴合网格。

    max_edge : 最长边上限（米）；None 时取局部节点间距中位数的 8 倍。
    """
    n = len(pos)
    if n == 0 or edge_index.shape[1] == 0:
        return np.zeros((0, 3), dtype=np.int32)

    # 连通分量
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    r = np.concatenate([edge_index[0], edge_index[1]])
    c = np.concatenate([edge_index[1], edge_index[0]])
    _, lbl = connected_components(
        coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)), directed=False)

    tris = []
    for k in range(lbl.max() + 1):
        idx = np.flatnonzero(lbl == k)
        if idx.size < 3:
            continue
        if idx.size == 3:
            tris.append(idx[None, :])
            continue
        sd = Delaunay(pos[idx]).simplices
        tris.append(idx[sd])
    if not tris:
        return np.zeros((0, 3), dtype=np.int32)
    T = np.vstack(tris)

    P = pos[T]
    L = np.stack([np.linalg.norm(P[:, 1] - P[:, 0], axis=1),
                  np.linalg.norm(P[:, 2] - P[:, 1], axis=1),
                  np.linalg.norm(P[:, 0] - P[:, 2], axis=1)], axis=1)
    if max_edge is None:
        d_nn, _ = cKDTree(pos).query(pos, k=2)
        max_edge = 8.0 * float(np.median(d_nn[:, 1]))
    keep = L.max(axis=1) < max_edge
    T = T[keep]

    # 第二遍：补子块之间的接缝。
    # 本数据的邻接图是断开的（8 个子块），子块内部 Delaunay 铺不到缝上，
    # 补出来的图会留一条白线。这里额外收录**全局** Delaunay 中特别短的
    # 三角形（最长边 < 4×节点间距）；凹角处的细长三角形远大于此阈值，
    # 因此不会外溢。
    d_nn, _ = cKDTree(pos).query(pos, k=2)
    short_max = 4.0 * float(np.median(d_nn[:, 1]))
    G = Delaunay(pos).simplices
    Pg = pos[G]
    Lg = np.stack([np.linalg.norm(Pg[:, 1] - Pg[:, 0], axis=1),
                   np.linalg.norm(Pg[:, 2] - Pg[:, 1], axis=1),
                   np.linalg.norm(Pg[:, 0] - Pg[:, 2], axis=1)], axis=1)
    short = G[Lg.max(axis=1) < short_max]

    T = np.vstack([T, short])
    _, u = np.unique(np.sort(T, axis=1), axis=0, return_index=True)
    return T[u].astype(np.int32)


def kiln_cells(x, z, mirror_x=True):
    """回转窑截面的着色单元，返回 (tris (T,3), (x_disp, z_disp))。

    由 _cell_rings() 生成：对每个连通子块单独 Delaunay，只保留块内三角形，
    因此贴合真实截面、不外溢，也不会在子块接缝处留白条。
    """
    x = np.asarray(x, dtype=float)
    z = np.asarray(z, dtype=float)
    xd = mirror(x) if mirror_x else x.copy()
    zd = z
    n = x.size

    # 缓存键必须包含**对顺序敏感**的坐标指纹，不能只用节点数或求和类统计
    # （sum / sum-of-squares 对节点顺序不敏感，打乱顺序后仍会命中旧缓存，
    # 返回与当前坐标错位的单元索引）。这里用原始字节的哈希。
    import hashlib
    h = hashlib.md5()
    h.update(np.ascontiguousarray(xd, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(zd, dtype=np.float64).tobytes())
    key = ('rings', n, h.hexdigest())
    if key not in _TOPO_CACHE:
        rings = None
        try:
            import h5py
            with h5py.File(DATA_H5, 'r') as f:
                xy = np.array(f['pos'][:], dtype=float)
                ei = np.array(f['edge_index'][:], dtype=np.int64)
            ref_x = -xy[:, 0] if mirror_x else xy[:, 0]
            ref_z = xy[:, 1]
            if xy.shape[0] != n:
                warnings.warn(
                    f'节点数 {n} 与 {DATA_H5} 中的 {xy.shape[0]} 不一致，'
                    '无法套用真实网格单元；退回全局 Delaunay 会在 L 形凹角'
                    '处外溢（图上出现截面外多一层网格）。',
                    RuntimeWarning, stacklevel=2)
            elif not (np.allclose(xd, ref_x, atol=1e-6)
                      and np.allclose(zd, ref_z, atol=1e-6)):
                warnings.warn(
                    '传入坐标与数据集网格不一致（顺序或位置不同），'
                    '不能安全复用单元索引，已退回全局 Delaunay。',
                    RuntimeWarning, stacklevel=2)
            else:
                rings = _cell_rings(xy, ei)
        except Exception:
            rings = None
        _TOPO_CACHE[key] = rings

    return _TOPO_CACHE[key], (xd, z)


def cell_values(rings, values, valid=None, xd=None, zd=None):
    """把节点值聚合成每个单元的标量：单元内有效节点的均值。

    单元内一个有效节点都没有时（如整圈边界单元），退回到**重心最近的有效
    节点**的值，让色带自然延续；而不是把外轮廓染成背景色。
    """
    values = np.asarray(values, dtype=float).reshape(-1)
    if valid is None:
        valid = np.ones(values.size, dtype=bool)
    valid = np.asarray(valid, dtype=bool)

    out = np.full(len(rings), np.nan)
    if not valid.any():
        return out
    good = np.flatnonzero(valid)

    # 重心最近邻查询需要坐标；没给坐标时退回全体均值（仅失去空间细节）
    kd = None
    if xd is not None and zd is not None:
        kd = cKDTree(np.column_stack([xd, zd])[good])

    for k in range(len(rings)):
        ring = rings[k]
        sel = [i for i in ring if valid[i]]
        if sel:
            out[k] = float(np.mean(values[sel]))
        elif kd is not None:
            c = np.column_stack([xd, zd])[list(ring)].mean(axis=0)
            out[k] = float(values[good[kd.query(c, k=1)[1]]])
        else:
            out[k] = float(np.median(values[good]))
    return out


def draw_cells(ax, rings, xd, zd, cvals, cmap=None, norm=None, zorder=1):
    """用真实单元多边形着色（PolyCollection），返回 mappable。

    为什么不用 tripcolor：tripcolor 要求合法三角剖分，而真实四边形/
    非协调界面切开后会形成非流形结构，matplotlib 会直接报错；用 Delaunay
    近似又会跨过凹角外溢。PolyCollection 不校验拓扑，可以原样画单元。
    """
    from matplotlib.collections import PolyCollection

    P = np.column_stack([xd, zd])
    verts = [P[list(r)] for r in rings]
    cvals = np.asarray(cvals, dtype=float)
    ok = np.isfinite(cvals)
    if norm is not None:
        lo = norm.vmin
    elif ok.any():
        lo = np.nanmin(cvals[ok])
    else:
        lo = 0.0
    c = np.where(ok, cvals, lo)

    pc = PolyCollection(verts, cmap=cmap, norm=norm, edgecolors='none',
                        antialiased=False, zorder=zorder)
    pc.set_array(c)
    ax.add_collection(pc)
    ax.update_datalim(P)
    ax.autoscale_view()
    return pc


def mesh_triangulation(x, z, mirror_x=True, **_):
    """兼容旧接口：返回 (Triangulation, (x_disp, z_disp))。

    内部改用 kiln_cells() 的"按连通子块 Delaunay + 接缝补齐"方案，
    因此边界严格贴合真实截面，不会外溢，也不会在子块接缝处留白。
    新代码建议直接用 kiln_cells() + draw_cells()（逐单元着色），
    需要平滑着色时用 draw_field()。
    """
    import matplotlib.tri as mtri

    tris, (xd, zd) = kiln_cells(x, z, mirror_x=mirror_x)
    return mtri.Triangulation(xd, zd, tris), (xd, zd)


def draw_field(ax, x, z, values, cmap=None, norm=None, mirror_x=True,
               shading='gouraud', zorder=1):
    """平滑着色地画一个节点标量场，返回 mappable。

    旧代码用 tripcolor + Delaunay，会跨过 L 形凹角外溢；
    这里改用真实单元（kiln_cells），边界与截面严格一致。
    """
    import matplotlib.tri as mtri

    tris, (xd, zd) = kiln_cells(x, z, mirror_x=mirror_x)
    t = mtri.Triangulation(xd, zd, tris)
    return ax.tripcolor(t, np.asarray(values, dtype=float), shading=shading,
                        cmap=cmap, norm=norm, zorder=zorder)


def load_data(frames=20):
    """读取平面截面数据；frames 为均匀抽样的帧对数量。"""
    import h5py
    with h5py.File(DATA_H5, 'r') as f:
        pos = np.array(f['pos'][:], dtype=np.float32)
        ei = np.array(f['edge_index'][:], dtype=np.int64)
        nt = np.array(f['node_type'][:])
        vel = np.array(f['velocity'][:], dtype=np.float32)
        tem = np.array(f['temperature'][:], dtype=np.float32)
        pre = np.array(f['pressure'][:], dtype=np.float32)
    T_all = vel.shape[0]
    idx = np.linspace(0, T_all - 2, min(frames, T_all - 1)).astype(int)
    return dict(pos=pos, ei=ei, nt=nt, vel=vel, tem=tem, pre=pre, idx=idx)


def to_t(x):
    import torch
    return torch.as_tensor(x)
