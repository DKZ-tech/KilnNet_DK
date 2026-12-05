#!/usr/bin/env python3
import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.spatial import Delaunay, cKDTree


def read_table(path, cfg):
    sep = None if cfg.get("delimiter", "auto") == "auto" else cfg["delimiter"]
    df = pd.read_csv(path, sep=sep, engine="python", comment="#", skiprows=cfg.get("skiprows", 0))
    df.columns = [str(c).strip().strip('"').strip("'") for c in df.columns]
    return df


def last_integer(path):
    found = re.findall(r"\d+", Path(path).stem)
    if not found:
        raise ValueError(f"文件名没有时间步数字: {path}")
    return int(found[-1])


def normalize(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError("方向向量不能为零")
    return v / n


def project_to_plane(xyz, plane):
    origin = np.asarray(plane["origin"], float)
    e1 = normalize(plane["axis_direction"])
    normal = normalize(plane["normal"])
    if abs(np.dot(e1, normal)) > 1e-6:
        raise ValueError("axis_direction 必须位于截面内，即与 normal 垂直")
    e2 = normalize(np.cross(normal, e1))
    rel = xyz - origin
    distance_to_plane = rel @ normal
    xy = np.column_stack([rel @ e1, rel @ e2])
    return xy, distance_to_plane


def graph_from_delaunay(xy, factor):
    tri = Delaunay(xy)
    undirected = set()
    for a, b, c in tri.simplices:
        for i, j in ((a, b), (b, c), (c, a)):
            undirected.add(tuple(sorted((int(i), int(j)))))
    edges = np.asarray(sorted(undirected), dtype=np.int64)
    lengths = np.linalg.norm(xy[edges[:, 0]] - xy[edges[:, 1]], axis=1)
    cutoff = np.median(lengths) * factor
    kept = edges[lengths <= cutoff]
    directed = np.vstack([kept, kept[:, ::-1]]).T
    return directed, float(cutoff), int(len(edges) - len(kept))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    files = sorted(glob.glob(cfg["input_glob"]), key=last_integer)
    if len(files) < 2:
        raise SystemExit("至少需要两个时间步文件")

    columns = cfg["columns"]
    coord_names = [columns[k] for k in ("x", "y", "z")]
    field_items = [(k, v) for k, v in columns.items() if k not in ("x", "y", "z")]
    field_names = [k for k, _ in field_items]
    source_field_columns = [v for _, v in field_items]

    ref = read_table(files[0], cfg)
    xyz = ref[coord_names].to_numpy(float)
    xy, plane_error = project_to_plane(xyz, cfg["plane"])
    scale = max(np.linalg.norm(np.ptp(xyz, axis=0)), np.finfo(float).eps)
    tol = cfg.get("coordinate_tolerance_relative", 1e-7) * scale
    fields = []
    match_max = []

    for file in files:
        df = read_table(file, cfg)
        missing = [c for c in coord_names + source_field_columns if c not in df.columns]
        if missing:
            raise KeyError(f"{file} 缺少列: {missing}")
        current_xyz = df[coord_names].to_numpy(float)
        if len(current_xyz) != len(xyz):
            raise ValueError(f"{file} 点数 {len(current_xyz)} != 参考点数 {len(xyz)}")
        distance, index = cKDTree(current_xyz).query(xyz, k=1)
        if len(np.unique(index)) != len(index) or distance.max() > tol:
            raise ValueError(f"{file} 无法与参考坐标一一匹配; max distance={distance.max():.3e}, tol={tol:.3e}")
        fields.append(df.iloc[index][source_field_columns].to_numpy(float))
        match_max.append(float(distance.max()))

    fields = np.stack(fields, axis=0)
    edge_index, cutoff, removed = graph_from_delaunay(xy, cfg.get("edge_length_factor", 2.5))
    output = Path(cfg["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "coords_3d.npy", xyz)
    np.save(output / "coords_2d.npy", xy)
    np.save(output / "fields.npy", fields)
    np.save(output / "time_index.npy", np.asarray([last_integer(f) for f in files]))
    np.save(output / "edge_index.npy", edge_index)
    np.save(output / "targets_delta.npy", fields[1:] - fields[:-1])

    metadata = {
        "files": files,
        "shape_fields": list(fields.shape),
        "field_names": field_names,
        "source_field_columns": source_field_columns,
        "coordinate_tolerance": tol,
        "max_match_distance_all_frames": max(match_max),
        "max_distance_to_defined_plane": float(np.abs(plane_error).max()),
        "directed_edge_count": int(edge_index.shape[1]),
        "delaunay_edge_cutoff": cutoff,
        "removed_long_undirected_edges": removed,
        "warning": "Delaunay graph is a 2D proxy graph, not the original 3D finite-volume face connectivity.",
    }
    (output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    print(f"数据集已写入: {output.resolve()}")


if __name__ == "__main__":
    main()

