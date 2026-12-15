"""Continuous lane polylines -> SubLane dense targets (heatmap, sub-pixel offset, direction).

Lane polylines are read from the raw BDD100K JSON in float precision (never rasterized), mapped
into network-input coordinates with the same resize/pad/flip as the image, densified, and turned
into per-cell targets on a stride-``s`` grid via a KD-tree nearest-point query.

Coordinate convention: pixel ``i`` covers ``[i, i+1)`` and its centre is ``i + 0.5``. This is the
convention of ``F.interpolate(..., align_corners=False)`` used for the image, so polylines stay
aligned with image content after resize.  BDD JSON vertices are treated as continuous coordinates.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree


def _bezier(p0, p1, p2, p3, step_px: float = 1.0) -> np.ndarray:
    p0, p1, p2, p3 = (np.asarray(p, dtype=np.float64) for p in (p0, p1, p2, p3))
    chord = np.linalg.norm(p1 - p0) + np.linalg.norm(p2 - p1) + np.linalg.norm(p3 - p2)
    n = int(max(8, min(256, math.ceil(chord / step_px) + 1)))
    t = np.linspace(0.0, 1.0, n)[1:, None]
    u = 1.0 - t
    return u ** 3 * p0 + 3 * u ** 2 * t * p1 + 3 * u * t ** 2 * p2 + t ** 3 * p3


def flatten_lane_poly_float(pts: list[list[Any]]) -> np.ndarray:
    """Open lane polyline with outgoing-segment L/C encoding -> float vertices (N, 2) in (x, y).

    Mirrors ``tools/prepare_bdd100k_100k._flatten_lane_poly`` (which produced the GT masks) but
    keeps float precision instead of rounding.
    """
    if len(pts) < 2:
        return np.zeros((0, 2), dtype=np.float64)
    out: list[np.ndarray] = [np.array([[float(pts[0][0]), float(pts[0][1])]])]
    i, n = 0, len(pts)
    while i < n - 1:
        typ = str(pts[i][2]) if len(pts[i]) >= 3 else "L"
        if typ == "C" and i + 3 < n:
            out.append(_bezier(pts[i][:2], pts[i + 1][:2], pts[i + 2][:2], pts[i + 3][:2]))
            i += 3
        else:
            out.append(np.array([[float(pts[i + 1][0]), float(pts[i + 1][1])]]))
            i += 1
    return np.concatenate(out, axis=0)


def load_lane_polylines(json_path: str | Path) -> list[np.ndarray]:
    """All ``lane/*`` polylines of one BDD100K image (original-pixel float coords)."""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    frames = data.get("frames") or []
    objs = frames[0].get("objects", []) if frames else []
    polys = []
    for obj in objs:
        if not str(obj.get("category", "")).startswith("lane/"):
            continue
        p2d = obj.get("poly2d")
        if not p2d:
            continue
        arr = flatten_lane_poly_float(p2d)
        if len(arr) >= 2:
            polys.append(arr)
    return polys


def transform_polylines(
    polys: list[np.ndarray],
    sx: float,
    sy: float,
    top: float,
    dst_w: int,
    flipped: bool,
) -> list[np.ndarray]:
    """Original pixel coords -> network-input coords (stretch resize + top pad + optional h-flip).

    Vertices are treated as pixel-centre coordinates in the source (cv2.polylines draws vertex
    ``(x, y)`` into pixel ``(round(x), round(y))``), i.e. continuous position ``x + 0.5``.
    """
    out = []
    for p in polys:
        q = np.empty_like(p, dtype=np.float64)
        q[:, 0] = (p[:, 0] + 0.5) * sx
        q[:, 1] = (p[:, 1] + 0.5) * sy + top
        if flipped:
            q[:, 0] = float(dst_w) - q[:, 0]
        out.append(q)
    return out


def densify(polys: list[np.ndarray], step: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """Dense points (M, 2) along all polylines and the unit tangent (M, 2) at each point."""
    pts_all, tan_all = [], []
    for p in polys:
        seg = np.diff(p, axis=0)
        ln = np.linalg.norm(seg, axis=1)
        keep = ln > 1e-6
        if not keep.any():
            continue
        a, seg, ln = p[:-1][keep], seg[keep], ln[keep]
        k = np.maximum(1, np.ceil(ln / step).astype(np.int64))
        idx = np.repeat(np.arange(len(a)), k)
        # fractional position within each segment, excluding the end point (added once at the end)
        t = (np.arange(int(k.sum())) - np.repeat(np.cumsum(k) - k, k)) / np.repeat(k, k)
        pts = a[idx] + seg[idx] * t[:, None]
        tan = seg[idx] / ln[idx, None]
        pts_all.append(np.concatenate([pts, p[-1:]], axis=0))
        tan_all.append(np.concatenate([tan, tan[-1:]], axis=0))
    if not pts_all:
        return np.zeros((0, 2)), np.zeros((0, 2))
    return np.concatenate(pts_all, axis=0), np.concatenate(tan_all, axis=0)


def build_sublane_targets(
    polys_net: list[np.ndarray],
    img_hw: tuple[int, int],
    stride: int = 2,
    sigma_cells: float = 1.0,
    reg_radius_cells: float = 2.0,
    pos_radius_cells: float = 0.5,
    smooth_flattop: bool = False,
) -> dict[str, np.ndarray]:
    """Dense SubLane targets on the stride grid.

    Returns float32 arrays:
      heat     (1, h, w): 1 where the curve passes within ``pos_radius_cells`` of the cell centre,
                          else exp(-d^2 / 2 sigma^2) (d in cells) -- CenterNet-style soft negatives.
      offset   (2, h, w): (dx, dy) from cell centre to the nearest curve point, in cells.
      direction(2, h, w): (cos 2t, sin 2t) of the curve tangent at that point.
      reg_mask (1, h, w): 1 where d <= reg_radius_cells (offset/direction supervised).
    """
    H, W = img_hw
    h, w = H // stride, W // stride
    heat = np.zeros((1, h, w), np.float32)
    offset = np.zeros((2, h, w), np.float32)
    direction = np.zeros((2, h, w), np.float32)
    reg_mask = np.zeros((1, h, w), np.float32)
    pts, tan = densify(polys_net, step=0.25)
    if len(pts) == 0:
        return {"heat": heat, "offset": offset, "direction": direction, "reg_mask": reg_mask}

    # work in cell units: cell (i, j) centre is at ((j + 0.5), (i + 0.5)) cells
    pc = pts / float(stride)
    inside = (pc[:, 0] > -4) & (pc[:, 0] < w + 4) & (pc[:, 1] > -4) & (pc[:, 1] < h + 4)
    pc, tan = pc[inside], tan[inside]
    if len(pc) == 0:
        return {"heat": heat, "offset": offset, "direction": direction, "reg_mask": reg_mask}
    tree = cKDTree(pc)
    jj, ii = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    centres = np.stack([jj.ravel(), ii.ravel()], axis=1)
    max_r = max(3.0 * sigma_cells, reg_radius_cells) + 1e-6
    dist, nn = tree.query(centres, k=1, distance_upper_bound=max_r)
    ok = np.isfinite(dist)
    d = dist[ok]
    near = pc[nn[ok]]
    t = tan[nn[ok]]
    flat = np.flatnonzero(ok)

    if smooth_flattop:
        d_eff = np.maximum(0.0, d - pos_radius_cells)
        hv = np.exp(-(d_eff ** 2) / (2.0 * sigma_cells ** 2))
        hv[d <= pos_radius_cells] = 1.0
    else:
        hv = np.exp(-(d ** 2) / (2.0 * sigma_cells ** 2))
        if pos_radius_cells > 0.0:
            hv[d <= pos_radius_cells] = 1.0
    heat.reshape(1, -1)[0, flat] = hv.astype(np.float32)

    reg = d <= reg_radius_cells
    fr = flat[reg]
    off = near[reg] - centres[ok][reg]
    offset.reshape(2, -1)[:, fr] = off.T.astype(np.float32)
    ang = np.arctan2(t[reg, 1], t[reg, 0])
    direction.reshape(2, -1)[0, fr] = np.cos(2 * ang)
    direction.reshape(2, -1)[1, fr] = np.sin(2 * ang)
    reg_mask.reshape(1, -1)[0, fr] = 1.0
    return {"heat": heat, "offset": offset, "direction": direction, "reg_mask": reg_mask}
