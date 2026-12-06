"""Strong pixel-segmentation post-processing decoder (row-clustering + tangent tracking + gap bridging + spline)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


def _fit_quadratic_spline(pts_xy: np.ndarray, n_out: int = 36) -> np.ndarray:
    """Smooth polyline x(y) with a weighted quadratic fit when curved cleanly (matches SubLane spline)."""
    if len(pts_xy) < 6:
        return pts_xy
    ys = pts_xy[:, 1]
    xs = pts_xy[:, 0]
    y_span = float(ys.max() - ys.min())
    if y_span < 16.0:
        return pts_xy
    y_norm = (ys - ys.mean()) / max(1.0, y_span * 0.5)
    try:
        coef = np.polyfit(y_norm, xs, deg=2)
    except (np.linalg.LinAlgError, ValueError):
        return pts_xy
    x_hat = np.polyval(coef, y_norm)
    if float(np.max(np.abs(x_hat - xs))) > 14.0:
        return pts_xy
    y_grid = np.linspace(float(ys.min()), float(ys.max()), n_out)
    yg_norm = (y_grid - ys.mean()) / max(1.0, y_span * 0.5)
    xg = np.polyval(coef, yg_norm)
    return np.stack([xg, y_grid], axis=1).astype(np.float32)


def _extract_row_peaks(
    row_prob: np.ndarray,
    thr: float,
    min_run: int = 1,
    max_single_width: int = 16,
) -> list[float]:
    """Extract sub-pixel x-centroids in one row, splitting overly wide merged foreground runs at valleys."""
    xs = np.flatnonzero(row_prob >= thr)
    if xs.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(xs) > 2)
    starts = np.concatenate([[0], breaks + 1])
    ends = np.concatenate([breaks + 1, [xs.size]])

    centroids: list[float] = []
    for s, e in zip(starts, ends):
        seg = xs[s:e]
        if seg.size < min_run:
            continue
        x0, x1 = int(seg[0]), int(seg[-1])
        width = x1 - x0 + 1
        if width <= max_single_width:
            wt = np.maximum(row_prob[seg], 1e-4)
            centroids.append(float((seg * wt).sum() / wt.sum()) + 0.5)
        else:
            # Split merged nearby lanes by finding local probability minima inside [x0, x1].
            sub = row_prob[x0 : x1 + 1]
            valleys = [i for i in range(2, len(sub) - 2) if sub[i] <= sub[i - 1] and sub[i] <= sub[i + 1]]
            cuts = [0] + valleys + [len(sub)]
            for a, b in zip(cuts[:-1], cuts[1:]):
                if b - a < 1:
                    continue
                xx = np.arange(x0 + a, x0 + b, dtype=np.float64)
                wt = np.maximum(sub[a:b], 1e-4)
                if wt.sum() > 0:
                    centroids.append(float((xx * wt).sum() / wt.sum()) + 0.5)
    return centroids


def seg_prob_to_polys_strong(
    prob: torch.Tensor,
    embed: torch.Tensor | None = None,
    thr: float = 0.4,
    row_step: int = 2,
    max_dy_px: float = 28.0,
    embed_weight: float = 6.0,
    min_yspan: float = 20.0,
    spline_fit: bool = True,
) -> list[np.ndarray]:
    """Strong row-clustering + directional extrapolation + gap-bridging + quadratic-spline decoder for seg probs."""
    p = prob.detach().float()
    if p.ndim == 4:
        p = p[0, 0]
    elif p.ndim == 3:
        p = p[0]
    p_np = p.cpu().numpy()
    h, w = p_np.shape

    emb_np: np.ndarray | None = None
    if embed is not None:
        e = embed.detach().float()
        if e.ndim == 3:
            e = e.unsqueeze(0)
        if e.shape[-2:] != (h, w):
            e = F.interpolate(e, size=(h, w), mode="bilinear", align_corners=False)
        e = F.normalize(e, dim=1, eps=1e-4)
        emb_np = e[0].cpu().numpy()  # (C, H, W)

    tracks: list[dict[str, Any]] = []  # pts: list[(x, y)], emb: ndarray | None

    for y in range(h - 1, -1, -row_step):
        cxs = _extract_row_peaks(p_np[y], thr=thr)
        if not cxs:
            continue
        yc = float(y) + 0.5

        det_embs: list[np.ndarray | None] = []
        if emb_np is not None:
            for cx in cxs:
                ix = int(min(w - 1, max(0, round(cx - 0.5))))
                det_embs.append(emb_np[:, y, ix])
        else:
            det_embs = [None] * len(cxs)

        active = [ti for ti, tr in enumerate(tracks) if 0.5 <= (tr["last_y"] - yc) <= max_dy_px]
        pairs: list[tuple[float, int, int]] = []
        for ci, cx in enumerate(cxs):
            de = det_embs[ci]
            for ti in active:
                tr = tracks[ti]
                dy = tr["last_y"] - yc  # positive upward
                pts = tr["pts"]
                if len(pts) >= 2:
                    # Fit short recent slope using last up to 5 points.
                    tail = np.asarray(pts[-5:], dtype=np.float64)
                    dy_span = tail[0, 1] - tail[-1, 1]
                    slope = (tail[-1, 0] - tail[0, 0]) / max(1.0, dy_span) if dy_span >= 2.0 else 0.0
                    slope = float(np.clip(slope, -3.5, 3.5))
                else:
                    slope = 0.0
                x_pred = tr["last_x"] + slope * dy
                dx_err = abs(cx - x_pred)
                gate = 8.0 + 0.55 * dy
                if dx_err > gate:
                    continue
                cost = dx_err
                if de is not None and tr["emb"] is not None:
                    cos_sim = float(np.clip(np.dot(de, tr["emb"]), -1.0, 1.0))
                    cost += embed_weight * (1.0 - cos_sim)
                pairs.append((cost, ti, ci))

        pairs.sort(key=lambda item: item[0])
        used_t: set[int] = set()
        used_c: set[int] = set()
        for _, ti, ci in pairs:
            if ti in used_t or ci in used_c:
                continue
            used_t.add(ti)
            used_c.add(ci)
            tracks[ti]["pts"].append((cxs[ci], yc))
            tracks[ti]["last_x"] = cxs[ci]
            tracks[ti]["last_y"] = yc
            if det_embs[ci] is not None:
                if tracks[ti]["emb"] is None:
                    tracks[ti]["emb"] = det_embs[ci].copy()
                else:
                    m = 0.8 * tracks[ti]["emb"] + 0.2 * det_embs[ci]
                    tracks[ti]["emb"] = m / (float(np.linalg.norm(m)) + 1e-6)

        for ci, cx in enumerate(cxs):
            if ci not in used_c:
                tracks.append(
                    {
                        "pts": [(cx, yc)],
                        "last_x": cx,
                        "last_y": yc,
                        "emb": det_embs[ci].copy() if det_embs[ci] is not None else None,
                    }
                )

    # Second pass: gap-bridge colinear partial tracks split by dashed gaps or occlusions.
    valid_tracks = [tr for tr in tracks if len(tr["pts"]) >= 3]
    valid_tracks.sort(key=lambda tr: -tr["pts"][0][1])  # bottom-most start first
    merged = [False] * len(valid_tracks)
    final_tracks: list[list[tuple[float, float]]] = []
    for i, base in enumerate(valid_tracks):
        if merged[i]:
            continue
        cur_pts = list(base["pts"])
        cur_emb = base["emb"]
        merged[i] = True
        changed = True
        while changed:
            changed = False
            best_j = -1
            best_cost = 1e9
            tail = np.asarray(cur_pts[-min(6, len(cur_pts)) :], dtype=np.float64)
            dy_t = max(1.0, tail[0, 1] - tail[-1, 1])
            slope = float(np.clip((tail[-1, 0] - tail[0, 0]) / dy_t, -3.5, 3.5))
            end_x, end_y = cur_pts[-1]
            for j, cand in enumerate(valid_tracks):
                if merged[j]:
                    continue
                c_start_x, c_start_y = cand["pts"][0]
                dy_gap = end_y - c_start_y
                if not (2.0 <= dy_gap <= 72.0):
                    continue
                x_proj = end_x + slope * dy_gap
                err = abs(c_start_x - x_proj)
                if err > (12.0 + 0.22 * dy_gap):
                    continue
                cost = err
                if cur_emb is not None and cand["emb"] is not None:
                    cost += embed_weight * (1.0 - float(np.clip(np.dot(cur_emb, cand["emb"]), -1.0, 1.0)))
                if cost < best_cost:
                    best_cost = cost
                    best_j = j
            if best_j >= 0:
                cur_pts.extend(valid_tracks[best_j]["pts"])
                merged[best_j] = True
                changed = True
        final_tracks.append(cur_pts)

    out_polys: list[np.ndarray] = []
    for pts in final_tracks:
        if len(pts) < 4:
            continue
        arr = np.asarray(pts, dtype=np.float32)
        yspan = float(arr[:, 1].max() - arr[:, 1].min())
        if yspan < min_yspan:
            continue
        arr = arr[np.argsort(arr[:, 1])]
        if spline_fit:
            arr = _fit_quadratic_spline(arr)
        out_polys.append(arr)
    return out_polys
