"""LaneAF-MTL Head: Multi-task Binary Mask + Horizontal & Vertical Affinity Fields at stride-2."""

from __future__ import annotations

import math
from typing import Any, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core.registry import HEADS
from core.types import FeaturePyramid
from models.layers import ConvBatchnormPReLU, UpConvBlock

from .base import BaseTaskHead


def _mask_to_logits(mask: torch.Tensor, scale: float = 8.0) -> torch.Tensor:
    fg = torch.where(mask, torch.full_like(mask, scale, dtype=torch.float32), torch.full_like(mask, -scale, dtype=torch.float32))
    return torch.cat([-fg, fg], dim=1)


def decode_laneaf_sample(
    prob_hw: np.ndarray,
    haf_hw: np.ndarray,
    vaf_2hw: np.ndarray,
    stride: int = 2,
    thr: float = 0.5,
    max_dy_cells: int = 14,
    min_pts: int = 5,
    min_yspan_px: float = 12.0,
) -> list[np.ndarray]:
    """Decode one sample's (prob, HAF, VAF) into polylines in network pixel coords."""
    h, w = prob_hw.shape
    tracks: list[dict[str, Any]] = []  # {"pts": [(x, y)], "last_y": int, "last_x": float, "vaf": (vx, vy)}

    for y in range(h - 1, -1, -1):
        row_p = prob_hw[y]
        xs = np.flatnonzero(row_p >= thr)
        if xs.size == 0:
            continue
        row_h = haf_hw[y]

        # Horizontal Affinity Field clustering: split on >2px gaps or right-to-left sign transition.
        clusters: list[tuple[float, float, np.ndarray]] = []
        start = 0
        for i in range(1, xs.size):
            x_prev, x_cur = int(xs[i - 1]), int(xs[i])
            gap_split = (x_cur - x_prev) > 2
            haf_split = (row_h[x_prev] <= 0.1) and (row_h[x_cur] >= 0.35)
            if gap_split or haf_split:
                seg = xs[start:i]
                wt = np.maximum(row_p[seg], 1e-4)
                cx = float((seg * wt).sum() / wt.sum())
                vmean = vaf_2hw[:, y, seg].mean(axis=1)
                clusters.append((cx, float(y), vmean))
                start = i
        seg = xs[start:]
        wt = np.maximum(row_p[seg], 1e-4)
        cx = float((seg * wt).sum() / wt.sum())
        vmean = vaf_2hw[:, y, seg].mean(axis=1)
        clusters.append((cx, float(y), vmean))

        # Prune closed tracks early to avoid matching stale rows.
        active_indices = [ti for ti, tr in enumerate(tracks) if 0 < (tr["last_y"] - y) <= max_dy_cells]

        pairs: list[tuple[float, int, int]] = []
        for ci, (c_x, _, _) in enumerate(clusters):
            for ti in active_indices:
                tr = tracks[ti]
                dy = tr["last_y"] - y  # > 0 upward
                dx = c_x - tr["last_x"]
                vx, vy = tr["vaf"]
                if vy < -0.15:
                    # Predicted ray intersection on row y (since dy_up = -dy_img).
                    x_pred = tr["last_x"] + (vx / (-vy)) * float(dy)
                    err_ray = abs(c_x - x_pred)
                    d_vec_x, d_vec_y = dx, -float(dy)
                    norm = math.hypot(d_vec_x, d_vec_y) + 1e-6
                    cos_align = (d_vec_x * vx + d_vec_y * vy) / norm
                    if cos_align < 0.35:
                        continue
                    cost = err_ray
                else:
                    cost = abs(dx)
                gate = 3.0 + 0.35 * float(dy)
                if cost <= gate:
                    pairs.append((cost, ti, ci))

        pairs.sort(key=lambda item: item[0])
        used_t: set[int] = set()
        used_c: set[int] = set()
        for _, ti, ci in pairs:
            if ti in used_t or ci in used_c:
                continue
            used_t.add(ti)
            used_c.add(ci)
            c_x, c_y, c_vaf = clusters[ci]
            tracks[ti]["pts"].append((c_x, c_y))
            tracks[ti]["last_y"] = y
            tracks[ti]["last_x"] = c_x
            tracks[ti]["vaf"] = (float(c_vaf[0]), float(c_vaf[1]))

        for ci, (c_x, c_y, c_vaf) in enumerate(clusters):
            if ci not in used_c:
                tracks.append(
                    {
                        "pts": [(c_x, c_y)],
                        "last_y": y,
                        "last_x": c_x,
                        "vaf": (float(c_vaf[0]), float(c_vaf[1])),
                    }
                )

    polys: list[np.ndarray] = []
    for tr in tracks:
        pts = tr["pts"]
        if len(pts) < min_pts:
            continue
        arr = np.asarray(pts, dtype=np.float32)
        ys_span = float(arr[:, 1].max() - arr[:, 1].min()) * float(stride)
        if ys_span < min_yspan_px:
            continue
        # Convert stride-cell centers -> network pixel coordinates.
        arr = (arr + 0.5) * float(stride)
        polys.append(arr)
    return polys


def render_polylines_mask(
    polys: list[np.ndarray],
    image_size: tuple[int, int],
    widths: Sequence[float],
    device: torch.device,
) -> dict[float, torch.Tensor]:
    """Rasterize decoded polylines to boolean masks (1, 1, H, W) per width."""
    h, w = image_size
    out: dict[float, torch.Tensor] = {}
    for wd in widths:
        canvas = np.zeros((h, w), dtype=np.uint8)
        thick = max(1, int(round(wd)))
        for p in polys:
            if len(p) < 2:
                continue
            pts = np.round(p * 16.0).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [pts], isClosed=False, color=255, thickness=thick, lineType=cv2.LINE_AA, shift=4)
        out[float(wd)] = torch.from_numpy(canvas >= 127).to(device=device).view(1, 1, h, w)
    return out


@HEADS.register("LaneAFHead")
class LaneAFHead(BaseTaskHead):
    """Multi-task LaneAF (Mask + HAF + VAF) head using identical stride-2 encoder skips as SubLaneHead."""

    def __init__(
        self,
        task_name: str,
        in_channels: dict[str, int],
        in_strides: dict[str, int],
        in_stage: str = "s8_seg",
        skip_s4: str = "feat_s4",
        skip_s2: str = "feat_s2",
        stage_channels: Sequence[int] = (32, 16),
        stride: int = 2,
        decode_widths: Sequence[float] = (2.5, 6.0),
        decode_thr: float = 0.5,
        decode_on_eval: bool = True,
    ) -> None:
        super().__init__(
            task_name,
            in_channels,
            in_strides,
            in_stages=(in_stage, skip_s4, skip_s2),
        )
        self.in_stage = in_stage
        self.skip_s4 = skip_s4
        self.skip_s2 = skip_s2
        self.stride = int(stride)
        self.decode_widths = tuple(float(w) for w in decode_widths)
        self.decode_thr = float(decode_thr)
        self.decode_on_eval = bool(decode_on_eval)

        c1, c2 = int(stage_channels[0]), int(stage_channels[1])
        self.up1 = UpConvBlock(in_channels[in_stage], c1, skip_ch=in_channels[skip_s4])
        self.up2 = UpConvBlock(c1, c2, skip_ch=in_channels[skip_s2])
        self.refine = ConvBatchnormPReLU(c2, c2, kernel_size=3)

        self.mask_head = nn.Conv2d(c2, 1, kernel_size=1)
        self.haf_head = nn.Conv2d(c2, 1, kernel_size=1)
        self.vaf_head = nn.Conv2d(c2, 2, kernel_size=1)
        nn.init.constant_(self.mask_head.bias, -2.19)

    def decode(
        self,
        preds: dict[str, torch.Tensor],
        image_size: tuple[int, int],
        widths: Sequence[float] | None = None,
        thr: float | None = None,
    ) -> tuple[dict[float, torch.Tensor], list[list[np.ndarray]]]:
        wd_list = tuple(float(w) for w in (widths if widths is not None else self.decode_widths))
        t = float(self.decode_thr if thr is None else thr)
        probs = preds["mask_logits"].sigmoid().detach().cpu().numpy()
        hafs = preds["haf"].detach().cpu().numpy()
        vafs = preds["vaf"].detach().cpu().numpy()
        dev = preds["mask_logits"].device

        all_polys: list[list[np.ndarray]] = []
        per_w: dict[float, list[torch.Tensor]] = {w: [] for w in wd_list}
        for b in range(probs.shape[0]):
            polys_b = decode_laneaf_sample(probs[b, 0], hafs[b, 0], vafs[b], stride=self.stride, thr=t)
            all_polys.append(polys_b)
            masks_b = render_polylines_mask(polys_b, image_size, wd_list, dev)
            for w in wd_list:
                per_w[w].append(masks_b[w])
        return {w: torch.cat(per_w[w], dim=0) for w in wd_list}, all_polys

    def forward(
        self,
        features: FeaturePyramid,
        image_size: tuple[int, int],
        targets: Any = None,
        aux_inputs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        x = self.up1(features[self.in_stage], features[self.skip_s4])
        x = self.up2(x, features[self.skip_s2])
        x = self.refine(x)

        mask_logits = self.mask_head(x)
        haf = torch.tanh(self.haf_head(x))
        vaf = F.normalize(self.vaf_head(x).float(), dim=1, eps=1e-4).to(dtype=x.dtype)

        out: dict[str, Any] = {
            "mask_logits": mask_logits,
            "heat_logits": mask_logits,  # alias for eval scripts inspecting heat_logits
            "haf": haf,
            "vaf": vaf,
        }
        if not self.training:
            if self.decode_on_eval:
                masks, polys = self.decode(out, image_size=image_size)
                out["polylines"] = polys
                out["logits"] = _mask_to_logits(masks[self.decode_widths[0]])
                for w in self.decode_widths:
                    tag = str(w).rstrip("0").rstrip(".")
                    out[f"logits_w{tag}"] = _mask_to_logits(masks[w])
            else:
                ml_up = F.interpolate(mask_logits.float(), size=image_size, mode="bilinear", align_corners=False)
                out["logits"] = torch.cat([-ml_up, ml_up], dim=1)
        return out
