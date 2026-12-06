"""Unified Geometric Lane Head (UniGeoLaneHead): SubLane + Instance Embedding + Polyline Tracer."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core.registry import HEADS
from core.types import FeaturePyramid
from models.layers import ConvBatchnormPReLU, UpConvBlock

from .base import BaseTaskHead
from .sublane_head import decode_sublane, sublane_peaks, _mask_to_logits


@HEADS.register("UniGeoLaneHead")
class UniGeoLaneHead(BaseTaskHead):
    """Predicts stride-2 (heat, offset, direction, instance_embed) for both mask & polyline decode."""

    def __init__(
        self,
        task_name: str,
        in_channels: dict[str, int],
        in_strides: dict[str, int],
        in_stage: str = "s8_seg",
        skip_s4: str | None = "feat_s4",
        skip_s2: str | None = "feat_s2",
        stage_channels: Sequence[int] = (32, 16),
        stride: int = 2,
        embed_dim: int = 4,
        decode_widths: Sequence[float] = (2.5, 6.0),
        decode_thr: float = 0.5,
        decode_nms: str = "normal",
        decode_polylines: bool = True,
    ) -> None:
        super().__init__(task_name, in_channels, in_strides, in_stages=[in_stage])
        self.in_stage = in_stage
        self.skip_s4 = skip_s4 if (skip_s4 and skip_s4 in in_channels) else None
        self.skip_s2 = skip_s2 if (skip_s2 and skip_s2 in in_channels) else None
        self.stride = int(stride)
        self.embed_dim = int(embed_dim)
        self.decode_widths = tuple(float(w) for w in decode_widths)
        self.decode_thr = float(decode_thr)
        self.decode_nms = str(decode_nms)
        self.decode_polylines = bool(decode_polylines)

        c8 = in_channels[in_stage]
        c4, c2 = int(stage_channels[0]), int(stage_channels[1])
        self.up4 = UpConvBlock(c8, c4)
        self.fuse4 = ConvBatchnormPReLU(c4 + (in_channels[self.skip_s4] if self.skip_s4 else 0), c4, 3)
        if self.stride == 2:
            self.up2 = UpConvBlock(c4, c2)
            self.fuse2 = ConvBatchnormPReLU(c2 + (in_channels[self.skip_s2] if self.skip_s2 else 0), c2, 3)
            c_out = c2
        else:
            self.up2 = None
            self.fuse2 = None
            c_out = c4

        self.heat_head = nn.Conv2d(c_out, 1, kernel_size=1)
        self.offset_head = nn.Conv2d(c_out, 2, kernel_size=1)
        self.dir_head = nn.Conv2d(c_out, 2, kernel_size=1)
        self.embed_head = nn.Conv2d(c_out, self.embed_dim, kernel_size=1) if self.embed_dim > 0 else None
        nn.init.constant_(self.heat_head.bias, -2.19)

    def forward(
        self,
        features: FeaturePyramid,
        image_size: tuple[int, int],
        targets: Any = None,
        aux_inputs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        x = self.up4(features[self.in_stage])
        if self.skip_s4:
            x = torch.cat([x, features[self.skip_s4]], dim=1)
        x = self.fuse4(x)
        if self.stride == 2 and self.up2 is not None and self.fuse2 is not None:
            x = self.up2(x)
            if self.skip_s2:
                x = torch.cat([x, features[self.skip_s2]], dim=1)
            x = self.fuse2(x)

        heat_logits = self.heat_head(x)
        offset = self.offset_head(x)
        direction = F.normalize(self.dir_head(x).float(), dim=1, eps=1e-4).to(dtype=x.dtype)
        embed = F.normalize(self.embed_head(x).float(), dim=1, eps=1e-4).to(dtype=x.dtype) if self.embed_head is not None else None

        out: dict[str, Any] = {
            "heat_logits": heat_logits,
            "offset": offset,
            "direction": direction,
            "embed": embed,
        }
        if not self.training:
            masks = decode_sublane(
                heat_logits.sigmoid(),
                offset,
                direction,
                self.stride,
                image_size,
                self.decode_widths,
                thr=self.decode_thr,
                nms=self.decode_nms,
            )
            out["logits"] = _mask_to_logits(masks[self.decode_widths[0]])
            if len(self.decode_widths) > 1:
                out["logits_w6"] = _mask_to_logits(masks[self.decode_widths[1]])
            if self.decode_polylines:
                out["polylines"] = self.trace_polylines(
                    heat_logits.sigmoid(), offset, direction, embed, image_size
                )
        return out

    @torch.no_grad()
    def trace_polylines(
        self,
        heat: torch.Tensor,
        offset: torch.Tensor,
        direction: torch.Tensor,
        embed: torch.Tensor | None,
        image_size: tuple[int, int],
        embed_thr: float = 0.65,
        min_points: int = 4,
    ) -> list[list[np.ndarray]]:
        """Group sub-pixel lane peaks into ordered polylines (x, y) per image via embedding + y-sort."""
        bi, centres, _, _ = sublane_peaks(
            heat, offset, direction, self.stride, thr=self.decode_thr, nms=self.decode_nms
        )
        bsz = heat.shape[0]
        if centres.numel() == 0:
            return [[] for _ in range(bsz)]

        if embed is not None:
            # Sample L2-normalized embedding at each peak cell
            _, _, h, w = embed.shape
            gx = (centres[:, 0] / float(self.stride) / w) * 2.0 - 1.0
            gy = (centres[:, 1] / float(self.stride) / h) * 2.0 - 1.0
            pts_norm = torch.stack([gx, gy], dim=-1)  # (N, 2)
            emb_list = []
            for b in range(bsz):
                m = bi == b
                if m.any():
                    g = pts_norm[m].view(1, -1, 1, 2)
                    sampled = F.grid_sample(embed[b : b + 1].float(), g, align_corners=False)
                    emb_list.append(sampled.view(self.embed_dim, -1).t())
                else:
                    emb_list.append(torch.zeros((0, self.embed_dim), device=heat.device))
        else:
            emb_list = [None] * bsz

        results: list[list[np.ndarray]] = []
        for b in range(bsz):
            m = bi == b
            pts_b = centres[m].cpu().numpy()
            if len(pts_b) < min_points:
                results.append([])
                continue
            emb_b = emb_list[b].cpu().numpy() if emb_list[b] is not None else None
            # Greedy cosine clustering on embedding (or x-proximity fallback)
            clusters: list[list[int]] = []
            centroids: list[np.ndarray] = []
            for idx in range(len(pts_b)):
                if emb_b is not None:
                    e = emb_b[idx]
                    best_c, best_sim = -1, -1.0
                    for ci, c_emb in enumerate(centroids):
                        sim = float(np.dot(e, c_emb))
                        if sim > best_sim:
                            best_sim, best_c = sim, ci
                    if best_c >= 0 and best_sim >= embed_thr:
                        clusters[best_c].append(idx)
                        n_c = len(clusters[best_c])
                        new_c = (centroids[best_c] * (n_c - 1) + e) / n_c
                        centroids[best_c] = new_c / (np.linalg.norm(new_c) + 1e-6)
                    else:
                        clusters.append([idx])
                        centroids.append(e.copy())
                else:
                    clusters.append([idx])

            lanes_b: list[np.ndarray] = []
            for cl in clusters:
                if len(cl) < min_points:
                    continue
                lane_pts = pts_b[cl]
                order = np.argsort(lane_pts[:, 1])[::-1]  # bottom-to-top
                lanes_b.append(lane_pts[order])
            results.append(lanes_b)
        return results
