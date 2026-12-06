"""Centerline + sub-pixel offset lane head for width-agnostic decoding (F2)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.registry import HEADS
from core.types import FeaturePyramid
from models.layers import UpConvBlock, UpSimpleBlock

from .base import BaseTaskHead


def _dilate_prob(prob: torch.Tensor, radius: float) -> torch.Tensor:
    """Morphological soft/binary dilation of a (B, 1, H, W) probability map."""
    if radius <= 0.0:
        return prob
    r_int = int(round(radius))
    if r_int <= 0:
        return prob
    k = 2 * r_int + 1
    return F.max_pool2d(prob, kernel_size=k, stride=1, padding=r_int)


def _snap_centerline_prob(
    prob: torch.Tensor,
    offset: torch.Tensor,
    snap_thr: float = 0.25,
) -> torch.Tensor:
    """Snap pixels with prob >= snap_thr by (dy, dx) onto sub-pixel centerline via bilinear splat."""
    orig_dtype = prob.dtype
    prob_f = torch.nan_to_num(prob.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    off_f = torch.nan_to_num(offset.float(), nan=0.0, posinf=0.0, neginf=0.0)
    b, _, h, w = prob_f.shape
    device = prob_f.device

    p_flat = prob_f.view(b, h * w)
    dy = off_f[:, 0].view(b, h * w)
    dx = off_f[:, 1].view(b, h * w)

    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    base_y = yy.reshape(1, h * w).expand(b, -1)
    base_x = xx.reshape(1, h * w).expand(b, -1)

    ty = (base_y + dy).clamp(0.0, float(h - 1))
    tx = (base_x + dx).clamp(0.0, float(w - 1))

    y0 = ty.floor().long().clamp(0, h - 1)
    x0 = tx.floor().long().clamp(0, w - 1)
    y1 = (y0 + 1).clamp(0, h - 1)
    x1 = (x0 + 1).clamp(0, w - 1)

    wy = (ty - y0.float()).clamp(0.0, 1.0)
    wx = (tx - x0.float()).clamp(0.0, 1.0)

    active = (p_flat >= snap_thr).float()
    val = p_flat * active

    out = prob_f.new_zeros((b, h * w))
    for iy, wy_i in ((y0, 1.0 - wy), (y1, wy)):
        for ix, wx_i in ((x0, 1.0 - wx), (x1, wx)):
            idx = (iy * w + ix).clamp(0, h * w - 1)
            w_val = val * (wy_i * wx_i)
            out.scatter_reduce_(1, idx, w_val, reduce="amax", include_self=True)

    return out.view(b, 1, h, w).to(dtype=orig_dtype)


@HEADS.register("CenterlineOffsetLaneHead")
class CenterlineOffsetLaneHead(BaseTaskHead):
    """Predicts 1px centerline probability + (dy, dx) sub-pixel offset + width-agnostic decode."""

    def __init__(
        self,
        task_name: str,
        in_channels: dict[str, int],
        in_strides: dict[str, int],
        in_stage: str = "s8_seg",
        stage_channels: tuple[int, int] = (32, 16),
        max_offset: float = 2.0,
        decode_snap: bool = True,
        snap_thr: float = 0.25,
        decode_radius: float = 0.0,
    ) -> None:
        super().__init__(
            task_name,
            in_channels,
            in_strides,
            in_stages=(in_stage, "img_s4", "img_s2"),
        )
        self.in_stage = in_stage
        self.max_offset = float(max_offset)
        self.decode_snap = bool(decode_snap)
        self.snap_thr = float(snap_thr)
        self.decode_radius = float(decode_radius)

        c1, c2 = stage_channels
        self.up1 = UpConvBlock(in_channels[in_stage], c1, skip_ch=in_channels["img_s4"])
        self.up2 = UpConvBlock(c1, c2, skip_ch=in_channels["img_s2"])
        self.up_out = UpSimpleBlock(c2, c2)
        self.center_head = nn.Conv2d(c2, 1, kernel_size=1)
        self.offset_head = nn.Conv2d(c2, 2, kernel_size=1)
        nn.init.zeros_(self.offset_head.weight)
        nn.init.zeros_(self.offset_head.bias)

    def forward(
        self,
        features: FeaturePyramid,
        image_size: tuple[int, int],
        targets: Any = None,
        aux_inputs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        x = self.up1(features[self.in_stage], features["img_s4"])
        x = self.up2(x, features["img_s2"])
        x = self.up_out(x)
        if x.shape[-2:] != image_size:
            x = F.interpolate(x, size=image_size, mode="bilinear", align_corners=False)

        center_logits = self.center_head(x)
        offset = torch.tanh(self.offset_head(x)) * self.max_offset

        if self.training:
            logits = center_logits
        else:
            prob = torch.sigmoid(center_logits)
            if self.decode_snap:
                prob = _snap_centerline_prob(prob, offset, snap_thr=self.snap_thr)
            if self.decode_radius > 0.0:
                prob = _dilate_prob(prob, self.decode_radius)
            prob_clamped = prob.clamp(1e-4, 1.0 - 1e-4)
            logits = torch.log(prob_clamped / (1.0 - prob_clamped))

        return {
            "logits": logits,
            "center_logits": center_logits,
            "offset": offset,
        }
