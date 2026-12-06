"""Dual-Channel Geometric Lane Field Head (H_all for BDD, H_ego for CULane/CurveLanes)."""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.registry import HEADS
from core.types import FeaturePyramid
from models.layers import ConvBatchnormPReLU, UpConvBlock

from .base import BaseTaskHead
from .sublane_head import _mask_to_logits, decode_sublane


@HEADS.register("UniGeoDualHead")
@HEADS.register("DualGeoLaneHead")
class DualGeoLaneHead(BaseTaskHead):
    """Predicts stride-2 (H_all, H_ego, offset, direction, embed) sharing O, D, E."""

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
        decode_channel: str = "all",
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
        self.decode_channel = str(decode_channel)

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

        self.heat_all_head = nn.Conv2d(c_out, 1, kernel_size=1)
        self.heat_ego_head = nn.Conv2d(c_out, 1, kernel_size=1)
        self.offset_head = nn.Conv2d(c_out, 2, kernel_size=1)
        self.dir_head = nn.Conv2d(c_out, 2, kernel_size=1)
        self.embed_head = nn.Conv2d(c_out, self.embed_dim, kernel_size=1) if self.embed_dim > 0 else None
        nn.init.constant_(self.heat_all_head.bias, -2.19)
        nn.init.constant_(self.heat_ego_head.bias, -2.19)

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

        heat_all_logits = self.heat_all_head(x)
        heat_ego_logits = self.heat_ego_head(x)
        offset = self.offset_head(x)
        direction = F.normalize(self.dir_head(x).float(), dim=1, eps=1e-4).to(dtype=x.dtype)
        embed = F.normalize(self.embed_head(x).float(), dim=1, eps=1e-4).to(dtype=x.dtype) if self.embed_head is not None else None

        active_heat = heat_ego_logits if self.decode_channel == "ego" else heat_all_logits
        out: dict[str, Any] = {
            "heat_logits": active_heat,
            "heat_all_logits": heat_all_logits,
            "heat_ego_logits": heat_ego_logits,
            "offset": offset,
            "direction": direction,
            "embed": embed,
        }
        if not self.training:
            masks = decode_sublane(
                active_heat.sigmoid(),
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
        return out
