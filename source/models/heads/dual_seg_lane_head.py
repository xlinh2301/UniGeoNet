"""Dual-Channel Segmentation Lane Head (seg_all + seg_ego + discriminative embed) for fair co-train ablation."""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.registry import HEADS
from core.types import FeaturePyramid
from models.layers import ConvBatchnormPReLU, UpConvBlock

from .base import BaseTaskHead


@HEADS.register("DualSegLaneHead")
class DualSegLaneHead(BaseTaskHead):
    """Dual-output binary lane segmentation + stride-2 instance embedding using feat_s4/feat_s2 skips."""

    def __init__(
        self,
        task_name: str,
        in_channels: dict[str, int],
        in_strides: dict[str, int],
        in_stage: str = "s8_seg",
        skip_s4: str = "feat_s4",
        skip_s2: str = "feat_s2",
        stage_channels: Sequence[int] = (32, 16),
        embed_dim: int = 4,
        decode_channel: str = "all",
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
        self.embed_dim = int(embed_dim)
        self.decode_channel = str(decode_channel)

        c1, c2 = int(stage_channels[0]), int(stage_channels[1])
        self.up1 = UpConvBlock(in_channels[in_stage], c1, skip_ch=in_channels[skip_s4])
        self.up2 = UpConvBlock(c1, c2, skip_ch=in_channels[skip_s2])
        self.refine = ConvBatchnormPReLU(c2, c2, kernel_size=3)

        self.seg_all_head = nn.Conv2d(c2, 2, kernel_size=1)
        self.seg_ego_head = nn.Conv2d(c2, 2, kernel_size=1)
        self.embed_head = nn.Conv2d(c2, self.embed_dim, kernel_size=1) if self.embed_dim > 0 else None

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

        seg_all_logits = F.interpolate(self.seg_all_head(x), size=image_size, mode="bilinear", align_corners=False)
        seg_ego_logits = F.interpolate(self.seg_ego_head(x), size=image_size, mode="bilinear", align_corners=False)
        embed = (
            F.normalize(self.embed_head(x).float(), dim=1, eps=1e-4).to(dtype=x.dtype)
            if self.embed_head is not None
            else None
        )
        logits = seg_ego_logits if self.decode_channel == "ego" else seg_all_logits
        return {
            "logits": logits,
            "seg_all_logits": seg_all_logits,
            "seg_ego_logits": seg_ego_logits,
            "embed": embed,
        }
