"""Decoder segmentation heads for TwinLiteNet+, TriLiteNet, TwinMixing, and U-MobileViT."""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.registry import HEADS
from core.types import FeaturePyramid
from models.layers import (
    ConvBatchnormPReLU,
    DualBranchUpConvBlock,
    UMobileViTDecoderConcatLayer,
    UpConvBlock,
    UpSimpleBlock,
    get_upsample_block,
)

from .base import BaseTaskHead


@HEADS.register("UpConvSegHead")
class UpConvSegHead(BaseTaskHead):
    """TwinLiteNet+ (UCB->UCB->USB) and TriLiteNet (UpConvBlock->UpConvBlock->UpSimpleBlock) head."""

    def __init__(
        self,
        task_name: str,
        in_channels: dict[str, int],
        in_strides: dict[str, int],
        in_stage: str = "s8",
        skip_s4: str = "img_s4",
        skip_s2: str = "img_s2",
        stage_channels: tuple[int, int] = (32, 8),
        num_classes: int = 2,
        final_block: str = "ucb_last",
        refine_at_s2: bool = False,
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
        self.refine_at_s2 = bool(refine_at_s2)
        c1, c2 = stage_channels
        self.up1 = UpConvBlock(in_channels[in_stage], c1, skip_ch=in_channels[skip_s4])
        self.up2 = UpConvBlock(c1, c2, skip_ch=in_channels[skip_s2])
        if self.refine_at_s2:
            self.out_block: nn.Module = nn.Sequential(
                ConvBatchnormPReLU(c2, c2, kernel_size=3),
                nn.Conv2d(c2, num_classes, kernel_size=1),
            )
        elif final_block == "simple":
            self.out_block = UpSimpleBlock(c2, num_classes)
        else:
            self.out_block = UpConvBlock(c2, num_classes, last=True)

    def forward(
        self,
        features: FeaturePyramid,
        image_size: tuple[int, int],
        targets: Any = None,
        aux_inputs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        x = self.up1(features[self.in_stage], features[self.skip_s4])
        x = self.up2(x, features[self.skip_s2])
        logits = self.out_block(x)
        if logits.shape[-2:] != image_size:
            logits = F.interpolate(logits, size=image_size, mode="bilinear", align_corners=False)
        return {"logits": logits}


@HEADS.register("DualBranchSegHead")
class DualBranchSegHead(BaseTaskHead):
    """TwinMixing Dual Branch Upsampling (DBU) decoder head."""

    def __init__(
        self,
        task_name: str,
        in_channels: dict[str, int],
        in_strides: dict[str, int],
        in_stage: str = "s8",
        stage_channels: tuple[int, int] = (32, 8),
        num_classes: int = 2,
    ) -> None:
        super().__init__(
            task_name,
            in_channels,
            in_strides,
            in_stages=(in_stage, "img_s4", "img_s2"),
        )
        self.in_stage = in_stage
        c1, c2 = stage_channels
        self.up1 = DualBranchUpConvBlock(in_channels[in_stage], c1, skip_ch=in_channels["img_s4"])
        self.up2 = DualBranchUpConvBlock(c1, c2, skip_ch=in_channels["img_s2"])
        self.out_block = DualBranchUpConvBlock(c2, num_classes, last=True)

    def forward(
        self,
        features: FeaturePyramid,
        image_size: tuple[int, int],
        targets: Any = None,
        aux_inputs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        x = self.up1(features[self.in_stage], features["img_s4"])
        x = self.up2(x, features["img_s2"])
        logits = self.out_block(x)
        if logits.shape[-2:] != image_size:
            logits = F.interpolate(logits, size=image_size, mode="bilinear", align_corners=False)
        return {"logits": logits}


@HEADS.register("UMobileViTSegHead")
class UMobileViTSegHead(BaseTaskHead):
    """U-MobileViT UpsampleHead with additive stem skips (s4, s2) and depthwise classifier."""

    def __init__(
        self,
        task_name: str,
        in_channels: dict[str, int],
        in_strides: dict[str, int],
        in_stage: str = "dec_s8",
        num_classes: int = 2,
        dropout_p: float = 0.1,
        norm_groups: int = 4,
        bias: bool = True,
    ) -> None:
        super().__init__(
            task_name,
            in_channels,
            in_strides,
            in_stages=(in_stage, "s4", "s2"),
        )
        self.in_stage = in_stage
        d_model = in_channels[in_stage]
        c4 = max(1, d_model // 2)
        c2 = max(1, d_model // 4)
        c1 = max(1, d_model // 8)

        self.up_x2 = nn.Sequential(
            nn.Conv2d(d_model, c4, kernel_size=1, bias=bias),
            get_upsample_block(c4, bias=bias),
        )
        self.add_s4 = UMobileViTDecoderConcatLayer(
            c4, dropout_p=dropout_p, norm_groups=min(norm_groups, c4), bias=bias
        )
        self.up_x4 = nn.Sequential(
            nn.Conv2d(c4, c2, kernel_size=1, bias=bias),
            get_upsample_block(c2, bias=bias),
        )
        self.add_s2 = UMobileViTDecoderConcatLayer(
            c2, dropout_p=dropout_p, norm_groups=min(norm_groups, c2), bias=bias
        )
        self.up_x8 = nn.Sequential(
            nn.Conv2d(c2, c1, kernel_size=1, bias=bias),
            get_upsample_block(c1, bias=bias),
        )
        self.classifier = nn.Sequential(
            nn.Conv2d(c1, c1, kernel_size=3, padding=1, groups=c1, bias=bias),
            nn.ReLU(),
            nn.Conv2d(c1, num_classes, kernel_size=1, bias=bias),
        )

    def forward(
        self,
        features: FeaturePyramid,
        image_size: tuple[int, int],
        targets: Any = None,
        aux_inputs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        z = self.add_s4(self.up_x2(features[self.in_stage]), features["s4"])
        z = self.add_s2(self.up_x4(z), features["s2"])
        z = self.up_x8(z)
        logits = self.classifier(z)
        if logits.shape[-2:] != image_size:
            logits = F.interpolate(logits, size=image_size, mode="bilinear", align_corners=False)
        return {"logits": logits}
