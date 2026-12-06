"""Ablation Backbone (UniGeoNet + DWConv): UniGeoMixerBackbone with LinearGlobalBlocks replaced by DW-Conv blocks."""

from __future__ import annotations

import torch
import torch.nn as nn

from core.registry import BACKBONES
from core.types import FeaturePyramid

from .esp_backbones import ESPEncoderBackbone
from .unigeo_backbone import _DWDownsample


class _DWResBlock(nn.Module):
    """Pure depthwise-separable + pointwise bottleneck block (no attention), ~matched params."""

    def __init__(self, dim: int, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.net = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(dim, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


@BACKBONES.register("UniGeoDWBackbone")
class UniGeoDWBackbone(ESPEncoderBackbone):
    """ESP ConvStem + pure DW-Conv stages at 1/16 and 1/32 (E2 ablation vs Linear Global Mixer)."""

    def __init__(
        self,
        stem_variant: str = "base",
        in_channels: int = 3,
        s16_channels: int = 192,
        s32_channels: int = 256,
        s16_blocks: int = 4,
        s32_blocks: int = 4,
        mlp_ratio: float = 2.0,
    ) -> None:
        super().__init__(
            variant=stem_variant,
            family="trilitenet",
            in_channels=in_channels,
            include_b3=False,
            expose_feats=True,
        )
        c_s8 = self._out_channels["s8"]
        self.down_s16 = _DWDownsample(c_s8, s16_channels)
        self.stage4 = nn.Sequential(*[_DWResBlock(s16_channels, mlp_ratio=mlp_ratio) for _ in range(s16_blocks)])
        self.down_s32 = _DWDownsample(s16_channels, s32_channels)
        self.stage5 = nn.Sequential(*[_DWResBlock(s32_channels, mlp_ratio=mlp_ratio) for _ in range(s32_blocks)])
        self._out_channels.update({"s16": s16_channels, "s32": s32_channels})
        self._out_strides.update({"s16": 16, "s32": 32})

    def forward(self, x: torch.Tensor) -> FeaturePyramid:
        feats = dict(super().forward(x))
        s16 = self.stage4(self.down_s16(feats["s8"]))
        s32 = self.stage5(self.down_s32(s16))
        feats["s16"] = s16
        feats["s32"] = s32
        return feats
