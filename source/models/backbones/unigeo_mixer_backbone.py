"""UniGeoNet + Mixer backbone: inherits ESPEncoderBackbone with Linear Global Mixer at 1/16 and 1/32."""

from __future__ import annotations

import torch
import torch.nn as nn

from core.registry import BACKBONES
from core.types import FeaturePyramid

from .esp_backbones import ESPEncoderBackbone
from .unigeo_backbone import _DWDownsample, _LinearGlobalBlock


@BACKBONES.register("UniGeoMixerBackbone")
class UniGeoMixerBackbone(ESPEncoderBackbone):
    """ESPEncoderBackbone + Linear Global Mixer at 1/16 and 1/32 stages."""

    def __init__(
        self,
        stem_variant: str = "base",
        in_channels: int = 3,
        s16_channels: int = 192,
        s32_channels: int = 256,
        s16_blocks: int = 2,
        s32_blocks: int = 2,
        num_heads: int = 8,
        mlp_ratio: float = 1.5,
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
        self.stage4 = nn.Sequential(
            *[_LinearGlobalBlock(s16_channels, num_heads=num_heads, mlp_ratio=mlp_ratio) for _ in range(s16_blocks)]
        )
        self.down_s32 = _DWDownsample(s16_channels, s32_channels)
        self.stage5 = nn.Sequential(
            *[_LinearGlobalBlock(s32_channels, num_heads=num_heads, mlp_ratio=mlp_ratio) for _ in range(s32_blocks)]
        )
        self._out_channels.update({"s16": s16_channels, "s32": s32_channels})
        self._out_strides.update({"s16": 16, "s32": 32})

    def forward(self, x: torch.Tensor) -> FeaturePyramid:
        feats = dict(super().forward(x))
        s16 = self.stage4(self.down_s16(feats["s8"]))
        s32 = self.stage5(self.down_s32(s16))
        feats["s16"] = s16
        feats["s32"] = s32
        return feats
