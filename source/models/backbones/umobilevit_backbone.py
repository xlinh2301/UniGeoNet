"""U-MobileViT encoder backbone emitting stem and hierarchical transformer stages."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from core.registry import BACKBONES
from core.types import FeaturePyramid
from models.layers import UMobileViTEncoderLayer, get_downsample_block

from .base import BaseBackbone

_STAGE_TO_STRIDE = {"s2": 2, "s4": 4, "s8": 8, "s16": 16, "s32": 32, "s64": 64}


@BACKBONES.register("UMobileViTBackbone")
class UMobileViTBackbone(BaseBackbone):
    """U-MobileViT encoder (2026) with separable self-attention stages."""

    def __init__(
        self,
        in_channels: int = 3,
        d_model: int = 64,
        alpha: float = 1.0,
        expansion_factor: float = 3.0,
        patch_size: tuple[int, int] = (2, 2),
        dropout_p: float = 0.1,
        norm_groups: int = 4,
        bias: bool = True,
        num_transformer_block: int = 2,
        out_stages: Sequence[str] = ("s2", "s4", "s8", "s16", "s32", "s64"),
    ) -> None:
        super().__init__()
        width = max(8, int(alpha * d_model))
        c2 = max(1, width // 4)
        c4 = max(1, width // 2)

        self.stem_s2 = nn.Sequential(
            nn.Conv2d(in_channels, c2, 3, stride=2, padding=1, bias=bias),
            nn.ReLU(),
        )
        self.stem_s4 = nn.Sequential(
            nn.Conv2d(c2, c4, 3, stride=2, padding=1, bias=bias),
            nn.ReLU(),
            nn.GroupNorm(min(norm_groups, c4), c4),
        )
        self.stem_s8 = nn.Sequential(
            nn.Conv2d(c4, width, 3, stride=2, padding=1, bias=bias),
            nn.ReLU(),
            nn.GroupNorm(min(norm_groups, width), width),
        )

        layer_kw = dict(
            in_channels=width,
            expansion_factor=expansion_factor,
            dropout_p=dropout_p,
            norm_groups=min(norm_groups, width),
            bias=bias,
            num_transformer_block=num_transformer_block,
        )
        self.stage_s16 = nn.Sequential(
            get_downsample_block(width, bias=bias),
            UMobileViTEncoderLayer(patch_size=patch_size, **layer_kw),
        )
        self.stage_s32 = nn.Sequential(
            get_downsample_block(width, bias=bias),
            UMobileViTEncoderLayer(patch_size=patch_size, **layer_kw),
            UMobileViTEncoderLayer(patch_size=patch_size, **layer_kw),
        )
        self.stage_s64 = nn.Sequential(
            get_downsample_block(width, bias=bias),
            UMobileViTEncoderLayer(patch_size=(1, 1), **layer_kw),
            UMobileViTEncoderLayer(patch_size=(1, 1), **layer_kw),
        )

        channels = {
            "s2": c2,
            "s4": c4,
            "s8": width,
            "s16": width,
            "s32": width,
            "s64": width,
        }
        self._out_stages = tuple(out_stages)
        self._out_channels = {s: channels[s] for s in self._out_stages}
        self._out_strides = {s: _STAGE_TO_STRIDE[s] for s in self._out_stages}

    @property
    def out_channels(self) -> dict[str, int]:
        return dict(self._out_channels)

    @property
    def out_strides(self) -> dict[str, int]:
        return dict(self._out_strides)

    def forward(self, x: torch.Tensor) -> FeaturePyramid:
        s2 = self.stem_s2(x)
        s4 = self.stem_s4(s2)
        s8 = self.stem_s8(s4)
        s16 = self.stage_s16(s8)
        s32 = self.stage_s32(s16)
        s64 = self.stage_s64(s32)
        all_feats = {"s2": s2, "s4": s4, "s8": s8, "s16": s16, "s32": s32, "s64": s64}
        return {s: all_feats[s] for s in self._out_stages}
