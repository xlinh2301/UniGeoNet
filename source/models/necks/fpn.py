"""Standard FPN and pass-through neck implementations."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.registry import NECKS
from core.types import FeaturePyramid

from .base import BaseBackboneNeck


@NECKS.register("IdentityNeck")
class IdentityNeck(BaseBackboneNeck):
    """Pass-through neck forwarding selected stages unchanged."""

    def __init__(
        self,
        in_channels: dict[str, int],
        in_strides: dict[str, int],
        out_stages: Sequence[str] | None = None,
    ) -> None:
        super().__init__(in_channels, in_strides)
        stages = tuple(out_stages) if out_stages is not None else tuple(in_channels.keys())
        missing = [s for s in stages if s not in in_channels]
        if missing:
            raise ValueError(f"IdentityNeck stages missing from backbone: {missing}")
        self._stages = stages
        self._out_channels = {s: in_channels[s] for s in stages}
        self._out_strides = {s: in_strides[s] for s in stages}

    @property
    def out_channels(self) -> dict[str, int]:
        return dict(self._out_channels)

    @property
    def out_strides(self) -> dict[str, int]:
        return dict(self._out_strides)

    def forward(self, features: FeaturePyramid) -> FeaturePyramid:
        return {s: features[s] for s in self._stages}


@NECKS.register("SimpleFPNNeck")
class SimpleFPNNeck(BaseBackboneNeck):
    """Lightweight top-down FPN projecting selected stages to unified channel width."""

    def __init__(
        self,
        in_channels: dict[str, int],
        in_strides: dict[str, int],
        out_channels: int = 128,
        in_stages: Sequence[str] = ("s8", "s16", "s32"),
    ) -> None:
        super().__init__(in_channels, in_strides)
        missing = [s for s in in_stages if s not in in_channels]
        if missing:
            raise ValueError(f"SimpleFPNNeck stages missing from backbone: {missing}")

        # Sort coarse-to-fine by stride descending so top-down fusion is order-independent.
        ordered = tuple(sorted(in_stages, key=lambda s: in_strides[s], reverse=True))
        self._ordered_stages = ordered
        self.lateral_convs = nn.ModuleDict(
            {
                s: nn.Conv2d(in_channels[s], out_channels, kernel_size=1, bias=False)
                for s in ordered
            }
        )
        self.output_convs = nn.ModuleDict(
            {
                s: nn.Sequential(
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
                for s in ordered
            }
        )
        self._out_channels = {s: out_channels for s in ordered}
        self._out_strides = {s: in_strides[s] for s in ordered}

    @property
    def out_channels(self) -> dict[str, int]:
        return dict(self._out_channels)

    @property
    def out_strides(self) -> dict[str, int]:
        return dict(self._out_strides)

    def forward(self, features: FeaturePyramid) -> FeaturePyramid:
        laterals = {s: self.lateral_convs[s](features[s]) for s in self._ordered_stages}
        fused: dict[str, torch.Tensor] = {}
        prev: torch.Tensor | None = None
        for s in self._ordered_stages:
            cur = laterals[s]
            if prev is not None:
                cur = cur + F.interpolate(prev, size=cur.shape[-2:], mode="bilinear", align_corners=False)
            fused[s] = self.output_convs[s](cur)
            prev = cur
        return fused
