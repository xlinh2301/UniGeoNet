"""TriLoop-Net detection neck: light FPN + PAN over the step-tapped pyramid (loop_s8/16/32 -> det_s8/16/32)."""

from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F

from core.registry import NECKS
from core.types import FeaturePyramid
from models.layers import DepthwiseSeparableConv

from .base import BaseBackboneNeck


@NECKS.register("LoopPANNeck")
class LoopPANNeck(BaseBackboneNeck):
    def __init__(
        self,
        in_channels: dict[str, int],
        in_strides: dict[str, int],
        in_stages: tuple[str, str, str] = ("loop_s8", "loop_s16", "loop_s32"),
        out_channels: int = 128,
        out_stages: tuple[str, str, str] = ("det_s8", "det_s16", "det_s32"),
    ) -> None:
        super().__init__(in_channels, in_strides)
        for s in in_stages:
            if s not in in_channels:
                raise ValueError(f"LoopPANNeck missing stage '{s}'")
        self.in_stages = tuple(in_stages)
        self.out_stages = tuple(out_stages)
        self.lat_convs = nn.ModuleList([nn.Conv2d(in_channels[s], out_channels, 1) for s in in_stages])
        self.fpn_convs = nn.ModuleList([DepthwiseSeparableConv(out_channels, out_channels, 3) for _ in range(3)])
        self.pan_down = nn.ModuleList(
            [DepthwiseSeparableConv(out_channels, out_channels, 3, stride=2) for _ in range(2)]
        )
        self.pan_smooth = nn.ModuleList([DepthwiseSeparableConv(out_channels, out_channels, 3) for _ in range(3)])
        self._out_channels = {**in_channels, **{s: out_channels for s in out_stages}}
        self._out_strides = {**in_strides, out_stages[0]: 8, out_stages[1]: 16, out_stages[2]: 32}

    @property
    def out_channels(self) -> dict[str, int]:
        return dict(self._out_channels)

    @property
    def out_strides(self) -> dict[str, int]:
        return dict(self._out_strides)

    def forward(self, features: FeaturePyramid) -> FeaturePyramid:
        out = dict(features)
        c3, c4, c5 = (features[s] for s in self.in_stages)
        m5 = self.lat_convs[2](c5)
        m4 = self.lat_convs[1](c4) + F.interpolate(m5, size=c4.shape[-2:], mode="nearest")
        m3 = self.lat_convs[0](c3) + F.interpolate(m4, size=c3.shape[-2:], mode="nearest")
        p3, p4, p5 = self.fpn_convs[0](m3), self.fpn_convs[1](m4), self.fpn_convs[2](m5)
        b4 = self.pan_down[0](p3) + p4
        b5 = self.pan_down[1](b4) + p5
        out[self.out_stages[0]] = self.pan_smooth[0](p3)
        out[self.out_stages[1]] = self.pan_smooth[1](b4)
        out[self.out_stages[2]] = self.pan_smooth[2](b5)
        return out


from .paper_necks import SPPPANNeck  # noqa: E402


@NECKS.register("HybridLoopPANNeck")
class HybridLoopPANNeck(SPPPANNeck):
    """TriLiteNet's own det neck (SPPPAN on the stem's s8; same parameter names, so the TriLiteNet checkpoint loads
    fully) plus the looped-ViT pyramid added through zero-initialised 1x1 projections: at init the det path is exactly
    TriLiteNet-base, and the loop can only add global context on top."""

    def __init__(
        self,
        in_channels: dict[str, int],
        in_strides: dict[str, int],
        in_stage: str = "s8",
        out_channels: int = 128,
        out_stages: tuple[str, str, str] = ("det_s8", "det_s16", "det_s32"),
        loop_stages: tuple[str, str, str] = ("loop_s8", "loop_s16", "loop_s32"),
    ) -> None:
        super().__init__(in_channels, in_strides, in_stage=in_stage, out_channels=out_channels, out_stages=out_stages)
        self.loop_stages = tuple(loop_stages)
        self.loop_proj = nn.ModuleList([nn.Conv2d(in_channels[s], out_channels, 1) for s in self.loop_stages])
        for conv in self.loop_proj:
            nn.init.zeros_(conv.weight)
            nn.init.zeros_(conv.bias)

    def forward(self, features: FeaturePyramid) -> FeaturePyramid:
        out = super().forward(features)
        for proj, ls, os_ in zip(self.loop_proj, self.loop_stages, self.out_stages):
            out[os_] = out[os_] + proj(features[ls])
        return out
