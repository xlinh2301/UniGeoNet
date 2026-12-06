"""UniGeoNet multi-scale detection neck (UniGeoPANNeck / PAN-C2): fuses stride-4 C2 into det_s8 and adds SPPF."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.registry import NECKS
from core.types import FeaturePyramid
from models.layers import DepthwiseSeparableConv

from .base import BaseBackboneNeck


class _LightSPPF(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 5) -> None:
        super().__init__()
        mid = in_ch // 2
        self.cv1 = nn.Sequential(nn.Conv2d(in_ch, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.SiLU(inplace=True))
        self.pool = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.cv2 = nn.Sequential(nn.Conv2d(mid * 4, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch), nn.SiLU(inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.cv1(x)
        y1 = self.pool(x1)
        y2 = self.pool(y1)
        y3 = self.pool(y2)
        return self.cv2(torch.cat([x1, y1, y2, y3], dim=1))


@NECKS.register("UniGeoPANNeck")
class UniGeoPANNeck(BaseBackboneNeck):
    """High-res C2->s8 fusion + SPPF + FPN-PAN for detection, plus s8_global for Seg/Lane."""

    def __init__(
        self,
        in_channels: dict[str, int],
        in_strides: dict[str, int],
        in_stages: tuple[str, str, str] = ("s8", "s16", "s32"),
        c2_stage: str = "feat_s4",
        out_channels: int = 128,
        out_stages: tuple[str, str, str] = ("det_s8", "det_s16", "det_s32"),
        seg_stage: str | None = "s8_seg",
    ) -> None:
        super().__init__(in_channels, in_strides)
        self.in_stages = tuple(in_stages)
        self.c2_stage = c2_stage if c2_stage in in_channels else None
        self.out_stages = tuple(out_stages)
        self.seg_stage = seg_stage if (seg_stage and seg_stage in in_channels) else None

        c3_in, c4_in, c5_in = (in_channels[s] for s in self.in_stages)
        if self.c2_stage is not None:
            self.c2_down = DepthwiseSeparableConv(in_channels[self.c2_stage], out_channels, 3, stride=2)
        else:
            self.c2_down = None

        # Post-CAAM global context injection (zero-init residual, GroupNorm so eval stats cannot drift)
        if self.seg_stage is not None:
            seg_ch = in_channels[self.seg_stage]
            self.s16_to_seg = nn.Sequential(
                nn.Conv2d(c4_in, seg_ch, kernel_size=1, bias=False),
                nn.GroupNorm(1, seg_ch),
                nn.SiLU(inplace=True),
            )
            self.global_scale = nn.Parameter(torch.zeros(1, seg_ch, 1, 1))
        else:
            self.s16_to_seg = None
            self.global_scale = None

        self.sppf = _LightSPPF(c5_in, out_channels)
        self.lat_convs = nn.ModuleList([
            nn.Conv2d(c3_in, out_channels, 1),
            nn.Conv2d(c4_in, out_channels, 1),
        ])
        self.fpn_convs = nn.ModuleList([DepthwiseSeparableConv(out_channels, out_channels, 3) for _ in range(3)])
        self.pan_down = nn.ModuleList([
            DepthwiseSeparableConv(out_channels, out_channels, 3, stride=2) for _ in range(2)
        ])
        self.pan_smooth = nn.ModuleList([DepthwiseSeparableConv(out_channels, out_channels, 3) for _ in range(3)])

        self._out_channels = {
            **in_channels,
            **{s: out_channels for s in out_stages},
        }
        self._out_strides = {
            **in_strides,
            out_stages[0]: 8,
            out_stages[1]: 16,
            out_stages[2]: 32,
        }

    @property
    def out_channels(self) -> dict[str, int]:
        return dict(self._out_channels)

    @property
    def out_strides(self) -> dict[str, int]:
        return dict(self._out_strides)

    def forward(self, features: FeaturePyramid) -> FeaturePyramid:
        out = dict(features)
        c3, c4, c5 = (features[s] for s in self.in_stages)

        if self.s16_to_seg is not None and self.global_scale is not None and self.seg_stage is not None:
            c4_up = F.interpolate(self.s16_to_seg(c4), size=out[self.seg_stage].shape[-2:], mode="bilinear", align_corners=False)
            out[self.seg_stage] = out[self.seg_stage] + self.global_scale * c4_up

        m5 = self.sppf(c5)
        m4 = self.lat_convs[1](c4) + F.interpolate(m5, size=c4.shape[-2:], mode="nearest")
        m3 = self.lat_convs[0](c3) + F.interpolate(m4, size=c3.shape[-2:], mode="nearest")
        if self.c2_down is not None and self.c2_stage is not None:
            m3 = m3 + self.c2_down(features[self.c2_stage])

        p3, p4, p5 = self.fpn_convs[0](m3), self.fpn_convs[1](m4), self.fpn_convs[2](m5)
        b4 = self.pan_down[0](p3) + p4
        b5 = self.pan_down[1](b4) + p5
        out[self.out_stages[0]] = self.pan_smooth[0](p3)
        out[self.out_stages[1]] = self.pan_smooth[1](b4)
        out[self.out_stages[2]] = self.pan_smooth[2](b5)
        return out
