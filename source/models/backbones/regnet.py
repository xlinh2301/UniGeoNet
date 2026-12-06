"""RegNetX backbone with optional Squeeze-and-Excitation (UniPercepNet-S)."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from core.registry import BACKBONES
from core.types import FeaturePyramid
from models.layers import ChannelAttention

from .base import BaseBackbone
from .pretrained import load_backbone_weights

_STAGE_TO_STRIDE = {"s4": 4, "s8": 8, "s16": 16, "s32": 32}

_REGNET_ARCHS: dict[str, dict[str, float | int]] = {
    "regnetx_400mf": dict(w0=24, wa=24.48, wm=2.54, group_w=16, depth=22, bot_mul=1.0),
    "regnetx_800mf": dict(w0=56, wa=35.73, wm=2.28, group_w=16, depth=16, bot_mul=1.0),
    "regnetx_1.6gf": dict(w0=80, wa=34.01, wm=2.25, group_w=24, depth=18, bot_mul=1.0),
    "regnetx_3.2gf": dict(w0=88, wa=26.31, wm=2.25, group_w=48, depth=25, bot_mul=1.0),
    "regnetx_4.0gf": dict(w0=96, wa=38.65, wm=2.43, group_w=40, depth=23, bot_mul=1.0),
    "regnetx_6.4gf": dict(w0=184, wa=60.83, wm=2.07, group_w=56, depth=17, bot_mul=1.0),
    "regnetx_8.0gf": dict(w0=80, wa=49.56, wm=2.88, group_w=120, depth=23, bot_mul=1.0),
}


def _quantize_float(f: float, q: int) -> int:
    return int(round(f / q) * q)


def _generate_regnet_stages(
    w0: int, wa: float, wm: float, depth: int, divisor: int = 8
) -> tuple[list[int], list[int], list[int]]:
    assert wa > 0 and w0 > 0 and wm > 1 and w0 % divisor == 0
    ws_cont = np.arange(depth) * wa + w0
    ks = np.round(np.log(ws_cont / w0) / np.log(wm))
    ws = w0 * np.power(wm, ks)
    ws = np.round(ws / divisor) * divisor
    _, count = np.unique(ws, return_counts=True)
    stage_widths = [int(w) for w in np.unique(ws).tolist()]
    stage_blocks = [int(c) for c in count.tolist()]
    return stage_widths, stage_blocks, [len(stage_widths)]


def _adjust_width_group(
    widths: list[int], bot_muls: list[float], group_ws: list[int]
) -> tuple[list[int], list[int]]:
    ws_bot = [int(round(w * b)) for w, b in zip(widths, bot_muls)]
    gws = [min(gw, wb) for gw, wb in zip(group_ws, ws_bot)]
    ws_bot = [max(gw, _quantize_float(wb, gw)) for wb, gw in zip(ws_bot, gws)]
    adj_widths = [int(round(wb / b)) for wb, b in zip(ws_bot, bot_muls)]
    return adj_widths, gws


class _RegNetBottleneck(nn.Module):
    """Grouped RegNetX bottleneck with optional SE channel attention before residual add."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int,
        group_width: int,
        bot_mul: float = 1.0,
        se_on: bool = False,
        se_reduction: int = 16,
    ) -> None:
        super().__init__()
        mid_ch = max(1, int(round(out_ch * bot_mul)))
        groups = max(1, mid_ch // group_width)

        self.conv1 = nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_ch)
        self.conv2 = nn.Conv2d(
            mid_ch, mid_ch, kernel_size=3, stride=stride, padding=1, groups=groups, bias=False
        )
        self.bn2 = nn.BatchNorm2d(mid_ch)
        self.conv3 = nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.se = ChannelAttention(out_ch, reduction_rate=se_reduction) if se_on else None

        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.downsample = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.se is not None:
            out = self.se(out)
        return self.relu(out + identity)


@BACKBONES.register("RegNetBackbone")
class RegNetBackbone(BaseBackbone):
    """RegNetX backbone matching UniPercepNet-S (RegNetX-4.0GF + SE -> 1360ch at s32)."""

    def __init__(
        self,
        arch: str = "regnetx_4.0gf",
        in_channels: int = 3,
        stem_channels: int = 32,
        out_stages: Sequence[str] = ("s32",),
        se_on: bool = True,
        se_reduction: int = 16,
        frozen_stages: int = 0,
        pretrained_path: str | None = None,
    ) -> None:
        super().__init__()
        if arch not in _REGNET_ARCHS:
            raise ValueError(f"Unsupported RegNet '{arch}'; expected one of {sorted(_REGNET_ARCHS)}")
        invalid = [s for s in out_stages if s not in _STAGE_TO_STRIDE]
        if invalid:
            raise ValueError(f"Invalid out_stages {invalid}")

        spec = _REGNET_ARCHS[arch]
        stage_widths, stage_blocks, _ = _generate_regnet_stages(
            int(spec["w0"]), float(spec["wa"]), float(spec["wm"]), int(spec["depth"])
        )
        bot_muls = [float(spec["bot_mul"])] * len(stage_widths)
        group_ws = [int(spec["group_w"])] * len(stage_widths)
        stage_widths, group_ws = _adjust_width_group(stage_widths, bot_muls, group_ws)

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, stem_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(stem_channels),
            nn.ReLU(inplace=True),
        )

        stage_names = ("s4", "s8", "s16", "s32")
        max_stride = max(_STAGE_TO_STRIDE[s] for s in out_stages)
        self.stages = nn.ModuleDict()
        cur_ch = stem_channels
        stage_channels: dict[str, int] = {}

        for stage_name, width, num_blocks, gw, bm in zip(
            stage_names, stage_widths, stage_blocks, group_ws, bot_muls
        ):
            if _STAGE_TO_STRIDE[stage_name] > max_stride:
                break
            blocks = []
            for blk_idx in range(num_blocks):
                blocks.append(
                    _RegNetBottleneck(
                        in_ch=cur_ch,
                        out_ch=width,
                        stride=2 if blk_idx == 0 else 1,
                        group_width=gw,
                        bot_mul=bm,
                        se_on=se_on,
                        se_reduction=se_reduction,
                    )
                )
                cur_ch = width
            self.stages[stage_name] = nn.Sequential(*blocks)
            stage_channels[stage_name] = width

        self._out_stages = tuple(out_stages)
        self._out_channels = {s: stage_channels[s] for s in self._out_stages}
        self._out_strides = {s: _STAGE_TO_STRIDE[s] for s in self._out_stages}
        if pretrained_path:
            load_backbone_weights(self, pretrained_path, format_hint="openmmlab")
        self._freeze_stages(frozen_stages)

    def _freeze_stages(self, frozen_stages: int) -> None:
        if frozen_stages <= 0:
            return
        modules: list[nn.Module] = [self.stem, *self.stages.values()]
        for idx in range(min(frozen_stages, len(modules))):
            modules[idx].eval()
            for p in modules[idx].parameters():
                p.requires_grad = False

    @property
    def out_channels(self) -> dict[str, int]:
        return dict(self._out_channels)

    @property
    def out_strides(self) -> dict[str, int]:
        return dict(self._out_strides)

    def forward(self, x: torch.Tensor) -> FeaturePyramid:
        cur = self.stem(x)
        all_feats: dict[str, torch.Tensor] = {}
        for name, mod in self.stages.items():
            cur = mod(cur)
            all_feats[name] = cur
        return {s: all_feats[s] for s in self._out_stages}
