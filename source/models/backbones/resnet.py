"""ResNet (with optional SE attention & s2 stem / stage truncation) and TinyConv backbones."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
from torchvision import models as tv_models

from core.registry import BACKBONES
from core.types import FeaturePyramid
from models.layers import ChannelAttention

from .base import BaseBackbone
from .pretrained import load_backbone_weights

_STAGE_TO_STRIDE = {"s2": 2, "s4": 4, "s8": 8, "s16": 16, "s32": 32}

_RESNET_SPECS: dict[str, tuple[str, str, dict[str, int]]] = {
    "resnet18": (
        "resnet18",
        "ResNet18_Weights",
        {"s2": 64, "s4": 64, "s8": 128, "s16": 256, "s32": 512},
    ),
    "resnet34": (
        "resnet34",
        "ResNet34_Weights",
        {"s2": 64, "s4": 64, "s8": 128, "s16": 256, "s32": 512},
    ),
    "resnet50": (
        "resnet50",
        "ResNet50_Weights",
        {"s2": 64, "s4": 256, "s8": 512, "s16": 1024, "s32": 2048},
    ),
}


class _SEBlockWrapper(nn.Module):
    """Wraps a torchvision BasicBlock/Bottleneck with post-residual ChannelAttention."""

    def __init__(self, block: nn.Module, channels: int, reduction: int = 16) -> None:
        super().__init__()
        self.block = block
        self.se = ChannelAttention(channels, reduction_rate=reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return self.se(out)


def _attach_se_to_layer(layer: nn.Sequential, channels: int, reduction: int = 16) -> nn.Sequential:
    return nn.Sequential(*[_SEBlockWrapper(b, channels, reduction=reduction) for b in layer])


@BACKBONES.register("ResNetBackbone")
class ResNetBackbone(BaseBackbone):
    """Multi-scale ResNet emitting selected stages (``s2``..``s32``), optionally truncated or SE-enhanced."""

    def __init__(
        self,
        arch: str = "resnet18",
        pretrained: bool = False,
        pretrained_path: str | None = None,
        out_stages: Sequence[str] = ("s4", "s8", "s16", "s32"),
        frozen_stages: int = 0,
        se_on: bool = False,
        se_reduction: int = 16,
    ) -> None:
        super().__init__()
        if arch not in _RESNET_SPECS:
            raise ValueError(
                f"Unsupported ResNet arch '{arch}'. Expected one of {sorted(_RESNET_SPECS)}"
            )
        invalid = [s for s in out_stages if s not in _STAGE_TO_STRIDE]
        if invalid:
            raise ValueError(f"Invalid out_stages {invalid}; expected subset of {list(_STAGE_TO_STRIDE)}")

        fn_name, weights_name, channels = _RESNET_SPECS[arch]
        weights = getattr(tv_models, weights_name).DEFAULT if pretrained else None
        net = getattr(tv_models, fn_name)(weights=weights)

        self.stem_conv = nn.Sequential(net.conv1, net.bn1, net.relu)
        self.maxpool = net.maxpool

        max_stride = max(_STAGE_TO_STRIDE[s] for s in out_stages)
        self.layer1 = net.layer1 if max_stride >= 4 else None
        self.layer2 = net.layer2 if max_stride >= 8 else None
        self.layer3 = net.layer3 if max_stride >= 16 else None
        self.layer4 = net.layer4 if max_stride >= 32 else None

        if se_on:
            if self.layer1 is not None:
                self.layer1 = _attach_se_to_layer(self.layer1, channels["s4"], se_reduction)
            if self.layer2 is not None:
                self.layer2 = _attach_se_to_layer(self.layer2, channels["s8"], se_reduction)
            if self.layer3 is not None:
                self.layer3 = _attach_se_to_layer(self.layer3, channels["s16"], se_reduction)
            if self.layer4 is not None:
                self.layer4 = _attach_se_to_layer(self.layer4, channels["s32"], se_reduction)

        self._out_stages = tuple(out_stages)
        self._out_channels = {s: channels[s] for s in self._out_stages}
        self._out_strides = {s: _STAGE_TO_STRIDE[s] for s in self._out_stages}
        if pretrained_path:
            load_backbone_weights(self, pretrained_path, format_hint="torchvision")
        self._freeze_stages(frozen_stages)

    def _freeze_stages(self, frozen_stages: int) -> None:
        if frozen_stages <= 0:
            return
        modules = [self.stem_conv, self.layer1, self.layer2, self.layer3, self.layer4]
        for idx in range(min(frozen_stages, len(modules))):
            mod = modules[idx]
            if mod is None:
                continue
            mod.eval()
            for p in mod.parameters():
                p.requires_grad = False

    @property
    def out_channels(self) -> dict[str, int]:
        return dict(self._out_channels)

    @property
    def out_strides(self) -> dict[str, int]:
        return dict(self._out_strides)

    def forward(self, x: torch.Tensor) -> FeaturePyramid:
        all_feats: dict[str, torch.Tensor] = {}
        s2 = self.stem_conv(x)
        all_feats["s2"] = s2
        cur = self.maxpool(s2)
        if self.layer1 is not None:
            cur = self.layer1(cur)
            all_feats["s4"] = cur
        if self.layer2 is not None:
            cur = self.layer2(cur)
            all_feats["s8"] = cur
        if self.layer3 is not None:
            cur = self.layer3(cur)
            all_feats["s16"] = cur
        if self.layer4 is not None:
            cur = self.layer4(cur)
            all_feats["s32"] = cur
        return {k: all_feats[k] for k in self._out_stages}


@BACKBONES.register("TinyConvBackbone")
class TinyConvBackbone(BaseBackbone):
    """Fast minimal CNN backbone for unit tests and CI smoke checks."""

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 16,
        out_stages: Sequence[str] = ("s4", "s8", "s16", "s32"),
    ) -> None:
        super().__init__()
        invalid = [s for s in out_stages if s not in _STAGE_TO_STRIDE]
        if invalid:
            raise ValueError(f"Invalid out_stages {invalid}")

        c2 = max(8, base_channels // 2)
        c4, c8, c16, c32 = (
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(in_channels, c2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
        )
        self.stage4 = self._down_block(c2, c4)
        self.stage8 = self._down_block(c4, c8)
        self.stage16 = self._down_block(c8, c16)
        self.stage32 = self._down_block(c16, c32)

        channels = {"s2": c2, "s4": c4, "s8": c8, "s16": c16, "s32": c32}
        self._out_stages = tuple(out_stages)
        self._out_channels = {s: channels[s] for s in self._out_stages}
        self._out_strides = {s: _STAGE_TO_STRIDE[s] for s in self._out_stages}

    @staticmethod
    def _down_block(in_ch: int, out_ch: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    @property
    def out_channels(self) -> dict[str, int]:
        return dict(self._out_channels)

    @property
    def out_strides(self) -> dict[str, int]:
        return dict(self._out_strides)

    def forward(self, x: torch.Tensor) -> FeaturePyramid:
        s2 = self.stage2(x)
        s4 = self.stage4(s2)
        s8 = self.stage8(s4)
        s16 = self.stage16(s8)
        s32 = self.stage32(s16)
        all_feats = {"s2": s2, "s4": s4, "s8": s8, "s16": s16, "s32": s32}
        return {k: all_feats[k] for k in self._out_stages}
