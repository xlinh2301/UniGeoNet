"""QuantLaneNet 9-layer dilated CNN encoder backbone (2023)."""

from __future__ import annotations

import torch
import torch.nn as nn

from core.registry import BACKBONES
from core.types import FeaturePyramid

from .base import BaseBackbone


def _conv_bn_relu_drop(
    in_ch: int,
    out_ch: int,
    kernel_size: int,
    padding: int,
    dilation: int,
    stride: int,
    dropout_p: float,
) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=True,
        ),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    ]
    if dropout_p > 0.0:
        layers.append(nn.Dropout2d(dropout_p))
    return nn.Sequential(*layers)


@BACKBONES.register("QuantLaneBackbone")
class QuantLaneBackbone(BaseBackbone):
    """3-stage dilated CNN encoder reducing (3, H, W) to (64, H/8, W/8)."""

    def __init__(self, in_channels: int = 3, dropout_p: float = 0.2) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            # Stage 1: (3/2/2/1), (3/2/2/1), (2/0/1/2) -> 16 x H/2 x W/2
            _conv_bn_relu_drop(in_channels, 8, 3, 2, 2, 1, dropout_p),
            _conv_bn_relu_drop(8, 8, 3, 2, 2, 1, dropout_p),
            _conv_bn_relu_drop(8, 16, 2, 0, 1, 2, dropout_p),
            # Stage 2: -> 32 x H/4 x W/4
            _conv_bn_relu_drop(16, 16, 3, 2, 2, 1, dropout_p),
            _conv_bn_relu_drop(16, 16, 3, 2, 2, 1, dropout_p),
            _conv_bn_relu_drop(16, 32, 2, 0, 1, 2, dropout_p),
            # Stage 3: -> 64 x H/8 x W/8
            _conv_bn_relu_drop(32, 32, 3, 2, 2, 1, dropout_p),
            _conv_bn_relu_drop(32, 32, 3, 2, 2, 1, dropout_p),
            _conv_bn_relu_drop(32, 64, 2, 0, 1, 2, dropout_p),
        )

    @property
    def out_channels(self) -> dict[str, int]:
        return {"s8": 64}

    @property
    def out_strides(self) -> dict[str, int]:
        return {"s8": 8}

    def forward(self, x: torch.Tensor) -> FeaturePyramid:
        return {"s8": self.encoder(x)}
