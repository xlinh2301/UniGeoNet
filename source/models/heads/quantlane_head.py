"""QuantLaneNet dual-branch row-classification and vertical-range head (2023)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from core.registry import HEADS
from core.types import FeaturePyramid

from .base import BaseTaskHead


def _branch_conv(
    in_ch: int,
    out_ch: int,
    kernel_size: int | tuple[int, int],
    padding: int | tuple[int, int],
    stride: int | tuple[int, int],
    dropout_p: float,
) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding, bias=True),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    ]
    if dropout_p > 0.0:
        layers.append(nn.Dropout2d(dropout_p))
    return nn.Sequential(*layers)


@HEADS.register("QuantLaneRowHead")
class QuantLaneRowHead(BaseTaskHead):
    """Predicts row-wise x-bin logits (B, C, H/8, W/8) and vertical existence (B, C, H/8, 1)."""

    def __init__(
        self,
        task_name: str,
        in_channels: dict[str, int],
        in_strides: dict[str, int],
        in_stage: str = "s8",
        num_lanes: int = 4,
        dropout_p: float = 0.2,
        with_offset: bool = False,
    ) -> None:
        super().__init__(task_name, in_channels, in_strides, in_stages=(in_stage,))
        self.in_stage = in_stage
        self.num_lanes = num_lanes

        self.cls_branch = nn.Sequential(
            _branch_conv(64, 32, 3, 1, 1, dropout_p),
            _branch_conv(32, 16, 3, 1, 1, dropout_p),
            _branch_conv(16, 8, 3, 1, 1, dropout_p),
            nn.Conv2d(8, num_lanes, kernel_size=3, padding=1, bias=True),
        )
        self.vert_branch = nn.Sequential(
            _branch_conv(64, 32, (3, 2), (1, 0), (1, 2), dropout_p),
            _branch_conv(32, 16, (3, 2), (1, 0), (1, 2), dropout_p),
            _branch_conv(16, 8, (3, 2), (1, 0), (1, 2), dropout_p),
            nn.Conv2d(8, num_lanes, kernel_size=(3, 8), padding=(1, 0), bias=True),
        )
        self.offset_branch = (
            nn.Sequential(
                _branch_conv(64, 32, 3, 1, 1, dropout_p),
                _branch_conv(32, 16, 3, 1, 1, dropout_p),
                _branch_conv(16, 8, 3, 1, 1, dropout_p),
                nn.Conv2d(8, num_lanes, kernel_size=3, padding=1, bias=True),
            )
            if with_offset
            else None
        )

    def forward(
        self,
        features: FeaturePyramid,
        image_size: tuple[int, int],
        targets: Any = None,
        aux_inputs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        x = features[self.in_stage]
        cls_logits = self.cls_branch(x)  # (B, C, 32, 64) for 256x512 input
        vert_logits = self.vert_branch(x)  # (B, C, 32, 1) for 256x512 input
        if vert_logits.shape[-1] != 1:
            vert_logits = vert_logits.mean(dim=-1, keepdim=True)
        out: dict[str, Any] = {
            "cls_logits": cls_logits,
            "vert_probs": torch.sigmoid(vert_logits),
            "vert_logits": vert_logits,
        }
        if self.offset_branch is not None:
            out["offset_probs"] = torch.sigmoid(self.offset_branch(x))
        return out
