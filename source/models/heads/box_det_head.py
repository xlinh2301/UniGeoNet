"""Lightweight dense detection + mask-prototype reference head for contract verification."""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.registry import HEADS
from core.types import FeaturePyramid

from .base import BaseTaskHead


@HEADS.register("SimpleDetHead")
class SimpleDetHead(BaseTaskHead):
    """Minimal multi-scale dense prediction head for object/instance smoke experiments."""

    def __init__(
        self,
        task_name: str,
        in_channels: dict[str, int],
        in_strides: dict[str, int],
        in_stages: Sequence[str] | None = None,
        num_classes: int = 10,
        hidden_dim: int = 64,
        with_mask_proto: bool = False,
        num_protos: int = 16,
    ) -> None:
        super().__init__(task_name, in_channels, in_strides, in_stages=in_stages)
        self.num_classes = num_classes
        self.with_mask_proto = with_mask_proto

        self._ordered_stages = tuple(
            sorted(self.in_stages, key=lambda s: self.in_strides[s])
        )
        self.proj = nn.ModuleDict(
            {
                s: nn.Sequential(
                    nn.Conv2d(self.in_channels[s], hidden_dim, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(hidden_dim),
                    nn.ReLU(inplace=True),
                )
                for s in self._ordered_stages
            }
        )
        self.cls_conv = nn.Conv2d(hidden_dim, num_classes, kernel_size=1)
        self.reg_conv = nn.Conv2d(hidden_dim, 4, kernel_size=1)
        self.proto_conv = (
            nn.Conv2d(hidden_dim, num_protos, kernel_size=1)
            if with_mask_proto
            else None
        )

    def forward(
        self,
        features: FeaturePyramid,
        image_size: tuple[int, int],
        targets: Any = None,
        aux_inputs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        cls_logits: list[torch.Tensor] = []
        bbox_preds: list[torch.Tensor] = []
        finest = None

        for idx, s in enumerate(self._ordered_stages):
            feat = self.proj[s](features[s])
            if idx == 0:
                finest = feat
            cls_logits.append(self.cls_conv(feat))
            bbox_preds.append(F.relu(self.reg_conv(feat)))

        out: dict[str, Any] = {
            "cls_logits": cls_logits,
            "bbox_preds": bbox_preds,
            "strides": [self.in_strides[s] for s in self._ordered_stages],
        }
        if self.proto_conv is not None and finest is not None:
            proto = self.proto_conv(finest)
            out["mask_protos"] = F.interpolate(
                proto, size=image_size, mode="bilinear", align_corners=False
            )
        return out
