"""Dense pixel-level segmentation head supporting static or learned gated multi-scale fusion."""

from __future__ import annotations

from typing import Any, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.registry import HEADS
from core.types import FeaturePyramid

from .base import BaseTaskHead


@HEADS.register("DenseSegHead")
class DenseSegHead(BaseTaskHead):
    """Multi-scale decoder head for lane segmentation and drivable area segmentation."""

    def __init__(
        self,
        task_name: str,
        in_channels: dict[str, int],
        in_strides: dict[str, int],
        in_stages: Sequence[str] | None = None,
        num_classes: int = 1,
        embed_dim: int = 64,
        fusion: Literal["sum", "gated"] = "sum",
    ) -> None:
        super().__init__(task_name, in_channels, in_strides, in_stages=in_stages)
        self.num_classes = num_classes
        self.fusion = fusion

        # Order finest-to-coarsest so all stages upsample onto the finest selected stage.
        self._ordered_stages = tuple(
            sorted(self.in_stages, key=lambda s: self.in_strides[s])
        )
        self.proj = nn.ModuleDict(
            {
                s: nn.Sequential(
                    nn.Conv2d(self.in_channels[s], embed_dim, kernel_size=1, bias=False),
                    nn.BatchNorm2d(embed_dim),
                    nn.ReLU(inplace=True),
                )
                for s in self._ordered_stages
            }
        )
        if fusion == "gated" and len(self._ordered_stages) > 1:
            self.gate_logits = nn.Parameter(torch.zeros(len(self._ordered_stages)))
        else:
            self.gate_logits = None

        self.classifier = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim, num_classes, kernel_size=1),
        )

    def forward(
        self,
        features: FeaturePyramid,
        image_size: tuple[int, int],
        targets: Any = None,
        aux_inputs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        target_hw = features[self._ordered_stages[0]].shape[-2:]
        projected = []
        for s in self._ordered_stages:
            feat = self.proj[s](features[s])
            if feat.shape[-2:] != target_hw:
                feat = F.interpolate(feat, size=target_hw, mode="bilinear", align_corners=False)
            projected.append(feat)

        if self.gate_logits is not None:
            weights = torch.softmax(self.gate_logits, dim=0)
            fused = sum(w * p for w, p in zip(weights, projected))
        else:
            fused = sum(projected) / len(projected)

        logits_low = self.classifier(fused)
        logits = F.interpolate(
            logits_low, size=image_size, mode="bilinear", align_corners=False
        )
        return {"logits": logits}
