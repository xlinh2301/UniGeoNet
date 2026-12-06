"""Projected static-sum / learned gated fusion segmentation decoder (HSCM-Lane & UniPercepNet-L)."""

from __future__ import annotations

from typing import Any, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.registry import HEADS
from core.types import FeaturePyramid

from .base import BaseTaskHead


class _FusionStage(nn.Module):
    """Single top-down level fusion: Up2 + 1x1 proj + static/gated merge + 3x3 BN SiLU."""

    def __init__(
        self,
        up_in_ch: int,
        skip_in_ch: int,
        out_ch: int,
        fusion: Literal["static_sum", "gated"] = "static_sum",
        alpha: float = 0.5,
    ) -> None:
        super().__init__()
        self.proj_up = nn.Conv2d(up_in_ch, out_ch, kernel_size=1, bias=False)
        self.proj_skip = nn.Conv2d(skip_in_ch, out_ch, kernel_size=1, bias=False)
        self.fusion = fusion
        self.alpha = alpha
        if fusion == "gated":
            self.gate_conv = nn.Sequential(
                nn.Conv2d(out_ch * 2, out_ch, kernel_size=1, bias=True),
                nn.Sigmoid(),
            )
        else:
            self.gate_conv = None
        self.refine = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x_up_src: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(x_up_src, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        p_up = self.proj_up(up)
        p_skip = self.proj_skip(skip)
        if self.gate_conv is not None:
            gate = self.gate_conv(torch.cat([p_up, p_skip], dim=1))
            fused = gate * p_up + (1.0 - gate) * p_skip
        else:
            fused = self.alpha * p_up + (1.0 - self.alpha) * p_skip
        return self.refine(fused)


@HEADS.register("ProjectedFusionSegHead")
class ProjectedFusionSegHead(BaseTaskHead):
    """HSCM-Lane Eq. 9-12 decoder: top-down projected static-sum or gated fusion + 2x upsample."""

    def __init__(
        self,
        task_name: str,
        in_channels: dict[str, int],
        in_strides: dict[str, int],
        in_stages: Sequence[str] = ("s2", "s4", "s8", "s16"),
        stage_out_channels: dict[str, int] | None = None,
        num_classes: int = 2,
        head_hidden_channels: int = 32,
        fusion: Literal["static_sum", "gated"] = "static_sum",
        alpha: float = 0.5,
    ) -> None:
        super().__init__(task_name, in_channels, in_strides, in_stages=in_stages)
        # Order coarsest-to-finest so top-down fusion steps down cleanly.
        self._coarse_to_fine = tuple(
            sorted(self.in_stages, key=lambda s: self.in_strides[s], reverse=True)
        )
        if len(self._coarse_to_fine) < 2:
            raise ValueError("ProjectedFusionSegHead requires at least 2 feature stages")

        widths_map = stage_out_channels or {}
        self.fusion_stages = nn.ModuleList()
        cur_ch = self.in_channels[self._coarse_to_fine[0]]
        for skip_stage in self._coarse_to_fine[1:]:
            out_ch = int(widths_map.get(skip_stage, self.in_channels[skip_stage]))
            self.fusion_stages.append(
                _FusionStage(
                    up_in_ch=cur_ch,
                    skip_in_ch=self.in_channels[skip_stage],
                    out_ch=out_ch,
                    fusion=fusion,
                    alpha=alpha,
                )
            )
            cur_ch = out_ch

        self.head_seg = nn.Sequential(
            nn.Conv2d(cur_ch, head_hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(head_hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(head_hidden_channels, num_classes, kernel_size=1),
        )

    def forward(
        self,
        features: FeaturePyramid,
        image_size: tuple[int, int],
        targets: Any = None,
        aux_inputs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        x = features[self._coarse_to_fine[0]]
        for skip_stage, stage_mod in zip(self._coarse_to_fine[1:], self.fusion_stages):
            x = stage_mod(x, features[skip_stage])
        logits_low = self.head_seg(x)
        logits = F.interpolate(logits_low, size=image_size, mode="bilinear", align_corners=False)
        return {"logits": logits}
