"""Loss for CenterlineOffsetLaneHead (centerline seg + local sub-pixel offset)."""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn.functional as F

from core.registry import LOSSES

from .base import BaseTaskLoss
from .seg_losses import (
    BinaryFocalLoss,
    ClDiceLoss,
    FocalTverskyLoss,
    _prepare_binary_logits_and_targets,
)


def _compute_nearest_offset_targets(
    gt_mask: torch.Tensor, radius: int = 2
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute (dy, dx) offset from pixels within `radius` of gt_mask to nearest positive pixel."""
    b, h, w = gt_mask.shape
    gt_bool = gt_mask > 0.5
    best_dist2 = gt_mask.new_full((b, h, w), float(radius * radius + 10))
    best_dy = gt_mask.new_zeros((b, h, w))
    best_dx = gt_mask.new_zeros((b, h, w))

    padded = F.pad(gt_bool.to(torch.float32), (radius, radius, radius, radius), value=0.0)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            d2 = float(dy * dy + dx * dx)
            if d2 > float(radius * radius):
                continue
            shifted = padded[:, radius + dy : radius + dy + h, radius + dx : radius + dx + w] > 0.5
            closer = shifted & (d2 < best_dist2)
            best_dist2 = torch.where(closer, d2, best_dist2)
            best_dy = torch.where(closer, float(dy), best_dy)
            best_dx = torch.where(closer, float(dx), best_dx)

    valid = best_dist2 <= float(radius * radius)
    target_offset = torch.stack([best_dy, best_dx], dim=1)
    return target_offset, valid


@LOSSES.register("CenterlineOffsetSegLoss")
class CenterlineOffsetSegLoss(BaseTaskLoss):
    """Supervises 1px centerline logits (Focal+Tversky+clDice) and sub-pixel (dy, dx) offset."""

    def __init__(
        self,
        focal_weight: float = 1.0,
        tversky_weight: float = 1.0,
        cldice_weight: float = 0.5,
        offset_weight: float = 0.5,
        offset_radius: int = 2,
        crop_tb: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        self.crop_tb = tuple(crop_tb) if crop_tb else None
        self.focal = BinaryFocalLoss(alpha=0.25, gamma=2.0, crop_tb=self.crop_tb)
        self.tversky = FocalTverskyLoss(
            alpha=0.7, beta=0.3, gamma=1.3333, crop_tb=self.crop_tb
        )
        self.cldice = ClDiceLoss(iters=3, crop_tb=self.crop_tb)
        self.focal_weight = float(focal_weight)
        self.tversky_weight = float(tversky_weight)
        self.cldice_weight = float(cldice_weight)
        self.offset_weight = float(offset_weight)
        self.offset_radius = int(offset_radius)

    def forward(
        self, preds: dict[str, Any], targets: Any
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        with torch.amp.autocast("cuda", enabled=False):
            center_preds = {"logits": preds["center_logits"].float()}
            l_focal, _ = self.focal(center_preds, targets)
            l_tversky, _ = self.tversky(center_preds, targets)
            l_cldice, _ = self.cldice(center_preds, targets)

            _, target_bin = _prepare_binary_logits_and_targets(center_preds, targets, self.crop_tb)
            offset = preds["offset"].float()
            if self.crop_tb:
                top, bottom = int(self.crop_tb[0]), int(self.crop_tb[1])
                end = offset.shape[-2] - bottom if bottom > 0 else offset.shape[-2]
                offset = offset[..., top:end, :]

            with torch.no_grad():
                off_gt, valid = _compute_nearest_offset_targets(
                    target_bin, radius=self.offset_radius
                )

            if valid.any():
                valid_2 = valid.unsqueeze(1).expand_as(offset)
                l_offset = F.smooth_l1_loss(offset[valid_2], off_gt[valid_2], beta=0.25)
            else:
                l_offset = offset.sum() * 0.0

            total = (
                self.focal_weight * l_focal
                + self.tversky_weight * l_tversky
                + self.cldice_weight * l_cldice
                + self.offset_weight * l_offset
            )
        return total, {
            "focal": l_focal.detach(),
            "tversky": l_tversky.detach(),
            "cldice": l_cldice.detach(),
            "offset": l_offset.detach(),
        }
