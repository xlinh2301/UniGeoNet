"""DualSegLaneLoss: separated seg_all (BDD) and seg_ego (CULane/CurveLanes) + shared instance embed."""

from __future__ import annotations

from typing import Any, Sequence

import torch

from core.registry import LOSSES

from .base import BaseTaskLoss
from .seg_losses import MulticlassFocalLoss, MulticlassTverskyLoss
from .unigeo_lane_loss import UniGeoLaneLoss


@LOSSES.register("DualSegLaneLoss")
class DualSegLaneLoss(BaseTaskLoss):
    """Supervises 2-class seg_all (BDD100K) and seg_ego (CULane/CurveLanes) + stride-2 embed."""

    def __init__(
        self,
        seg_weight: float = 1.0,
        embed_weight: float = 0.25,
        pull_margin: float = 0.85,
        push_margin: float = 0.3,
        stride: int = 2,
        crop_tb: Sequence[int] | None = (12, 12),
    ) -> None:
        super().__init__()
        self.seg_weight = float(seg_weight)
        self.embed_weight = float(embed_weight)
        self._focal = MulticlassFocalLoss(alpha=0.25, gamma=2.0, crop_tb=crop_tb)
        self._tversky = MulticlassTverskyLoss(alpha=0.9, beta=0.1, gamma=1.0, crop_tb=crop_tb)
        self._emb_helper = UniGeoLaneLoss(
            embed_weight=embed_weight,
            pull_margin=pull_margin,
            push_margin=push_margin,
            stride=stride,
            crop_tb=crop_tb,
        )

    def _seg_subset(self, logits: torch.Tensor, gt_mask: torch.Tensor, mask_b: torch.Tensor) -> torch.Tensor:
        if not mask_b.any():
            return logits.sum() * 0.0
        sub_p = {"logits": logits[mask_b]}
        sub_t = gt_mask[mask_b]
        l_f, _ = self._focal(sub_p, sub_t)
        l_t, _ = self._tversky(sub_p, sub_t)
        return l_f + l_t

    def forward(self, preds: dict[str, Any], targets: Any) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        seg_all = preds["seg_all_logits"].float()
        seg_ego = preds["seg_ego_logits"].float()
        bsz = seg_all.shape[0]
        dev = seg_all.device

        raw_mask = (targets["mask"] if isinstance(targets, dict) else targets).to(device=dev, dtype=torch.float32)
        if raw_mask.ndim == 3:
            raw_mask = raw_mask.unsqueeze(1)

        if isinstance(targets, dict) and "is_ego" in targets:
            is_ego = targets["is_ego"].to(device=dev, dtype=torch.bool).view(bsz)
            gt_mask = raw_mask
        else:
            # encode_ego_in_mask=True writes -(1 + seg_mask) in [-2, -1]; BDD100K masks are always >= 0.
            is_ego = raw_mask.reshape(bsz, -1).min(dim=1).values < 0
            gt_mask = torch.where(is_ego.view(bsz, 1, 1, 1), -raw_mask - 1.0, raw_mask).clamp(0.0, 1.0)

        with torch.amp.autocast("cuda", enabled=False):
            l_all = self._seg_subset(seg_all, gt_mask, ~is_ego)
            l_ego = self._seg_subset(seg_ego, gt_mask, is_ego)
            l_seg = l_all + l_ego
            total = self.seg_weight * l_seg
            details: dict[str, torch.Tensor] = {
                "seg": l_seg.detach(),
                "seg_all": l_all.detach(),
                "seg_ego": l_ego.detach(),
            }
            if (
                self.embed_weight > 0
                and preds.get("embed") is not None
                and isinstance(targets, dict)
                and targets.get("instance_map") is not None
            ):
                l_emb = self._emb_helper._embed_loss(preds["embed"], targets["instance_map"].to(dev))
                total = total + self.embed_weight * l_emb
                details["embed"] = l_emb.detach()

        return total, details
