"""DualGeoLaneLoss: separated H_all (BDD) and H_ego (CULane/CurveLanes) focal + shared O, D, E."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from core.registry import LOSSES

from .base import BaseTaskLoss
from .sublane_loss import _crop
from .unigeo_lane_loss import UniGeoLaneLoss


@LOSSES.register("UniGeoDualLoss")
@LOSSES.register("DualGeoLaneLoss")
class DualGeoLaneLoss(BaseTaskLoss):
    """Supervises H_all on BDD100K and H_ego on CULane/CurveLanes; shares O, D, and E."""

    def __init__(
        self,
        heat_weight: float = 1.0,
        offset_weight: float = 1.0,
        dir_weight: float = 0.5,
        embed_weight: float = 0.25,
        alpha: float = 2.0,
        beta: float = 4.0,
        pull_margin: float = 0.85,
        push_margin: float = 0.3,
        stride: int = 2,
        crop_tb: tuple[int, int] | None = (12, 12),
    ) -> None:
        super().__init__()
        self.heat_weight = float(heat_weight)
        self.offset_weight = float(offset_weight)
        self.dir_weight = float(dir_weight)
        self.embed_weight = float(embed_weight)
        self.alpha = float(alpha)
        self.beta = float(beta)
        ct = tuple(crop_tb) if crop_tb else (0, 0)
        self.crop_cells = (int(ct[0]) // int(stride), int(ct[1]) // int(stride))
        self._emb_helper = UniGeoLaneLoss(
            heat_weight=heat_weight,
            offset_weight=offset_weight,
            dir_weight=dir_weight,
            embed_weight=embed_weight,
            pull_margin=pull_margin,
            push_margin=push_margin,
            stride=stride,
            crop_tb=crop_tb,
        )

    def _focal_subset(self, logit: torch.Tensor, gt: torch.Tensor, mask_b: torch.Tensor) -> torch.Tensor:
        if not mask_b.any():
            return logit.sum() * 0.0
        lg = logit[mask_b]
        tg = gt[mask_b]
        p = torch.sigmoid(lg).clamp(1e-4, 1 - 1e-4)
        pos = tg.eq(1.0).float()
        neg = 1.0 - pos
        pos_loss = -(F.logsigmoid(lg) * (1 - p) ** self.alpha * pos).sum()
        neg_loss = -(F.logsigmoid(-lg) * p ** self.alpha * (1 - tg) ** self.beta * neg).sum()
        n_pos = pos.sum().clamp_min(1.0)
        return (pos_loss + neg_loss) / n_pos

    def forward(self, preds: dict[str, Any], targets: Any) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        with torch.amp.autocast("cuda", enabled=False):
            c = self.crop_cells
            h_all = _crop(preds["heat_all_logits"].float(), c)
            h_ego = _crop(preds["heat_ego_logits"].float(), c)
            gt = _crop(targets["heat"].float(), c)
            bsz = h_all.shape[0]
            dev = h_all.device

            if "is_ego" in targets:
                is_ego = targets["is_ego"].to(device=dev, dtype=torch.bool).view(bsz)
            else:
                # LanePolyDataset marks mask=-1.0 sentinel; BDD100K masks are always >= 0.0
                msk = targets.get("mask")
                if msk is not None:
                    is_ego = msk.to(device=dev).reshape(bsz, -1).min(dim=1).values < 0
                else:
                    is_ego = torch.zeros((bsz,), device=dev, dtype=torch.bool)

            l_all = self._focal_subset(h_all, gt, ~is_ego)
            l_ego = self._focal_subset(h_ego, gt, is_ego)
            l_heat = l_all + l_ego

            m = _crop(targets["reg_mask"].float(), c)
            n_reg = m.sum().clamp_min(1.0)
            off = _crop(preds["offset"].float(), c)
            l_off = (F.smooth_l1_loss(off, _crop(targets["offset"].float(), c), beta=0.1, reduction="none") * m).sum() / (2 * n_reg)
            dr = _crop(preds["direction"].float(), c)
            l_dir = ((dr - _crop(targets["direction"].float(), c)).abs() * m).sum() / (2 * n_reg)

            total = self.heat_weight * l_heat + self.offset_weight * l_off + self.dir_weight * l_dir
            details = {"heat": l_heat.detach(), "heat_all": l_all.detach(), "heat_ego": l_ego.detach(), "offset": l_off.detach(), "dir": l_dir.detach()}

            if self.embed_weight > 0 and preds.get("embed") is not None and targets.get("instance_map") is not None:
                l_emb = self._emb_helper._embed_loss(preds["embed"], targets["instance_map"].to(dev))
                total = total + self.embed_weight * l_emb
                details["embed"] = l_emb.detach()

        return total, details
