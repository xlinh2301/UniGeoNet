"""SubLane loss: penalty-reduced focal on the centre heatmap + smooth-L1 offset + L1 direction."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from core.registry import LOSSES

from .base import BaseTaskLoss


def _crop(x: torch.Tensor, crop_cells: tuple[int, int]) -> torch.Tensor:
    t, b = crop_cells
    if t == 0 and b == 0:
        return x
    return x[..., t: x.shape[-2] - b, :]


@LOSSES.register("UniGeoLoss")
@LOSSES.register("SubLaneLoss")
class SubLaneLoss(BaseTaskLoss):
    """CenterNet focal (alpha=2, beta=4) on heat; offset/direction only where ``reg_mask``."""

    def __init__(
        self,
        heat_weight: float = 1.0,
        offset_weight: float = 1.0,
        dir_weight: float = 0.5,
        alpha: float = 2.0,
        beta: float = 4.0,
        stride: int = 2,
        crop_tb: tuple[int, int] | None = (12, 12),
        heat_mode: str = "focal",
    ) -> None:
        super().__init__()
        self.heat_weight = float(heat_weight)
        self.offset_weight = float(offset_weight)
        self.dir_weight = float(dir_weight)
        self.alpha, self.beta = float(alpha), float(beta)
        self.stride = int(stride)
        self.heat_mode = str(heat_mode)
        ct = tuple(crop_tb) if crop_tb else (0, 0)
        self.crop_cells = (int(ct[0]) // int(stride), int(ct[1]) // int(stride))

    def forward(self, preds: dict[str, Any], targets: Any) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        with torch.amp.autocast("cuda", enabled=False):
            c = self.crop_cells
            logit = _crop(preds["heat_logits"].float(), c)
            gt = _crop(targets["heat"].float(), c)
            if self.heat_mode == "binary_bce_dice":
                mask_full = targets["mask"].float()
                if mask_full.ndim == 3:
                    mask_full = mask_full.unsqueeze(1)
                gt_bin = F.max_pool2d(mask_full, kernel_size=self.stride, stride=self.stride)
                gt_bin = (_crop(gt_bin, c) >= 0.5).float()
                p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
                bce = F.binary_cross_entropy_with_logits(logit, gt_bin)
                inter = (p * gt_bin).sum()
                dice = 1.0 - (2.0 * inter + 1.0) / (p.sum() + gt_bin.sum() + 1.0)
                l_heat = bce + dice
            elif self.heat_mode == "soft_bce":
                p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
                pos_w = gt.sum().clamp_min(1.0)
                bce_map = F.binary_cross_entropy_with_logits(logit, gt, reduction="none")
                # Focal-weighted soft BCE for continuous Gaussian targets without hard 1.0 anchors
                l_heat = (bce_map * ((p - gt).abs() ** self.alpha)).sum() / pos_w
            else:
                p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
                pos = gt.eq(1.0).float()
                neg = 1.0 - pos
                log_p = F.logsigmoid(logit)
                log_1p = F.logsigmoid(-logit)
                pos_loss = -(log_p * (1 - p) ** self.alpha * pos).sum()
                neg_loss = -(log_1p * p ** self.alpha * (1 - gt) ** self.beta * neg).sum()
                n_pos = pos.sum().clamp_min(1.0)
                l_heat = (pos_loss + neg_loss) / n_pos

            m = _crop(targets["reg_mask"].float(), c)
            n_reg = m.sum().clamp_min(1.0)
            off = _crop(preds["offset"].float(), c)
            l_off = (F.smooth_l1_loss(off, _crop(targets["offset"].float(), c), beta=0.1,
                                      reduction="none") * m).sum() / (2 * n_reg)
            if preds.get("direction") is not None and self.dir_weight > 0:
                dr = _crop(preds["direction"].float(), c)
                l_dir = ((dr - _crop(targets["direction"].float(), c)).abs() * m).sum() / (2 * n_reg)
            else:
                l_dir = off.sum() * 0.0
            total = self.heat_weight * l_heat + self.offset_weight * l_off + self.dir_weight * l_dir
        return total, {"heat": l_heat.detach(), "offset": l_off.detach(), "dir": l_dir.detach()}
