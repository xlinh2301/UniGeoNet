"""LaneAF Loss: Binary Mask (Focal + Tversky) + L1 Horizontal/Vertical Affinity Fields."""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.registry import LOSSES

from .base import BaseTaskLoss


def _crop(t: torch.Tensor, crop_tb: tuple[int, int] | None) -> torch.Tensor:
    if not crop_tb:
        return t
    top, bot = int(crop_tb[0]), int(crop_tb[1])
    h = t.shape[-2]
    return t[..., top : (h - bot), :]


def build_haf_vaf_targets(instance_map: torch.Tensor, max_row_gap: int = 4) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute vectorized LaneAF (haf, vaf, fg_mask, vaf_mask) targets from instance_map (B, 1, h, w)."""
    bsz, _, h, w = instance_map.shape
    dev = instance_map.device
    haf_gt = torch.zeros((bsz, 1, h, w), dtype=torch.float32, device=dev)
    vaf_gt = torch.zeros((bsz, 2, h, w), dtype=torch.float32, device=dev)
    fg_mask = (instance_map > 0).float()
    vaf_mask = torch.zeros((bsz, 1, h, w), dtype=torch.float32, device=dev)

    for b in range(bsz):
        inst = instance_map[b, 0]
        ys, xs = torch.where(inst > 0)
        if ys.numel() == 0:
            continue
        ids = inst[ys, xs]
        xs_f = xs.float()
        for k in torch.unique(ids):
            m = ids == k
            yk = ys[m]
            xk = xs_f[m]
            u_rows, inv = torch.unique(yk, sorted=True, return_inverse=True)
            sum_x = torch.zeros(u_rows.shape[0], dtype=torch.float32, device=dev).scatter_add_(0, inv, xk)
            cnt = torch.zeros(u_rows.shape[0], dtype=torch.float32, device=dev).scatter_add_(
                0, inv, torch.ones_like(xk)
            )
            mean_x = sum_x / cnt.clamp(min=1.0)
            dx_h = mean_x[inv] - xk
            haf_val = torch.where(dx_h.abs() < 0.25, torch.zeros_like(dx_h), torch.sign(dx_h))
            haf_gt[b, 0, yk, xk.long()] = haf_val

            if u_rows.shape[0] < 2:
                continue
            # Associate row index r >= 1 with nearest active row above r - 1 when gap <= max_row_gap.
            valid_row = torch.zeros(u_rows.shape[0], dtype=torch.bool, device=dev)
            row_gaps = u_rows[1:] - u_rows[:-1]
            valid_row[1:] = (row_gaps > 0) & (row_gaps <= max_row_gap)
            pix_valid = valid_row[inv]
            if not pix_valid.any():
                continue
            inv_v = inv[pix_valid]
            prev_x = mean_x[inv_v - 1]
            prev_y = u_rows[inv_v - 1].float()
            vx = prev_x - xk[pix_valid]
            vy = prev_y - yk[pix_valid].float()
            norm = torch.sqrt(vx * vx + vy * vy + 1e-6)
            yk_v = yk[pix_valid]
            xk_v = xk[pix_valid].long()
            vaf_gt[b, 0, yk_v, xk_v] = vx / norm
            vaf_gt[b, 1, yk_v, xk_v] = vy / norm
            vaf_mask[b, 0, yk_v, xk_v] = 1.0

    return haf_gt, vaf_gt, fg_mask, vaf_mask


@LOSSES.register("LaneAFLoss")
class LaneAFLoss(BaseTaskLoss):
    """Joint binary segmentation + HAF + VAF loss for LaneAFHead."""

    def __init__(
        self,
        mask_weight: float = 1.0,
        haf_weight: float = 1.0,
        vaf_weight: float = 1.0,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        tversky_alpha: float = 0.85,
        tversky_beta: float = 0.15,
        stride: int = 2,
        crop_tb: Sequence[int] | None = (12, 12),
    ) -> None:
        super().__init__()
        self.mask_weight = float(mask_weight)
        self.haf_weight = float(haf_weight)
        self.vaf_weight = float(vaf_weight)
        self.focal_alpha = float(focal_alpha)
        self.focal_gamma = float(focal_gamma)
        self.tversky_alpha = float(tversky_alpha)
        self.tversky_beta = float(tversky_beta)
        self.stride = int(stride)
        self.crop_tb = (int(crop_tb[0]), int(crop_tb[1])) if crop_tb else None

    def forward(self, preds: dict[str, Any], targets: Any) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        gt_mask = targets["mask"] if isinstance(targets, dict) else targets
        inst = targets.get("instance_map") if isinstance(targets, dict) else None
        crop_s = (self.crop_tb[0] // self.stride, self.crop_tb[1] // self.stride) if self.crop_tb else None

        with torch.amp.autocast("cuda", enabled=False):
            # Upsample mask_logits to full-res image space so binary supervision matches Seg2px directly.
            ml_up = F.interpolate(
                preds["mask_logits"].float(),
                size=gt_mask.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            ml_c = _crop(ml_up, self.crop_tb)
            gt_c = _crop(gt_mask.to(device=ml_c.device, dtype=torch.float32), self.crop_tb)
            if gt_c.ndim == 3:
                gt_c = gt_c.unsqueeze(1)
            gt_c = (gt_c >= 0.5).float()

            bce = F.binary_cross_entropy_with_logits(ml_c, gt_c, reduction="none")
            p = torch.sigmoid(ml_c)
            pt = torch.where(gt_c > 0.5, p, 1.0 - p)
            at = torch.where(gt_c > 0.5, self.focal_alpha, 1.0 - self.focal_alpha)
            l_focal = (at * (1.0 - pt).clamp(min=1e-6) ** self.focal_gamma * bce).mean()

            tp = (p * gt_c).sum()
            fp = (p * (1.0 - gt_c)).sum()
            fn = ((1.0 - p) * gt_c).sum()
            l_tversky = 1.0 - (tp + 1e-6) / (tp + self.tversky_alpha * fp + self.tversky_beta * fn + 1e-6)
            l_mask = l_focal + l_tversky

            if inst is not None:
                inst_d = inst.to(device=preds["haf"].device)
                if inst_d.ndim == 3:
                    inst_d = inst_d.unsqueeze(1)
                haf_gt, vaf_gt, fg_m, vaf_m = build_haf_vaf_targets(inst_d)

                haf_p = _crop(preds["haf"].float(), crop_s)
                vaf_p = _crop(preds["vaf"].float(), crop_s)
                haf_g = _crop(haf_gt, crop_s)
                vaf_g = _crop(vaf_gt, crop_s)
                fg_c = _crop(fg_m, crop_s)
                vm_c = _crop(vaf_m, crop_s)

                l_haf = (F.l1_loss(haf_p, haf_g, reduction="none") * fg_c).sum() / fg_c.sum().clamp(min=1.0)
                l_vaf = (F.l1_loss(vaf_p, vaf_g, reduction="none") * vm_c).sum() / vm_c.sum().clamp(min=1.0)
            else:
                l_haf = preds["haf"].float().mean() * 0.0
                l_vaf = preds["vaf"].float().mean() * 0.0

            total = self.mask_weight * l_mask + self.haf_weight * l_haf + self.vaf_weight * l_vaf

        return total, {
            "mask": l_mask.detach(),
            "haf": l_haf.detach(),
            "vaf": l_vaf.detach(),
        }
