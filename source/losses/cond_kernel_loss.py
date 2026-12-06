"""Dice and binary cross-entropy loss for CondKernelInsHead training masks."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.registry import LOSSES
from .base import BaseTaskLoss


@LOSSES.register("CondKernelInsLoss")
class CondKernelInsLoss(BaseTaskLoss):
    def __init__(self, dice_weight: float = 1.0, bce_weight: float = 1.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.dice_weight, self.bce_weight, self.eps = float(dice_weight), float(bce_weight), float(eps)

    def forward(self, preds: dict[str, Any], targets: Any) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if "train_mask_logits" not in preds:  # eval-mode outputs (val loss): no mask supervision
            ref = preds.get("full_mask_logits")
            zero = ref.sum() * 0.0 if isinstance(ref, torch.Tensor) else torch.zeros(())
            return zero, {"dice": zero.detach(), "bce": zero.detach()}
        logits = preds["train_mask_logits"]
        masks = preds["train_mask_targets"].to(device=logits.device, dtype=logits.dtype)
        if logits.shape[0] == 0:
            zero = logits.sum() * 0.0
            return zero, {"dice": zero.detach(), "bce": zero.detach()}
        bce = F.binary_cross_entropy_with_logits(logits.float(), masks.float())
        probs = torch.sigmoid(logits.float()).flatten(1)
        truth = masks.float().flatten(1)
        dice = 1.0 - ((2 * (probs * truth).sum(1) + self.eps) /
                      (probs.sum(1) + truth.sum(1) + self.eps)).mean()
        total = self.dice_weight * dice + self.bce_weight * bce
        return total, {"dice": dice.detach(), "bce": bce.detach()}
