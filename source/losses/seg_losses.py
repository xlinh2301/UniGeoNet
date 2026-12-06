"""Segmentation loss functions: Binary/Multiclass Focal, Tversky, Cross-Entropy, clDice."""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.registry import LOSSES, build_from_cfg

from .base import BaseTaskLoss


def _apply_crop_tb(tensor: torch.Tensor, crop_tb: Sequence[int] | None) -> torch.Tensor:
    if not crop_tb:
        return tensor
    top, bottom = int(crop_tb[0]), int(crop_tb[1])
    h = tensor.shape[-2]
    end = h - bottom if bottom > 0 else h
    return tensor[..., top:end, :]


def _prepare_binary_logits_and_targets(
    preds: dict[str, Any], targets: Any, crop_tb: Sequence[int] | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = _apply_crop_tb(preds["logits"], crop_tb)
    target_tensor = targets["mask"] if isinstance(targets, dict) else targets
    target_tensor = _apply_crop_tb(target_tensor, crop_tb)
    if logits.ndim == 4 and logits.shape[1] == 1:
        logits = logits.squeeze(1)
    elif logits.ndim == 4 and logits.shape[1] == 2:
        # Support 2-channel [bg, fg] logits in binary losses via fg - bg margin.
        logits = logits[:, 1] - logits[:, 0]
    if target_tensor.ndim == 4 and target_tensor.shape[1] == 1:
        target_tensor = target_tensor.squeeze(1)
    return logits, target_tensor.to(dtype=logits.dtype, device=logits.device)


def _prepare_multiclass_logits_and_targets(
    preds: dict[str, Any], targets: Any, crop_tb: Sequence[int] | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = _apply_crop_tb(preds["logits"], crop_tb)
    target_tensor = targets["mask"] if isinstance(targets, dict) else targets
    target_tensor = _apply_crop_tb(target_tensor, crop_tb)
    if target_tensor.ndim == 4 and target_tensor.shape[1] == 1:
        target_tensor = target_tensor.squeeze(1)
    elif target_tensor.ndim == 4 and target_tensor.shape[1] > 1:
        target_tensor = target_tensor.argmax(dim=1)
    return logits, target_tensor.to(dtype=torch.long, device=logits.device)


@LOSSES.register("BinaryFocalLoss")
class BinaryFocalLoss(BaseTaskLoss):
    """Binary focal loss over raw logits."""

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        reduction: str = "mean",
        crop_tb: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.crop_tb = tuple(crop_tb) if crop_tb else None

    def forward(
        self, preds: dict[str, Any], targets: Any
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        logits, target = _prepare_binary_logits_and_targets(preds, targets, self.crop_tb)
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        probs = torch.sigmoid(logits)
        pt = target * probs + (1.0 - target) * (1.0 - probs)
        alpha_t = target * self.alpha + (1.0 - target) * (1.0 - self.alpha)
        focal = alpha_t * ((1.0 - pt).clamp(min=0.0) ** self.gamma) * bce
        loss = focal.mean() if self.reduction == "mean" else focal.sum()
        return loss, {"focal": loss.detach()}


@LOSSES.register("FocalTverskyLoss")
class FocalTverskyLoss(BaseTaskLoss):
    """Binary Focal-Tversky loss for imbalanced masks."""

    def __init__(
        self,
        alpha: float = 0.7,
        beta: float = 0.3,
        gamma: float = 0.75,
        smooth: float = 1e-6,
        crop_tb: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth
        self.crop_tb = tuple(crop_tb) if crop_tb else None

    def forward(
        self, preds: dict[str, Any], targets: Any
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        logits, target = _prepare_binary_logits_and_targets(preds, targets, self.crop_tb)
        probs = torch.sigmoid(logits)
        dims = tuple(range(1, probs.ndim))
        tp = (probs * target).sum(dim=dims)
        fp = (probs * (1.0 - target)).sum(dim=dims)
        fn = ((1.0 - probs) * target).sum(dim=dims)
        tversky = (tp + self.smooth) / (
            tp + self.alpha * fn + self.beta * fp + self.smooth
        )
        loss = ((1.0 - tversky).clamp(min=1e-7) ** self.gamma).mean()
        return loss, {"focal_tversky": loss.detach()}


@LOSSES.register("MulticlassFocalLoss")
class MulticlassFocalLoss(BaseTaskLoss):
    """One-vs-rest or softmax multi-class focal loss (HSCM-Lane Eq. 13 / TwinLiteNet+ Eq. 5)."""

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        mode: str = "ovr_sigmoid",
        crop_tb: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.mode = mode
        self.crop_tb = tuple(crop_tb) if crop_tb else None

    def forward(
        self, preds: dict[str, Any], targets: Any
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        logits, target = _prepare_multiclass_logits_and_targets(preds, targets, self.crop_tb)
        num_classes = logits.shape[1]
        one_hot = F.one_hot(target.clamp(0, num_classes - 1), num_classes).permute(0, 3, 1, 2).to(logits.dtype)

        if self.mode == "ovr_sigmoid":
            bce = F.binary_cross_entropy_with_logits(logits, one_hot, reduction="none")
            probs = torch.sigmoid(logits)
            pt = one_hot * probs + (1.0 - one_hot) * (1.0 - probs)
            alpha_t = one_hot * self.alpha + (1.0 - one_hot) * (1.0 - self.alpha)
            loss = (alpha_t * ((1.0 - pt).clamp(min=0.0) ** self.gamma) * bce).mean()
        else:
            log_probs = F.log_softmax(logits, dim=1)
            probs = log_probs.exp()
            focal = -one_hot * ((1.0 - probs).clamp(min=0.0) ** self.gamma) * log_probs
            loss = focal.sum(dim=1).mean()
        return loss, {"mc_focal": loss.detach()}


@LOSSES.register("MulticlassTverskyLoss")
class MulticlassTverskyLoss(BaseTaskLoss):
    """Multi-class Focal-Tversky loss (HSCM-Lane Eq. 14 / TwinLiteNet+ / TriLiteNet / TwinMixing)."""

    def __init__(
        self,
        alpha: float = 0.9,
        beta: float | None = None,
        gamma: float = 1.3333,
        smooth: float = 1e-6,
        mask_absent_classes: bool = True,
        crop_tb: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.beta = (1.0 - alpha) if beta is None else beta
        self.gamma = gamma
        self.smooth = smooth
        self.mask_absent_classes = mask_absent_classes
        self.crop_tb = tuple(crop_tb) if crop_tb else None

    def forward(
        self, preds: dict[str, Any], targets: Any
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        logits, target = _prepare_multiclass_logits_and_targets(preds, targets, self.crop_tb)
        c = logits.shape[1]
        probs = F.softmax(logits, dim=1)
        one_hot = F.one_hot(target.clamp(0, c - 1), c).permute(0, 3, 1, 2).to(probs.dtype)

        dims = (0, 2, 3)
        tp = (probs * one_hot).sum(dim=dims)
        fp = (probs * (1.0 - one_hot)).sum(dim=dims)
        fn = ((1.0 - probs) * one_hot).sum(dim=dims)
        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        per_cls = (1.0 - tversky).clamp(min=1e-7) ** self.gamma
        if self.mask_absent_classes:
            present = (one_hot.sum(dim=dims) > 0).to(per_cls.dtype)
            per_cls = per_cls * present
        loss = per_cls.mean()
        return loss, {"mc_tversky": loss.detach()}


@LOSSES.register("ClDiceLoss")
class ClDiceLoss(BaseTaskLoss):
    """Soft-clDice topological continuity loss for thin lane masks (UniPercepNet-L)."""

    def __init__(self, iters: int = 3, smooth: float = 1.0, crop_tb: Sequence[int] | None = None) -> None:
        super().__init__()
        self.iters = iters
        self.smooth = smooth
        self.crop_tb = tuple(crop_tb) if crop_tb else None

    @staticmethod
    def _soft_erode(img: torch.Tensor) -> torch.Tensor:
        p1 = -F.max_pool2d(-img, kernel_size=(3, 1), stride=1, padding=(1, 0))
        p2 = -F.max_pool2d(-img, kernel_size=(1, 3), stride=1, padding=(0, 1))
        return torch.min(p1, p2)

    @classmethod
    def _soft_skel(cls, img: torch.Tensor, iters: int) -> torch.Tensor:
        img1 = F.relu(F.max_pool2d(cls._soft_erode(img), 3, 1, 1))
        skel = F.relu(img - img1)
        for _ in range(iters):
            img = cls._soft_erode(img)
            img1 = F.relu(F.max_pool2d(cls._soft_erode(img), 3, 1, 1))
            skel = skel + F.relu(img - img1) * (1.0 - skel)
        return skel

    def forward(
        self, preds: dict[str, Any], targets: Any
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        logits, target = _prepare_binary_logits_and_targets(preds, targets, self.crop_tb)
        pred_prob = torch.sigmoid(logits).unsqueeze(1)
        gt = target.unsqueeze(1)

        skel_pred = self._soft_skel(pred_prob, self.iters)
        skel_gt = self._soft_skel(gt, self.iters)
        tprec = ((skel_pred * gt).sum(dim=(1, 2, 3)) + self.smooth) / (
            skel_pred.sum(dim=(1, 2, 3)) + self.smooth
        )
        tsens = ((skel_gt * pred_prob).sum(dim=(1, 2, 3)) + self.smooth) / (
            skel_gt.sum(dim=(1, 2, 3)) + self.smooth
        )
        cl_dice = (2.0 * tprec * tsens) / (tprec + tsens).clamp(min=1e-7)
        loss = (1.0 - cl_dice).mean()
        return loss, {"cldice": loss.detach()}


@LOSSES.register("CombinedSegLoss")
class CombinedSegLoss(BaseTaskLoss):
    """Weighted sum of registered segmentation losses (e.g. Focal + Focal-Tversky)."""

    def __init__(self, components: list[dict[str, Any]]) -> None:
        super().__init__()
        if not components:
            raise ValueError("CombinedSegLoss requires at least one component")
        self.losses = nn.ModuleList()
        self.weights: list[float] = []
        self.names: list[str] = []
        for idx, item in enumerate(components):
            cfg = dict(item)
            weight = float(cfg.pop("weight", 1.0))
            name = str(cfg.pop("name", f"{cfg.get('type', 'loss')}_{idx}"))
            self.losses.append(build_from_cfg(cfg, LOSSES))
            self.weights.append(weight)
            self.names.append(name)

    def forward(
        self, preds: dict[str, Any], targets: Any
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        total = preds["logits"].new_zeros(())
        details: dict[str, torch.Tensor] = {}
        for name, weight, loss_fn in zip(self.names, self.weights, self.losses):
            val, sub = loss_fn(preds, targets)
            total = total + weight * val
            details[name] = val.detach()
            for sub_k, sub_v in sub.items():
                details[f"{name}.{sub_k}"] = sub_v
        return total, details


@LOSSES.register("CrossEntropySegLoss")
class CrossEntropySegLoss(BaseTaskLoss):
    """Multi-class pixel cross-entropy loss (e.g. drivable area segmentation)."""

    def __init__(self, ignore_index: int = 255, crop_tb: Sequence[int] | None = None) -> None:
        super().__init__()
        self.ignore_index = ignore_index
        self.crop_tb = tuple(crop_tb) if crop_tb else None

    def forward(
        self, preds: dict[str, Any], targets: Any
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        logits, target_long = _prepare_multiclass_logits_and_targets(
            preds, targets, self.crop_tb
        )
        loss = F.cross_entropy(logits, target_long, ignore_index=self.ignore_index)
        return loss, {"ce": loss.detach()}
