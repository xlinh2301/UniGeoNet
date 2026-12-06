"""Multi-task loss composer with partial-label task masking and uncertainty weighting."""

from __future__ import annotations

from typing import Any, Literal

import torch
import torch.nn as nn

from core.config import LossConfig
from core.registry import LOSSES, build_from_cfg

from .base import slice_valid_predictions, slice_valid_targets


@LOSSES.register("MultiTaskLossComposer")
class MultiTaskLossComposer(nn.Module):
    """Combines per-task losses while respecting per-sample ``task_masks``."""

    def __init__(
        self,
        task_losses: dict[str, nn.Module],
        weighting: Literal["fixed", "uncertainty"] = "fixed",
        task_weights: dict[str, float] | None = None,
    ) -> None:
        super().__init__()
        if not task_losses:
            raise ValueError("MultiTaskLossComposer requires at least one task loss")
        self.task_losses = nn.ModuleDict(task_losses)
        self.weighting = weighting
        self.task_weights = {
            name: float((task_weights or {}).get(name, 1.0))
            for name in self.task_losses
        }
        self.step = 0
        if weighting == "uncertainty":
            self.log_vars = nn.ParameterDict(
                {name: nn.Parameter(torch.zeros(())) for name in self.task_losses}
            )
        else:
            self.log_vars = None

    def set_epoch(self, epoch: int) -> None:
        """Forward current epoch index to task losses supporting epoch schedules (e.g. TOOD)."""
        for loss_fn in self.task_losses.values():
            if hasattr(loss_fn, "set_epoch"):
                loss_fn.set_epoch(epoch)

    def set_step(self, step: int) -> None:
        self.step = int(step)
        for loss_fn in self.task_losses.values():
            if hasattr(loss_fn, "set_step"):
                loss_fn.set_step(step)

    def forward(
        self,
        predictions: dict[str, dict[str, Any]],
        targets: dict[str, Any],
        task_masks: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        device = _infer_device(predictions)
        total_loss = torch.zeros((), device=device)
        metrics: dict[str, float] = {}
        active_tasks = 0

        for task_name, loss_fn in self.task_losses.items():
            if task_name not in predictions:
                raise KeyError(f"Missing predictions for task '{task_name}'")
            if task_name not in targets:
                raise KeyError(f"Missing targets for task '{task_name}'")

            preds_t = predictions[task_name]
            targets_t = targets[task_name]

            if task_masks is not None and task_name in task_masks:
                mask = task_masks[task_name].to(device=device, dtype=torch.bool)
                valid_idx = mask.nonzero(as_tuple=True)[0]
                if valid_idx.numel() == 0:
                    metrics[f"loss/{task_name}"] = 0.0
                    metrics[f"valid/{task_name}"] = 0.0
                    continue
                if valid_idx.numel() < mask.numel():
                    preds_t = slice_valid_predictions(preds_t, valid_idx)
                    targets_t = slice_valid_targets(targets_t, valid_idx)
                valid_ratio = float(valid_idx.numel()) / float(mask.numel())
            else:
                valid_ratio = 1.0

            raw_loss, details = loss_fn(preds_t, targets_t)
            active_tasks += 1

            # Skip empty-task uncertainty terms above so log_var is never driven to -inf.
            if self.weighting == "uncertainty" and self.log_vars is not None:
                log_var = self.log_vars[task_name]
                weighted = 0.5 * torch.exp(-log_var) * raw_loss + 0.5 * log_var
                metrics[f"log_var/{task_name}"] = float(log_var.detach().item())
            else:
                weighted = self.task_weights[task_name] * raw_loss

            total_loss = total_loss + weighted
            metrics[f"loss/{task_name}"] = float(raw_loss.detach().item())
            metrics[f"valid/{task_name}"] = valid_ratio
            for sub_name, sub_val in details.items():
                metrics[f"loss/{task_name}.{sub_name}"] = float(sub_val.item())

        if self.training:
            self.set_step(self.step + 1)
        metrics["loss/total"] = float(total_loss.detach().item())
        metrics["loss/active_tasks"] = float(active_tasks)
        return total_loss, metrics


def _infer_device(predictions: dict[str, dict[str, Any]]) -> torch.device:
    for pred_dict in predictions.values():
        for val in pred_dict.values():
            if isinstance(val, torch.Tensor):
                return val.device
            if isinstance(val, list) and val and isinstance(val[0], torch.Tensor):
                return val[0].device
    return torch.device("cpu")


def build_loss(cfg: LossConfig) -> MultiTaskLossComposer:
    """Build a ``MultiTaskLossComposer`` from validated ``LossConfig``."""
    task_losses = {
        task_name: build_from_cfg(task_cfg, LOSSES)
        for task_name, task_cfg in cfg.tasks.items()
    }
    return MultiTaskLossComposer(
        task_losses=task_losses,
        weighting=cfg.weighting,
        task_weights=cfg.task_weights,
    )
