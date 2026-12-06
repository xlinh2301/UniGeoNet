"""Base task loss contract and partial-label batch slicing helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
import torch.nn as nn


def slice_valid_predictions(
    preds: dict[str, Any], valid_idx: torch.Tensor
) -> dict[str, Any]:
    """Slice tensor/list prediction fields along batch dim for ``valid_idx``."""
    idx_list = valid_idx.tolist()
    sliced: dict[str, Any] = {}
    roi_keep = None
    roi_remap = None
    if "roi_batch_idx" in preds and isinstance(preds["roi_batch_idx"], torch.Tensor):
        old_roi_batch = preds["roi_batch_idx"]
        roi_keep = torch.isin(old_roi_batch, valid_idx)
        roi_remap = torch.full_like(old_roi_batch, -1)
        for new_idx, old_idx in enumerate(idx_list):
            roi_remap[old_idx == old_roi_batch] = new_idx
    for key, val in preds.items():
        if isinstance(val, torch.Tensor):
            if key in {"anchors_px", "anchors", "anchor_grid"}:
                sliced[key] = val
            elif key == "roi_batch_idx" and roi_remap is not None:
                sliced[key] = roi_remap[roi_keep]
            elif key in {"roi_boxes", "roi_labels", "roi_scores", "mask_logits", "full_mask_logits", "train_mask_logits", "train_mask_targets"} and roi_keep is not None and val.shape[0] == roi_keep.shape[0]:
                sliced[key] = val[roi_keep]
            else:
                sliced[key] = val.index_select(0, valid_idx)
        elif isinstance(val, list) and val and isinstance(val[0], torch.Tensor):
            sliced[key] = [v.index_select(0, valid_idx) for v in val]
        elif isinstance(val, list) and not isinstance(val[0] if val else None, int):
            sliced[key] = [val[i] for i in idx_list]
        else:
            sliced[key] = val
    return sliced


def slice_valid_targets(targets: Any, valid_idx: torch.Tensor) -> Any:
    """Slice dense tensor targets or ragged per-sample list targets by ``valid_idx``."""
    if isinstance(targets, torch.Tensor):
        return targets.index_select(0, valid_idx)
    if isinstance(targets, list):
        return [targets[i] for i in valid_idx.tolist()]
    if isinstance(targets, dict):
        return {k: slice_valid_targets(v, valid_idx) for k, v in targets.items()}
    return targets


class BaseTaskLoss(nn.Module, ABC):
    """Contract for single-task loss modules consumed by ``MultiTaskLossComposer``."""

    @abstractmethod
    def forward(
        self,
        preds: dict[str, Any],
        targets: Any,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute scalar loss and detached scalar diagnostic components."""
