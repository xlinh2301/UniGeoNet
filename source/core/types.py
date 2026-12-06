"""Shared tensor, batch, and feature-pyramid contracts across all tasks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

FeaturePyramid = dict[str, torch.Tensor]


@dataclass(frozen=True)
class TaskSpec:
    """Metadata describing a prediction task and its expected outputs."""

    name: str
    kind: str  # e.g. "dense_seg", "det", "ins_seg"
    num_classes: int = 1


@dataclass
class MultiTaskBatch:
    """Unified batch container supporting partial labels across tasks.

    ``task_masks[task_name]`` is a BoolTensor of shape ``(B,)`` indicating which
    samples in the batch have valid ground truth for ``task_name``.
    """

    images: torch.Tensor
    targets: dict[str, Any] = field(default_factory=dict)
    task_masks: dict[str, torch.Tensor] = field(default_factory=dict)
    meta: list[dict[str, Any]] = field(default_factory=list)

    @property
    def batch_size(self) -> int:
        return int(self.images.shape[0])

    def to(self, device: torch.device | str, non_blocking: bool = False) -> "MultiTaskBatch":
        """Move all tensors in ``images``, ``targets``, and ``task_masks`` to ``device``."""
        moved_images = self.images.to(device, non_blocking=non_blocking)
        moved_targets = _move_to_device(self.targets, device, non_blocking=non_blocking)
        moved_masks = {
            k: v.to(device, non_blocking=non_blocking)
            for k, v in self.task_masks.items()
        }
        return MultiTaskBatch(
            images=moved_images,
            targets=moved_targets,
            task_masks=moved_masks,
            meta=self.meta,
        )


def _move_to_device(obj: Any, device: torch.device | str, non_blocking: bool) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=non_blocking)
    if isinstance(obj, dict):
        return {k: _move_to_device(v, device, non_blocking) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_to_device(v, device, non_blocking) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_move_to_device(v, device, non_blocking) for v in obj)
    return obj
