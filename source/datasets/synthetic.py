"""Deterministic synthetic driving dataset for unit tests and smoke runs."""

from __future__ import annotations

from typing import Any, Sequence

import torch

from core.registry import DATASETS

from .base import BaseMultiTaskDataset


@DATASETS.register("SyntheticDrivingDataset")
class SyntheticDrivingDataset(BaseMultiTaskDataset):
    """Generates reproducible synthetic multi-task samples with optional partial labels."""

    def __init__(
        self,
        length: int = 16,
        image_size: Sequence[int] = (128, 128),
        tasks: Sequence[str] = ("det", "lane", "drivable"),
        num_det_classes: int = 10,
        num_drivable_classes: int = 3,
        partial_label_probs: dict[str, float] | None = None,
        seed: int = 42,
    ) -> None:
        self.length = length
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self._tasks = tuple(tasks)
        self.num_det_classes = num_det_classes
        self.num_drivable_classes = num_drivable_classes
        self.partial_label_probs = dict(partial_label_probs or {})
        self.seed = seed

    @property
    def tasks(self) -> tuple[str, ...]:
        return self._tasks

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if idx < 0 or idx >= self.length:
            raise IndexError(idx)
        gen = torch.Generator().manual_seed(self.seed * 100003 + idx)
        h, w = self.image_size
        image = torch.rand((3, h, w), generator=gen)

        targets: dict[str, Any] = {}
        task_masks: dict[str, bool] = {}

        for task in self._tasks:
            prob = float(self.partial_label_probs.get(task, 1.0))
            has_label = bool(torch.rand((), generator=gen).item() < prob)
            task_masks[task] = has_label
            if not has_label:
                continue

            if task == "lane":
                mask = (torch.rand((1, h, w), generator=gen) > 0.85).to(torch.float32)
                targets[task] = mask
            elif task == "quant_lane":
                rows = max(1, h // 8)
                cols = max(1, w // 8)
                targets[task] = {
                    "cls_bins": torch.randint(0, cols, (4, rows), generator=gen, dtype=torch.long),
                    "vert_mask": (torch.rand((4, rows), generator=gen) > 0.4).to(torch.float32),
                }
            elif task == "drivable":
                targets[task] = torch.randint(
                    0, self.num_drivable_classes, (h, w), generator=gen, dtype=torch.long
                )
            elif task in ("det", "ins_seg"):
                n_obj = int(torch.randint(1, 4, (1,), generator=gen).item())
                x1 = torch.randint(0, max(1, w // 2), (n_obj,), generator=gen).to(torch.float32)
                y1 = torch.randint(0, max(1, h // 2), (n_obj,), generator=gen).to(torch.float32)
                x2 = x1 + torch.randint(8, max(9, w // 2), (n_obj,), generator=gen).to(torch.float32)
                y2 = y1 + torch.randint(8, max(9, h // 2), (n_obj,), generator=gen).to(torch.float32)
                boxes = torch.stack([x1.clamp(max=w - 2), y1.clamp(max=h - 2), x2.clamp(max=w - 1), y2.clamp(max=h - 1)], dim=1)
                labels = torch.randint(0, self.num_det_classes, (n_obj,), generator=gen, dtype=torch.long)
                entry: dict[str, torch.Tensor] = {"boxes": boxes, "labels": labels}
                if task == "ins_seg":
                    entry["masks"] = (torch.rand((n_obj, h, w), generator=gen) > 0.7).to(torch.uint8)
                targets[task] = entry
            else:
                targets[task] = (torch.rand((1, h, w), generator=gen) > 0.5).to(torch.float32)

        return {
            "image": image,
            "targets": targets,
            "task_masks": task_masks,
            "meta": {"sample_id": f"syn_{idx:05d}"},
        }
