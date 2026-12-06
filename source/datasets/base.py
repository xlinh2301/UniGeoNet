"""Base multi-task dataset contract and partial-label collation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from core.config import DatasetConfig
from core.registry import DATASETS, build_from_cfg
from core.types import MultiTaskBatch
from .samplers import ChildGroupedBatchSampler, FixedRatioBatchSampler


class BaseMultiTaskDataset(Dataset, ABC):
    """Dataset returning per-sample image, sparse/partial targets, and task masks.

    Each ``__getitem__`` returns a dict with:
      - ``image``: Tensor ``(C, H, W)``
      - ``targets``: dict mapping a subset of task names to target objects
      - ``task_masks`` (optional): dict[str, bool] overriding which tasks are labeled
      - ``meta`` (optional): sample metadata dict
    """

    @property
    @abstractmethod
    def tasks(self) -> tuple[str, ...]:
        """All task names this dataset may yield."""

    @abstractmethod
    def __len__(self) -> int:
        ...

    @abstractmethod
    def __getitem__(self, idx: int) -> dict[str, Any]:
        ...


def partial_label_collate_fn(
    samples: list[dict[str, Any]],
    expected_tasks: tuple[str, ...] | None = None,
) -> MultiTaskBatch:
    """Collate variable-label multi-task samples into a ``MultiTaskBatch``.

    Dense tensor targets are stacked (using a zero placeholder for samples lacking
    a label so tensor shapes remain uniform), while ragged dict/list targets (e.g.
    per-image boxes/masks) are kept as lists. ``task_masks[task]`` records exactly
    which batch items carry valid labels for ``task``.
    """
    if not samples:
        raise ValueError("Cannot collate an empty sample list")

    images = torch.stack([s["image"] for s in samples], dim=0)
    all_tasks = _collect_task_names(samples, expected_tasks)

    targets: dict[str, Any] = {}
    task_masks: dict[str, torch.Tensor] = {}
    for task in all_tasks:
        flags = []
        raw_items = []
        for s in samples:
            t_dict = s.get("targets", {})
            explicit_masks = s.get("task_masks", {})
            has_target = task in t_dict and t_dict[task] is not None
            is_valid = bool(explicit_masks.get(task, has_target)) and has_target
            flags.append(is_valid)
            raw_items.append(t_dict.get(task) if is_valid else None)

        task_masks[task] = torch.tensor(flags, dtype=torch.bool)
        targets[task] = _collate_task_items(raw_items)

    meta = [dict(s.get("meta", {})) for s in samples]
    return MultiTaskBatch(
        images=images,
        targets=targets,
        task_masks=task_masks,
        meta=meta,
    )


def _collect_task_names(
    samples: list[dict[str, Any]],
    expected_tasks: tuple[str, ...] | None,
) -> list[str]:
    ordered: list[str] = list(expected_tasks) if expected_tasks else []
    seen = set(ordered)
    for s in samples:
        for t in s.get("targets", {}):
            if t not in seen:
                seen.add(t)
                ordered.append(t)
        for t in s.get("task_masks", {}):
            if t not in seen:
                seen.add(t)
                ordered.append(t)
    return ordered


def _collate_task_items(items: list[Any]) -> Any:
    first_valid = next((x for x in items if x is not None), None)
    if first_valid is None:
        return [{} for _ in items]

    if isinstance(first_valid, torch.Tensor):
        zeros = torch.zeros_like(first_valid)
        return torch.stack([x if x is not None else zeros.clone() for x in items], dim=0)

    # Collate fixed-shape dict targets (e.g. QuantLaneNet cls_bins/vert_mask) into dict of tensors.
    if isinstance(first_valid, dict) and first_valid and all(
        isinstance(v, torch.Tensor) and v.ndim >= 2 for v in first_valid.values()
    ) and "boxes" not in first_valid:
        out: dict[str, torch.Tensor] = {}
        for k, v0 in first_valid.items():
            zeros = torch.zeros_like(v0)
            out[k] = torch.stack(
                [x[k] if (x is not None and k in x) else zeros.clone() for x in items], dim=0
            )
        return out

    # Keep ragged detection/instance annotations as per-image dicts.
    return [x if x is not None else {} for x in items]


def build_dataloader(
    cfg: DatasetConfig,
    split: str = "train",
    expected_tasks: tuple[str, ...] | None = None,
    batch_size_override: int | None = None,
    seed: int = 42,
    max_steps: int | None = None,
) -> DataLoader:
    """Build a train, val, or test DataLoader using ``partial_label_collate_fn``."""
    if split == "train":
        ds_cfg = cfg.train
    elif split == "val":
        ds_cfg = cfg.val
    elif split == "test":
        ds_cfg = cfg.test
    else:
        raise ValueError(f"Unsupported dataloader split '{split}'")
    if ds_cfg is None:
        raise ValueError(f"DatasetConfig.{split} is not configured")

    dataset = build_from_cfg(ds_cfg, DATASETS)
    tasks = expected_tasks or getattr(dataset, "tasks", None)

    def _collate(batch: list[dict[str, Any]]) -> MultiTaskBatch:
        return partial_label_collate_fn(batch, expected_tasks=tasks)

    batch_size = batch_size_override or cfg.batch_size
    if split == "train" and cfg.train_sampler is not None:
        if cfg.train_sampler.type != "FixedRatioBatchSampler":
            raise ValueError(f"Unsupported train sampler: {cfg.train_sampler.type}")
        # Fixed-ratio draws use each underlying child once; virtual repeat factors are ignored.
        if hasattr(dataset, "children") and hasattr(dataset, "_index"):
            dataset.repeats = [1] * len(dataset.children)
            dataset._index = [(c, i) for c, child in enumerate(dataset.children) for i in range(len(child))]
            dataset.child_indices = [c for c, _ in dataset._index]
        sampler = FixedRatioBatchSampler(
            dataset, batch_size, cfg.train_sampler.params["ratios"], seed=seed,
            max_steps=max_steps,
        )
        return DataLoader(dataset, batch_sampler=sampler, num_workers=cfg.num_workers,
                          pin_memory=cfg.pin_memory, persistent_workers=cfg.num_workers > 0,
                          collate_fn=_collate)
    if split in {"val", "test"} and hasattr(dataset, "child_indices"):
        return DataLoader(dataset, batch_sampler=ChildGroupedBatchSampler(dataset.child_indices, batch_size),
                          num_workers=cfg.num_workers, pin_memory=cfg.pin_memory,
                          persistent_workers=cfg.num_workers > 0, collate_fn=_collate)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        persistent_workers=(cfg.num_workers > 0),
        collate_fn=_collate,
    )
