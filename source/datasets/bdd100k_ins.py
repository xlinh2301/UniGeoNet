"""BDD100K 10K Instance Segmentation + Detection dataset (RGBA bitmask reader)."""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import find_objects

from core.registry import DATASETS

from .base import BaseMultiTaskDataset
from .manifest_lock import verify_and_load_manifest
from .transforms import resize_and_pad_sample


@DATASETS.register("BDD100KInsSegDataset")
class BDD100KInsSegDataset(BaseMultiTaskDataset):
    """Loads paired BDD100K 10K images and RGBA bitmasks (R=1..8 class, A=instance_id)."""

    def __init__(
        self,
        images_dir: str | None = None,
        bitmasks_dir: str | None = None,
        manifest_path: str | None = None,
        lock_path: str | None = None,
        data_root: str | None = None,
        split: str | None = None,
        tasks: Sequence[str] = ("det", "ins_seg"),
        image_size: Sequence[int] = (480, 800),
        flip_prob: float = 0.0,
        max_samples: int | None = None,
        bgr_order: bool = True,
        exclude_eval_manifest_path: str | None = None,
        exclude_eval_splits: Sequence[str] = ("val", "test"),
        merge_driving_manifest_path: str | None = None,
        merge_driving_params: dict[str, Any] | None = None,
        seed: int = 42,
    ) -> None:
        self._tasks = tuple(tasks)
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.flip_prob = float(flip_prob)
        self.bgr_order = bgr_order
        self._rng = random.Random(seed)
        self.split = split

        pairs: list[tuple[Path, Path]] = []
        self.sample_ids: list[str] = []
        self.merge_source = None
        self.driving_dataset = None
        if manifest_path is not None:
            if not split:
                raise ValueError("split ('train'|'val'|'test') is required with manifest_path")
            m_path = Path(manifest_path)
            root_dir = Path(data_root) if data_root is not None else m_path.resolve().parents[1] / "data"
            rows = verify_and_load_manifest(m_path, split=split, lock_path=lock_path)
            excluded_clips: set[str] = set()
            excluded_samples: set[str] = set()
            if exclude_eval_manifest_path is not None:
                eval_splits = set(exclude_eval_splits)
                with Path(exclude_eval_manifest_path).open("r", newline="", encoding="utf-8") as f:
                    for erow in csv.DictReader(f):
                        if erow.get("split") in eval_splits:
                            if erow.get("clip_id"):
                                excluded_clips.add(erow["clip_id"])
                            if erow.get("sample_id"):
                                excluded_samples.add(erow["sample_id"])
            for row in rows:
                if (excluded_clips or excluded_samples) and (
                    row.get("clip_id") in excluded_clips or row.get("sample_id") in excluded_samples
                ):
                    continue
                img_p = root_dir / row["image_relpath"]
                msk_p = root_dir / row["mask_relpath"]
                if not img_p.is_file() or not msk_p.is_file():
                    raise FileNotFoundError(f"Missing locked sample file: {img_p} / {msk_p}")
                pairs.append((img_p, msk_p))
                self.sample_ids.append(row.get("sample_id", img_p.stem))
        else:
            if images_dir is None or bitmasks_dir is None:
                raise ValueError("Provide either manifest_path or both images_dir and bitmasks_dir")
            self.images_dir = Path(images_dir)
            self.bitmasks_dir = Path(bitmasks_dir)
            if not self.images_dir.is_dir():
                raise FileNotFoundError(f"Images dir not found: {self.images_dir}")
            if not self.bitmasks_dir.is_dir():
                raise FileNotFoundError(f"Bitmasks dir not found: {self.bitmasks_dir}")
            for mask_path in sorted(self.bitmasks_dir.glob("*.png")):
                img_path = self.images_dir / f"{mask_path.stem}.jpg"
                if img_path.is_file():
                    pairs.append((img_path, mask_path))

        if max_samples is not None:
            pairs = pairs[: int(max_samples)]
        if not pairs:
            raise RuntimeError("No paired BDD100K ins_seg samples resolved")
        self.samples = pairs
        if merge_driving_manifest_path is not None:
            from .bdd100k_driving import BDD100KDrivingDataset

            params = dict(merge_driving_params or {})
            params["include_sample_ids"] = self.sample_ids
            params.update(manifest_path=merge_driving_manifest_path, split="train",
                          tasks=("drivable", "lane"))
            driving = BDD100KDrivingDataset(**params)
            self.driving_dataset = driving
            driving_by_id = {entry[0]: entry[2] for entry in driving.samples}
            overlap = {sid for sid in self.sample_ids if sid in driving_by_id}
            self.merge_source = {sid: driving_by_id[sid] for sid in overlap}
            print(f"[BDD100KInsSegDataset] overlapping found={len(overlap)} merged={len(overlap)}", flush=True)

    @property
    def tasks(self) -> tuple[str, ...]:
        return self._tasks

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _decode_bitmask(mask_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rgba = np.asarray(Image.open(mask_path).convert("RGBA"))
        h, w = rgba.shape[:2]
        cat_map = rgba[..., 0]  # 1..8 = thing classes, 0 = background
        inst_map = rgba[..., 3].astype(np.int32)  # 1..N = distinct instances

        slices = find_objects(inst_map)
        boxes: list[list[float]] = []
        labels: list[int] = []
        masks: list[np.ndarray] = []
        for iid, slc in enumerate(slices, start=1):
            if slc is None:
                continue
            sy, sx = slc
            x1, x2 = float(sx.start), float(sx.stop)
            y1, y2 = float(sy.start), float(sy.stop)
            if x2 - x1 < 1.0 or y2 - y1 < 1.0:
                continue
            sub_inst = inst_map[sy, sx] == iid
            cls_nz = cat_map[sy, sx][sub_inst]
            cls_nz = cls_nz[cls_nz > 0]
            if cls_nz.size == 0:
                continue
            cls_id = int(np.bincount(cls_nz).argmax()) - 1
            if cls_id < 0 or cls_id >= 8:
                continue
            m_full = np.zeros((h, w), dtype=np.uint8)
            m_full[sy, sx] = sub_inst.astype(np.uint8)
            boxes.append([x1, y1, x2, y2])
            labels.append(cls_id)
            masks.append(m_full)

        if not boxes:
            h, w = rgba.shape[:2]
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
                np.zeros((0, h, w), dtype=np.uint8),
            )
        return (
            np.asarray(boxes, dtype=np.float32),
            np.asarray(labels, dtype=np.int64),
            np.stack(masks, axis=0),
        )

    def __getitem__(self, idx: int) -> dict[str, Any]:
        img_path, mask_path = self.samples[idx]
        image_rgb = np.asarray(Image.open(img_path).convert("RGB"))
        boxes, labels, masks = self._decode_bitmask(mask_path)

        merge_masks = None
        sample_id = self.sample_ids[idx] if idx < len(self.sample_ids) else ""
        if self.merge_source is not None and sample_id in self.merge_source:
            packed = np.asarray(Image.open(self.merge_source[sample_id]))
            driv_raw, lane_raw = self.driving_dataset.decode_packed_mask(packed)
            merge_masks = np.stack([driv_raw, lane_raw])

        img_t, boxes_s, masks_s, meta = resize_and_pad_sample(
            image_rgb,
            boxes=boxes,
            masks=masks if merge_masks is None else np.concatenate([masks, merge_masks], axis=0),
            target_size=self.image_size,
            bgr_order=self.bgr_order,
            flip_prob=self.flip_prob,
            rng=self._rng,
        )
        meta["image_id"] = idx
        meta["file_name"] = img_path.name

        boxes_t = torch.from_numpy(boxes_s)
        labels_t = torch.from_numpy(labels)
        masks_t = (
            torch.from_numpy(masks_s[: len(masks)])
            if masks_s is not None
            else torch.zeros((0, self.image_size[0], self.image_size[1]), dtype=torch.uint8)
        )
        merged_targets = {}
        if merge_masks is not None and masks_s is not None:
            # resize_and_pad_sample uses the same resize, padding, and sampled flip for every mask.
            merged_targets = {
                "drivable": torch.from_numpy(masks_s[-2].astype(np.uint8)).long(),
                "lane": torch.from_numpy(masks_s[-1]).unsqueeze(0).float(),
            }

        targets: dict[str, Any] = {}
        task_masks: dict[str, bool] = {}
        for task in self._tasks:
            task_masks[task] = True
            if task == "det":
                targets[task] = {"boxes": boxes_t, "labels": labels_t}
            elif task == "ins_seg":
                targets[task] = {"boxes": boxes_t, "labels": labels_t, "masks": masks_t}
        task_masks.update({"drivable": merge_masks is not None, "lane": merge_masks is not None})
        targets.update(merged_targets)

        return {
            "image": img_t,
            "targets": targets,
            "task_masks": task_masks,
            "meta": meta,
        }
