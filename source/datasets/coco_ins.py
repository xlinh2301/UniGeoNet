"""MS COCO detection and instance segmentation dataset adapter via pycocotools."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO

from core.registry import DATASETS

from .base import BaseMultiTaskDataset
from .manifest_lock import verify_and_load_manifest
from .transforms import resize_and_pad_sample


@DATASETS.register("COCODetSegDataset")
class COCODetSegDataset(BaseMultiTaskDataset):
    """Loads COCO train/val images and polygon/RLE annotations via ``pycocotools``."""

    def __init__(
        self,
        images_dir: str,
        ann_file: str,
        manifest_path: str | None = None,
        lock_path: str | None = None,
        split: str | None = None,
        tasks: Sequence[str] = ("det", "ins_seg"),
        image_size: Sequence[int] = (480, 800),
        flip_prob: float = 0.0,
        max_samples: int | None = None,
        bgr_order: bool = True,
        filter_empty: bool = False,
        category_remap: dict[int | str, int] | None = None,
        seed: int = 42,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.ann_file = Path(ann_file)
        if not self.images_dir.is_dir():
            raise FileNotFoundError(f"COCO images dir not found: {self.images_dir}")
        if not self.ann_file.is_file():
            raise FileNotFoundError(f"COCO annotation file not found: {self.ann_file}")

        self._tasks = tuple(tasks)
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.flip_prob = float(flip_prob)
        self.bgr_order = bgr_order
        self._rng = random.Random(seed)
        self.split = split

        self.coco = COCO(str(self.ann_file))
        cat_ids = sorted(self.coco.getCatIds())
        if category_remap is not None:
            self.cat_id_to_label = {int(k): int(v) for k, v in category_remap.items()}
            self.label_to_cat_id = {int(v): int(k) for k, v in category_remap.items()}
        else:
            self.cat_id_to_label = {cid: idx for idx, cid in enumerate(cat_ids)}
            self.label_to_cat_id = {idx: cid for idx, cid in enumerate(cat_ids)}

        if manifest_path is not None:
            if not split:
                raise ValueError("split is required when manifest_path is set")
            rows = verify_and_load_manifest(manifest_path, split=split, lock_path=lock_path)
            img_ids = [int(r["sample_id"]) for r in rows]
        else:
            img_ids = sorted(self.coco.getImgIds())

        if filter_empty:
            allowed_cats = set(self.cat_id_to_label.keys())
            img_ids = [
                iid
                for iid in img_ids
                if any(
                    ann["category_id"] in allowed_cats
                    for ann in self.coco.loadAnns(self.coco.getAnnIds(imgIds=iid, iscrowd=False))
                )
            ]
        if max_samples is not None:
            img_ids = img_ids[: int(max_samples)]
        self.img_ids = img_ids

    @property
    def tasks(self) -> tuple[str, ...]:
        return self._tasks

    def __len__(self) -> int:
        return len(self.img_ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        img_id = self.img_ids[idx]
        info = self.coco.loadImgs([img_id])[0]
        img_path = self.images_dir / info["file_name"]
        image_rgb = np.asarray(Image.open(img_path).convert("RGB"))
        ori_h, ori_w = image_rgb.shape[:2]

        ann_ids = self.coco.getAnnIds(imgIds=[img_id], iscrowd=False)
        anns = self.coco.loadAnns(ann_ids)

        boxes: list[list[float]] = []
        labels: list[int] = []
        masks: list[np.ndarray] = []
        for ann in anns:
            if ann.get("iscrowd", 0):
                continue
            x, y, w, h = ann["bbox"]
            if w < 1.0 or h < 1.0:
                continue
            cid = ann["category_id"]
            if cid not in self.cat_id_to_label:
                continue
            m = self.coco.annToMask(ann).astype(np.uint8)
            boxes.append([float(x), float(y), float(x + w), float(y + h)])
            labels.append(self.cat_id_to_label[cid])
            masks.append(m)

        if boxes:
            boxes_np = np.asarray(boxes, dtype=np.float32)
            labels_np = np.asarray(labels, dtype=np.int64)
            masks_np = np.stack(masks, axis=0)
        else:
            boxes_np = np.zeros((0, 4), dtype=np.float32)
            labels_np = np.zeros((0,), dtype=np.int64)
            masks_np = np.zeros((0, ori_h, ori_w), dtype=np.uint8)

        img_t, boxes_s, masks_s, meta = resize_and_pad_sample(
            image_rgb,
            boxes=boxes_np,
            masks=masks_np,
            target_size=self.image_size,
            bgr_order=self.bgr_order,
            flip_prob=self.flip_prob,
            rng=self._rng,
        )
        meta["image_id"] = int(img_id)
        meta["file_name"] = info["file_name"]

        boxes_t = torch.from_numpy(boxes_s)
        labels_t = torch.from_numpy(labels_np)
        masks_t = (
            torch.from_numpy(masks_s)
            if masks_s is not None
            else torch.zeros((0, self.image_size[0], self.image_size[1]), dtype=torch.uint8)
        )

        targets: dict[str, Any] = {}
        task_masks: dict[str, bool] = {}
        for task in self._tasks:
            task_masks[task] = True
            if task == "det":
                targets[task] = {"boxes": boxes_t, "labels": labels_t}
            elif task == "ins_seg":
                targets[task] = {"boxes": boxes_t, "labels": labels_t, "masks": masks_t}

        return {
            "image": img_t,
            "targets": targets,
            "task_masks": task_masks,
            "meta": meta,
        }
