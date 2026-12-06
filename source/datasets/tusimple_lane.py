"""TuSimple lane segmentation and row-wise (QuantLaneNet) dataset adapter."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from core.registry import DATASETS

from .base import BaseMultiTaskDataset
from .manifest_lock import verify_and_load_manifest


@DATASETS.register("TuSimpleLaneDataset")
class TuSimpleLaneDataset(BaseMultiTaskDataset):
    """Loads locked TuSimple image + seg_label pairs for binary lane and QuantLaneNet."""

    def __init__(
        self,
        manifest_path: str | None = None,
        lock_path: str | None = None,
        data_root: str | None = None,
        split: str | None = None,
        tasks: Sequence[str] = ("lane",),
        image_size: Sequence[int] = (384, 640),
        bgr_order: bool = False,
        imagenet_norm: bool = True,
        flip_prob: float = 0.0,
        num_quant_lanes: int = 4,
        quant_stride: int = 8,
        pad_tb: Sequence[int] | None = None,
        max_samples: int | None = None,
        seed: int = 42,
    ) -> None:
        self._tasks = tuple(tasks)
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.bgr_order = bool(bgr_order)
        self.imagenet_norm = bool(imagenet_norm)
        self.flip_prob = float(flip_prob)
        self.num_quant_lanes = int(num_quant_lanes)
        self.quant_stride = int(quant_stride)
        self.pad_tb = tuple(int(v) for v in pad_tb) if pad_tb else None
        self._rng = random.Random(seed)

        if manifest_path is None or not split:
            raise ValueError("TuSimpleLaneDataset requires locked manifest_path and split")
        m_path = Path(manifest_path)
        root_dir = Path(data_root) if data_root is not None else m_path.resolve().parents[1] / "data"
        rows = verify_and_load_manifest(m_path, split=split, lock_path=lock_path)
        self.samples: list[tuple[str, Path, Path]] = []
        for row in rows:
            img_p = root_dir / row["image_relpath"]
            msk_p = root_dir / row["mask_relpath"]
            if not img_p.is_file() or not msk_p.is_file():
                raise FileNotFoundError(f"Missing locked TuSimple file: {img_p} / {msk_p}")
            self.samples.append((row["sample_id"], img_p, msk_p))

        if max_samples is not None:
            self.samples = self.samples[: int(max_samples)]

    @property
    def tasks(self) -> tuple[str, ...]:
        return self._tasks

    def __len__(self) -> int:
        return len(self.samples)

    def _encode_quant_lane(self, inst_mask: np.ndarray) -> dict[str, torch.Tensor]:
        """Convert instance mask (H, W) into QuantLaneNet (4, H//8) cls_bins & vert_mask."""
        h, w = inst_mask.shape
        rows = max(1, h // self.quant_stride)
        cols = max(1, w // self.quant_stride)
        cls_bins = torch.zeros((self.num_quant_lanes, rows), dtype=torch.long)
        vert_mask = torch.zeros((self.num_quant_lanes, rows), dtype=torch.float32)

        inst_ids = np.unique(inst_mask)
        inst_ids = inst_ids[inst_ids > 0]
        lane_x_means: list[tuple[float, int]] = []
        for iid in inst_ids:
            xs = np.where(inst_mask == iid)[1]
            if xs.size > 0:
                lane_x_means.append((float(xs.mean()), int(iid)))
        lane_x_means.sort(key=lambda t: t[0])

        for lane_idx, (_, iid) in enumerate(lane_x_means[: self.num_quant_lanes]):
            m = inst_mask == iid
            for r in range(rows):
                y0 = r * self.quant_stride
                y1 = min(h, y0 + self.quant_stride)
                xs = np.where(m[y0:y1, :])[1]
                if xs.size > 0:
                    x_bin = int(np.clip(round(float(xs.mean()) / self.quant_stride), 0, cols - 1))
                    cls_bins[lane_idx, r] = x_bin
                    vert_mask[lane_idx, r] = 1.0
        return {"cls_bins": cls_bins, "vert_mask": vert_mask}

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sid, img_p, msk_p = self.samples[idx]
        image_rgb = np.array(Image.open(img_p).convert("RGB"), copy=True)
        mk_raw = np.array(Image.open(msk_p), copy=True)
        inst_raw = mk_raw[..., 0] if mk_raw.ndim == 3 else mk_raw

        dst_h, dst_w = self.image_size
        if self.pad_tb:
            top, bottom = self.pad_tb
            inner_h = max(1, dst_h - top - bottom)
        else:
            top, bottom = 0, 0
            inner_h = dst_h

        img_t = torch.from_numpy(image_rgb).permute(2, 0, 1).unsqueeze(0).float()
        if (img_t.shape[-2], img_t.shape[-1]) != (inner_h, dst_w):
            img_t = F.interpolate(img_t, size=(inner_h, dst_w), mode="bilinear", align_corners=False)

        inst_t = torch.from_numpy(inst_raw).unsqueeze(0).unsqueeze(0).float()
        if (inst_t.shape[-2], inst_t.shape[-1]) != (inner_h, dst_w):
            inst_t = F.interpolate(inst_t, size=(inner_h, dst_w), mode="nearest")

        if self.flip_prob > 0.0 and self._rng.random() < self.flip_prob:
            img_t = torch.flip(img_t, dims=[3])
            inst_t = torch.flip(inst_t, dims=[3])

        if top > 0 or bottom > 0:
            img_t = F.pad(img_t, (0, 0, top, bottom), value=0.0)
            inst_t = F.pad(inst_t, (0, 0, top, bottom), value=0.0)

        if self.bgr_order:
            img_t = img_t[:, [2, 1, 0], :, :]

        if self.imagenet_norm:
            mean = [103.53, 116.28, 123.675] if self.bgr_order else [123.675, 116.28, 103.53]
            std = [57.375, 57.12, 58.395] if self.bgr_order else [58.395, 57.12, 57.375]
            mean_t = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
            std_t = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
            img_t = (img_t - mean_t) / std_t
        else:
            img_t = img_t / 255.0

        img_t = img_t.squeeze(0)
        inst_resized = inst_t.squeeze(0).squeeze(0).numpy().astype(np.int32)
        bin_mask = torch.from_numpy((inst_resized > 0).astype(np.float32)).unsqueeze(0)

        targets: dict[str, Any] = {}
        task_masks: dict[str, bool] = {}
        for task in self._tasks:
            task_masks[task] = True
            if task == "lane":
                targets[task] = bin_mask
            elif task == "quant_lane":
                targets[task] = self._encode_quant_lane(inst_resized)

        return {
            "image": img_t,
            "targets": targets,
            "task_masks": task_masks,
            "meta": {"sample_id": sid, "file_name": img_p.name},
        }
