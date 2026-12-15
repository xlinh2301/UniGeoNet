"""BDD100K 100K driving dataset (det + drivable + lane) and partial-label multi-dataset mixer."""

from __future__ import annotations

import json
import csv
import random
from pathlib import Path
from typing import Any, Literal, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from core.config import ComponentConfig
from core.registry import DATASETS, build_from_cfg

from .base import BaseMultiTaskDataset
from .manifest_lock import verify_and_load_manifest
from .transforms import resize_and_pad_sample

_BDD8_2018_MAP = {
    "person": 0,
    "pedestrian": 0,
    "rider": 1,
    "car": 2,
    "truck": 3,
    "bus": 4,
    "train": 5,
    "motor": 6,
    "motorcycle": 6,
    "bike": 7,
    "bicycle": 7,
}
_VEHICLE_MAP = {
    "car": 0,
    "truck": 0,
    "bus": 0,
    "train": 0,
}


@DATASETS.register("BDD100KDrivingDataset")
class BDD100KDrivingDataset(BaseMultiTaskDataset):
    """Loads locked BDD100K 100K packed drivable/lane masks and 2018 JSON detection boxes."""

    def __init__(
        self,
        manifest_path: str,
        lock_path: str | None = None,
        data_root: str | None = None,
        split: str = "train",
        tasks: Sequence[str] = ("drivable", "lane"),
        image_size: Sequence[int] = (384, 640),
        resize_mode: Literal["stretch", "keep_aspect_pad"] = "stretch",
        pad_tb: Sequence[int] | None = None,
        pad_value: float = 114.0,
        bgr_order: bool = False,
        imagenet_norm: bool = False,
        mean: Sequence[float] = (123.675, 116.28, 103.53),
        std: Sequence[float] = (58.395, 57.12, 57.375),
        drivable_binary: bool = True,
        lane_thickness: int = 2,
        det_class_mode: Literal["bdd8", "vehicle"] = "bdd8",
        flip_prob: float = 0.0,
        exclude_10k_eval_overlap: bool = False,
        exclude_sample_ids_from_manifest: str | None = None,
        exclude_sample_ids_splits: Sequence[str] = ("train",),
        include_sample_ids: Sequence[str] | None = None,
        weather_filter: Sequence[str] | None = None,
        timeofday_filter: Sequence[str] | None = None,
        scene_filter: Sequence[str] | None = None,
        max_samples: int | None = None,
        seed: int = 42,
        sublane: dict[str, Any] | None = None,
        lane_mask8: bool = False,
        subset_fraction: float | None = None,
        subset_seed: int = 0,
    ) -> None:
        self._tasks = tuple(tasks)
        # SubLane: continuous-polyline lane targets (stretch mode only); lane target becomes a dict.
        self.sublane = dict(sublane) if sublane else None
        self.lane_mask8 = bool(lane_mask8)
        if (self.sublane or self.lane_mask8) and resize_mode != "stretch":
            raise ValueError("sublane / lane_mask8 require resize_mode='stretch'")
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.resize_mode = resize_mode
        self.pad_tb = tuple(int(v) for v in pad_tb) if pad_tb else None
        self.pad_value = float(pad_value)
        self.bgr_order = bool(bgr_order)
        self.imagenet_norm = bool(imagenet_norm)
        self.mean = tuple(float(v) for v in mean)
        self.std = tuple(float(v) for v in std)
        self.drivable_binary = bool(drivable_binary)
        self.lane_thickness = int(lane_thickness)
        self.det_class_mode = det_class_mode
        self.flip_prob = float(flip_prob)
        self._rng = random.Random(seed)
        self.split = split

        m_path = Path(manifest_path)
        root_dir = Path(data_root) if data_root is not None else m_path.resolve().parents[1] / "data"
        rows = verify_and_load_manifest(m_path, split=split, lock_path=lock_path)
        excluded_ids: set[str] = set()
        if exclude_sample_ids_from_manifest is not None and split in set(exclude_sample_ids_splits):
            with Path(exclude_sample_ids_from_manifest).open("r", newline="", encoding="utf-8") as f:
                excluded_ids = {r["sample_id"] for r in csv.DictReader(f)
                                if r.get("split") == split and r.get("sample_id")}
        n_excluded = 0
        include_ids = set(include_sample_ids) if include_sample_ids is not None else None

        w_set = set(weather_filter) if weather_filter else None
        t_set = set(timeofday_filter) if timeofday_filter else None
        s_set = set(scene_filter) if scene_filter else None

        self.samples: list[tuple[str, Path, Path, Path, str, str, str]] = []
        for r in rows:
            if include_ids is not None and r.get("sample_id") not in include_ids:
                continue
            if r.get("sample_id") in excluded_ids:
                n_excluded += 1
                continue
            if exclude_10k_eval_overlap and r.get("overlaps_10k_eval") == "1":
                continue
            if w_set is not None and r.get("weather") not in w_set:
                continue
            if t_set is not None and r.get("timeofday") not in t_set:
                continue
            if s_set is not None and r.get("scene") not in s_set:
                continue
            img_p = root_dir / r["image_relpath"]
            msk_p = root_dir / r["mask_relpath"]
            jsn_p = root_dir / r["json_relpath"]
            if not img_p.is_file() or not msk_p.is_file():
                raise FileNotFoundError(f"Missing locked BDD100K sample: {img_p} / {msk_p}")
            if ("det" in self._tasks or "ins_seg" in self._tasks) and not jsn_p.is_file():
                raise FileNotFoundError(f"Missing locked BDD100K json: {jsn_p}")
            self.samples.append(
                (
                    r["sample_id"],
                    img_p,
                    msk_p,
                    jsn_p,
                    r.get("weather", ""),
                    r.get("timeofday", ""),
                    r.get("scene", ""),
                )
            )
            if max_samples is not None and len(self.samples) >= int(max_samples):
                break

        if not self.samples:
            raise RuntimeError(f"No samples resolved for split='{split}' from {manifest_path}")
        if subset_fraction is not None and 0.0 < float(subset_fraction) < 1.0:
            # deterministic random subset (TriLoop 20% ablations); default None keeps every sample
            import random as _random

            k = max(1, int(round(len(self.samples) * float(subset_fraction))))
            keep = sorted(_random.Random(int(subset_seed)).sample(range(len(self.samples)), k))
            self.samples = [self.samples[i] for i in keep]
        if exclude_sample_ids_from_manifest is not None:
            print(f"[BDD100KDrivingDataset] excluded overlapping sample_ids: {n_excluded}", flush=True)

    @property
    def tasks(self) -> tuple[str, ...]:
        return self._tasks

    def __len__(self) -> int:
        return len(self.samples)

    def decode_packed_mask(self, packed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        driv_raw = packed & 0b11
        lane_raw = (packed >> 2) & 0b1
        if self.lane_thickness > 2 and lane_raw.any():
            k = max(3, self.lane_thickness - 1)
            kernel = np.ones((k, k), dtype=np.uint8)
            lane_raw = cv2.dilate(lane_raw.astype(np.uint8), kernel, iterations=1)
        if self.drivable_binary:
            driv_raw = (driv_raw > 0).astype(np.uint8)
        return driv_raw, lane_raw

    def _load_det_boxes(self, json_path: Path) -> tuple[np.ndarray, np.ndarray]:
        cat_map = _VEHICLE_MAP if self.det_class_mode == "vehicle" else _BDD8_2018_MAP
        data = json.loads(json_path.read_text(encoding="utf-8"))
        frames = data.get("frames") or []
        objs = frames[0].get("objects", []) if frames else []
        boxes: list[list[float]] = []
        labels: list[int] = []
        for obj in objs:
            if "box2d" not in obj:
                continue
            cat = str(obj.get("category", ""))
            if cat not in cat_map:
                continue
            b = obj["box2d"]
            x1, y1, x2, y2 = float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"])
            if x2 - x1 < 1.0 or y2 - y1 < 1.0:
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(cat_map[cat])
        if not boxes:
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)
        return np.asarray(boxes, dtype=np.float32), np.asarray(labels, dtype=np.int64)

    def _normalize_tensor(self, img_t: torch.Tensor) -> torch.Tensor:
        if self.bgr_order:
            img_t = img_t[:, [2, 1, 0], :, :]
            mean_vals = [self.mean[2], self.mean[1], self.mean[0]]
            std_vals = [self.std[2], self.std[1], self.std[0]]
        else:
            mean_vals = list(self.mean)
            std_vals = list(self.std)

        if self.imagenet_norm:
            mean_t = torch.tensor(mean_vals, dtype=torch.float32).view(1, 3, 1, 1)
            std_t = torch.tensor(std_vals, dtype=torch.float32).view(1, 3, 1, 1)
            img_t = (img_t - mean_t) / std_t
        else:
            img_t = img_t / 255.0
        return img_t.squeeze(0)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sid, img_p, msk_p, jsn_p, weather, timeofday, scene = self.samples[idx]
        image_rgb = np.asarray(Image.open(img_p).convert("RGB"))
        packed = np.asarray(Image.open(msk_p))
        driv_raw, lane_raw = self.decode_packed_mask(packed)

        if "det" in self._tasks or "ins_seg" in self._tasks:
            boxes, labels = self._load_det_boxes(jsn_p)
        else:
            boxes = np.zeros((0, 4), dtype=np.float32)
            labels = np.zeros((0,), dtype=np.int64)

        ori_h, ori_w = image_rgb.shape[:2]

        if self.resize_mode == "keep_aspect_pad":
            # Keep exact aspect ratio + letterbox alignment with BDD10KInsSegDataset.
            # Note: resize_and_pad_sample always normalizes with imagenet_norm when used directly,
            # so handle non-imagenet [0,1] scaling explicitly when requested.
            sem_stack = np.stack([driv_raw, lane_raw], axis=0)
            if self.imagenet_norm:
                img_t, boxes_s, sem_s, meta = resize_and_pad_sample(
                    image_rgb,
                    boxes=boxes,
                    masks=sem_stack,
                    target_size=self.image_size,
                    mean=self.mean,
                    std=self.std,
                    bgr_order=self.bgr_order,
                    flip_prob=self.flip_prob,
                    rng=self._rng,
                )
            else:
                img_t, boxes_s, sem_s, meta = resize_and_pad_sample(
                    image_rgb,
                    boxes=boxes,
                    masks=sem_stack,
                    target_size=self.image_size,
                    mean=(0.0, 0.0, 0.0),
                    std=(255.0, 255.0, 255.0),
                    bgr_order=self.bgr_order,
                    flip_prob=self.flip_prob,
                    rng=self._rng,
                )
            driv_t = torch.from_numpy(sem_s[0]).long()
            lane_t = torch.from_numpy(sem_s[1]).unsqueeze(0).float()
        else:
            dst_h, dst_w = self.image_size
            top, bottom = self.pad_tb if self.pad_tb else (0, 0)
            inner_h = max(1, dst_h - top - bottom)

            img_t = torch.from_numpy(np.array(image_rgb, copy=True)).permute(2, 0, 1).unsqueeze(0).float()
            if (ori_h, ori_w) != (inner_h, dst_w):
                img_t = F.interpolate(img_t, size=(inner_h, dst_w), mode="bilinear", align_corners=False)

            driv_u = torch.from_numpy(driv_raw).unsqueeze(0).unsqueeze(0).float()
            lane_u = torch.from_numpy(lane_raw).unsqueeze(0).unsqueeze(0).float()
            lane8_u = None
            if self.lane_mask8:
                # WMD "8px" protocol: 2px raw mask dilated 7x7 at original res (see decode_packed_mask).
                l8 = cv2.dilate(((packed >> 2) & 0b1).astype(np.uint8), np.ones((7, 7), np.uint8), 1)
                lane8_u = torch.from_numpy(l8).unsqueeze(0).unsqueeze(0).float()
            if (ori_h, ori_w) != (inner_h, dst_w):
                driv_u = F.interpolate(driv_u, size=(inner_h, dst_w), mode="nearest")
                lane_u = F.interpolate(lane_u, size=(inner_h, dst_w), mode="nearest")
                if lane8_u is not None:
                    lane8_u = F.interpolate(lane8_u, size=(inner_h, dst_w), mode="nearest")

            boxes_s = boxes.astype(np.float32, copy=True)
            sx = dst_w / float(ori_w)
            sy = inner_h / float(ori_h)
            if len(boxes_s) > 0:
                boxes_s[:, [0, 2]] *= sx
                boxes_s[:, [1, 3]] *= sy
                if top > 0:
                    boxes_s[:, [1, 3]] += float(top)

            flipped = False
            if self.flip_prob > 0.0 and self._rng.random() < self.flip_prob:
                flipped = True
                img_t = torch.flip(img_t, dims=[3])
                driv_u = torch.flip(driv_u, dims=[3])
                lane_u = torch.flip(lane_u, dims=[3])
                if lane8_u is not None:
                    lane8_u = torch.flip(lane8_u, dims=[3])
                if len(boxes_s) > 0:
                    x1 = dst_w - boxes_s[:, 2]
                    x2 = dst_w - boxes_s[:, 0]
                    boxes_s[:, 0] = x1
                    boxes_s[:, 2] = x2

            if top > 0 or bottom > 0:
                img_t = F.pad(img_t, (0, 0, top, bottom), value=0.0 if not self.imagenet_norm else self.pad_value)
                driv_u = F.pad(driv_u, (0, 0, top, bottom), value=0.0)
                lane_u = F.pad(lane_u, (0, 0, top, bottom), value=0.0)
                if lane8_u is not None:
                    lane8_u = F.pad(lane8_u, (0, 0, top, bottom), value=0.0)

            img_t = self._normalize_tensor(img_t)
            driv_t = driv_u.squeeze(0).squeeze(0).long()
            lane_t = lane_u.squeeze(0).float()  # (1, H, W)
            if self.sublane or self.lane_mask8:
                lane_d: dict[str, torch.Tensor] = {"mask": lane_t}
                if lane8_u is not None:
                    lane_d["mask8"] = lane8_u.squeeze(0).float()
                if self.sublane:
                    from .sublane_targets import (
                        build_sublane_targets, load_lane_polylines, transform_polylines,
                    )
                    polys = load_lane_polylines(jsn_p) if jsn_p.is_file() else []
                    stride_s = int(self.sublane.get("stride", 2))
                    if self.sublane.get("t0_instances", False) and polys:
                        from tools.t0_lane_instances import dense as t0_dense, merge_lanes as t0_merge
                        dense_lanes = [t0_dense(p, spacing=1.0) for p in polys if len(p) >= 2]
                        merged_1280, _ = t0_merge(dense_lanes, threshold=int(self.sublane.get("t0_merge_thr", 4)))
                        merged_net = transform_polylines(merged_1280, sx, sy, float(top), dst_w, flipped)
                        inst_map = np.zeros((dst_h // stride_s, dst_w // stride_s), dtype=np.int32)
                        for li, mp in enumerate(merged_net):
                            pts = np.round(mp / float(stride_s)).astype(np.int32).reshape(-1, 1, 2)
                            if len(pts) >= 2:
                                cv2.polylines(inst_map, [pts], isClosed=False, color=int(li + 1), thickness=2)
                        lane_d["instance_map"] = torch.from_numpy(inst_map.astype(np.int64)).unsqueeze(0)
                    polys = transform_polylines(polys, sx, sy, float(top), dst_w, flipped)
                    tg = build_sublane_targets(
                        polys, (dst_h, dst_w),
                        stride=stride_s,
                        sigma_cells=float(self.sublane.get("sigma_cells", 1.0)),
                        reg_radius_cells=float(self.sublane.get("reg_radius_cells", 2.0)),
                        pos_radius_cells=float(self.sublane.get("pos_radius_cells", 0.5)),
                        smooth_flattop=bool(self.sublane.get("smooth_flattop", False)),
                    )
                    lane_d.update({k: torch.from_numpy(v) for k, v in tg.items()})
                lane_t = lane_d  # type: ignore[assignment]
            meta = {
                "ori_shape": (ori_h, ori_w),
                "img_shape": (dst_h, dst_w),
                "pad_shape": (dst_h, dst_w),
                "scale_xy": (sx, sy),
                "flipped": flipped,
            }

        meta["image_id"] = idx
        meta["sample_id"] = sid
        meta["file_name"] = img_p.name
        meta["weather"] = weather
        meta["timeofday"] = timeofday
        meta["scene"] = scene

        targets: dict[str, Any] = {}
        task_masks: dict[str, bool] = {}
        for task in self._tasks:
            task_masks[task] = True
            if task == "drivable":
                targets[task] = driv_t
            elif task == "lane":
                targets[task] = lane_t
            elif task == "det":
                targets[task] = {
                    "boxes": torch.from_numpy(boxes_s),
                    "labels": torch.from_numpy(labels),
                }
            elif task == "ins_seg":
                targets[task] = {
                    "boxes": torch.from_numpy(boxes_s),
                    "labels": torch.from_numpy(labels),
                    "masks": None,
                }

        return {
            "image": img_t,
            "targets": targets,
            "task_masks": task_masks,
            "meta": meta,
        }


@DATASETS.register("CombinedMultiTaskDataset")
class CombinedMultiTaskDataset(BaseMultiTaskDataset):
    """Combines partial-label datasets (e.g. BDD100K 10K ins_seg + BDD100K 100K det/driv/lane)."""

    def __init__(
        self,
        datasets: Sequence[ComponentConfig | dict[str, Any]],
        tasks: Sequence[str] | None = None,
        repeat_factors: Sequence[int] | None = None,
    ) -> None:
        if not datasets:
            raise ValueError("CombinedMultiTaskDataset requires at least one child dataset")
        self.children: list[BaseMultiTaskDataset] = []
        for ds_cfg in datasets:
            cfg = ds_cfg if isinstance(ds_cfg, ComponentConfig) else ComponentConfig(**ds_cfg)
            self.children.append(build_from_cfg(cfg, DATASETS))

        if repeat_factors is not None:
            if len(repeat_factors) != len(self.children):
                raise ValueError("repeat_factors length must match datasets")
            self.repeats = [max(1, int(r)) for r in repeat_factors]
        else:
            self.repeats = [1 for _ in self.children]

        ordered: list[str] = list(tasks) if tasks else []
        seen = set(ordered)
        for ch in self.children:
            for t in ch.tasks:
                if t not in seen:
                    seen.add(t)
                    ordered.append(t)
        self._tasks = tuple(ordered)

        self._index: list[tuple[int, int]] = []
        for c_idx, (ch, rep) in enumerate(zip(self.children, self.repeats)):
            n = len(ch)
            for _ in range(rep):
                for s_idx in range(n):
                    self._index.append((c_idx, s_idx))
        self.child_indices = [c_idx for c_idx, _ in self._index]

    def child_index(self, idx: int) -> int:
        return self._index[idx][0]

    @property
    def tasks(self) -> tuple[str, ...]:
        return self._tasks

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        c_idx, s_idx = self._index[idx]
        return self.children[c_idx][s_idx]
