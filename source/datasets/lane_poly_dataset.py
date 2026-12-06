"""Polyline lane dataset adapter for CULane and CurveLanes -> SubLane geometric targets."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from core.registry import DATASETS

from .base import BaseMultiTaskDataset
from .sublane_targets import build_sublane_targets, transform_polylines


def _read_culane_lines(txt_path: Path) -> list[np.ndarray]:
    if not txt_path.is_file():
        return []
    polys: list[np.ndarray] = []
    for line in txt_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 4:
            continue
        coords = np.array([float(v) for v in parts], dtype=np.float64).reshape(-1, 2)
        if len(coords) >= 2:
            polys.append(coords)
    return polys


def _read_curvelanes_lines(json_path: Path) -> list[np.ndarray]:
    if not json_path.is_file():
        return []
    data = json.loads(json_path.read_text(encoding="utf-8"))
    lines = data.get("Lines") or []
    polys: list[np.ndarray] = []
    for ln in lines:
        if len(ln) < 2:
            continue
        pts = np.array([[float(p["x"]), float(p["y"])] for p in ln], dtype=np.float64)
        if len(pts) >= 2:
            polys.append(pts)
    return polys


@DATASETS.register("LanePolyDataset")
class LanePolyDataset(BaseMultiTaskDataset):
    """Loads CULane or CurveLanes images + polylines as SubLane geometric targets."""

    def __init__(
        self,
        source: str,
        data_root: str,
        split: str = "train",
        tasks: Sequence[str] = ("det", "drivable", "lane"),
        image_size: Sequence[int] = (384, 640),
        pad_tb: Sequence[int] | None = (12, 12),
        imagenet_norm: bool = True,
        flip_prob: float = 0.5,
        stride: int = 2,
        sigma_cells: float = 1.0,
        reg_radius_cells: float = 2.0,
        aspect_mode: str = "stretch",
        crop_top: int = 130,
        emit_seg_mask: bool = False,
        encode_ego_in_mask: bool = False,
        max_samples: int | None = None,
        seed: int = 42,
    ) -> None:
        self._tasks = tuple(tasks)
        self.source = source.lower()
        self.data_root = Path(data_root)
        self.split = split
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.pad_tb = tuple(int(v) for v in pad_tb) if pad_tb else (0, 0)
        self.imagenet_norm = bool(imagenet_norm)
        self.flip_prob = float(flip_prob)
        self.stride = int(stride)
        self.sigma_cells = float(sigma_cells)
        self.reg_radius_cells = float(reg_radius_cells)
        self.aspect_mode = str(aspect_mode)
        self.crop_top = int(crop_top)
        self.emit_seg_mask = bool(emit_seg_mask)
        self.encode_ego_in_mask = bool(encode_ego_in_mask)
        self._rng = random.Random(seed)

        self.samples: list[tuple[str, Path, Path]] = []
        if self.source == "culane":
            list_file = self.data_root / "list" / ("train_gt.txt" if split == "train" else "val_gt.txt" if split == "val" else "test.txt")
            for line in list_file.read_text(encoding="utf-8").splitlines():
                rel = line.strip().split()[0].lstrip("/")
                img_p = self.data_root / rel
                lbl_p = img_p.with_suffix(".lines.txt")
                if img_p.is_file():
                    self.samples.append((rel, img_p, lbl_p))
        elif self.source == "curvelanes":
            sub = "train" if split == "train" else "valid"
            list_file = self.data_root / "full" / "Curvelanes" / sub / f"{sub}.txt"
            base = self.data_root / "full" / "Curvelanes" / sub
            for line in list_file.read_text(encoding="utf-8").splitlines():
                rel = line.strip()
                if not rel:
                    continue
                img_p = base / rel
                stem = Path(rel).stem
                lbl_p = base / "labels" / f"{stem}.lines.json"
                if img_p.is_file():
                    self.samples.append((rel, img_p, lbl_p))
        else:
            raise ValueError(f"Unsupported LanePolyDataset source: {source}")

        if max_samples is not None:
            rng = random.Random(seed)
            idx = list(range(len(self.samples)))
            rng.shuffle(idx)
            self.samples = [self.samples[i] for i in idx[: int(max_samples)]]

    @property
    def tasks(self) -> tuple[str, ...]:
        return self._tasks

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sid, img_p, lbl_p = self.samples[index]
        with Image.open(img_p) as im:
            im = im.convert("RGB")
            ori_w, ori_h = im.size
            arr = np.asarray(im, dtype=np.float32) / 255.0

        img_t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        dst_h, dst_w = self.image_size
        polys = _read_culane_lines(lbl_p) if self.source == "culane" else _read_curvelanes_lines(lbl_p)

        if self.aspect_mode == "crop_letterbox" and self.source == "culane":
            ctop = min(self.crop_top, max(0, ori_h - 10))
            img_t = img_t[:, :, ctop:, :]
            ch_h = ori_h - ctop
            scale = min(float(dst_w) / float(ori_w), float(dst_h) / float(ch_h))
            new_w = int(round(ori_w * scale))
            new_h = int(round(ch_h * scale))
            top = (dst_h - new_h) // 2
            bottom = dst_h - new_h - top
            sx, sy = scale, scale
            img_t = F.interpolate(img_t, size=(new_h, new_w), mode="bilinear", align_corners=False)
            polys = [np.stack([p[:, 0], p[:, 1] - float(ctop)], axis=1) for p in polys]
            polys = [p[p[:, 1] >= -5.0] for p in polys if len(p) >= 2]
        else:
            top, bottom = self.pad_tb
            inner_h = dst_h - top - bottom
            sx = float(dst_w) / float(ori_w)
            sy = float(inner_h) / float(ori_h)
            img_t = F.interpolate(img_t, size=(inner_h, dst_w), mode="bilinear", align_corners=False)

        flipped = self._rng.random() < self.flip_prob
        if flipped:
            img_t = torch.flip(img_t, dims=[3])
        if top or bottom:
            img_t = F.pad(img_t, (0, 0, top, bottom), value=0.447)
        if img_t.shape[-1] != dst_w:
            pad_r = dst_w - img_t.shape[-1]
            img_t = F.pad(img_t, (0, pad_r, 0, 0), value=0.447)
        img_t = img_t.squeeze(0)
        if self.imagenet_norm:
            mean = torch.tensor([0.485, 0.456, 0.406], dtype=img_t.dtype).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], dtype=img_t.dtype).view(3, 1, 1)
            img_t = (img_t - mean) / std

        polys = transform_polylines(polys, sx, sy, float(top), dst_w, flipped)
        tg = build_sublane_targets(
            polys,
            (dst_h, dst_w),
            stride=self.stride,
            sigma_cells=self.sigma_cells,
            reg_radius_cells=self.reg_radius_cells,
        )
        lane_d: dict[str, Any] = {k: torch.from_numpy(v) for k, v in tg.items()}
        if self.emit_seg_mask:
            seg_mask = np.zeros((dst_h, dst_w), dtype=np.float32)
            for poly in polys:
                pts = np.round(poly).astype(np.int32).reshape(-1, 1, 2)
                if len(pts) >= 2:
                    cv2.polylines(seg_mask, [pts], isClosed=False, color=1.0, thickness=2)
            if top > 0:
                seg_mask[:top, :] = 0.0
            if bottom > 0:
                seg_mask[dst_h - bottom :, :] = 0.0
            if self.encode_ego_in_mask:
                lane_d["mask"] = -(1.0 + torch.from_numpy(seg_mask).unsqueeze(0))
            else:
                lane_d["mask"] = torch.from_numpy(seg_mask).unsqueeze(0)
        else:
            lane_d["mask"] = torch.full((1, dst_h, dst_w), -1.0, dtype=torch.float32)
        inst_map = np.zeros((dst_h // self.stride, dst_w // self.stride), dtype=np.int32)
        for li, poly in enumerate(polys):
            pts = np.round(poly / float(self.stride)).astype(np.int32).reshape(-1, 1, 2)
            if len(pts) >= 2:
                cv2.polylines(inst_map, [pts], isClosed=False, color=int(li + 1), thickness=2)
        lane_d["instance_map"] = torch.from_numpy(inst_map.astype(np.int64)).unsqueeze(0)

        targets: dict[str, Any] = {}
        task_masks: dict[str, bool] = {}
        for t in self._tasks:
            if t == "lane":
                targets["lane"] = lane_d
                task_masks["lane"] = True
            elif t == "det":
                targets["det"] = {"boxes": torch.zeros((0, 4)), "labels": torch.zeros((0,), dtype=torch.long)}
                task_masks["det"] = False
            elif t == "drivable":
                targets["drivable"] = torch.zeros((dst_h, dst_w), dtype=torch.long)
                task_masks["drivable"] = False

        return {
            "image": img_t,
            "targets": targets,
            "task_masks": task_masks,
            "meta": {
                "sample_id": sid,
                "ori_shape": (ori_h, ori_w),
                "img_shape": (dst_h, dst_w),
                "pad_tb": (top, bottom),
                "scale_xy": (sx, sy),
            },
        }
