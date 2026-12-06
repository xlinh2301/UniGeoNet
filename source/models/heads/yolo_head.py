"""Anchor-based 3-scale YOLO detection head (TriLiteNet)."""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn
from torchvision.ops import batched_nms

from core.registry import HEADS
from core.types import FeaturePyramid

from .base import BaseTaskHead

_TRILITE_ANCHORS: tuple[tuple[int, ...], ...] = (
    (4, 12, 7, 19, 11, 28),
    (17, 40, 25, 58, 38, 89),
    (62, 136, 88, 206, 124, 412),
)


@HEADS.register("YOLODetectHead")
class YOLODetectHead(BaseTaskHead):
    """Multi-scale anchor-based YOLO detection head over P3, P4, P5."""

    def __init__(
        self,
        task_name: str,
        in_channels: dict[str, int],
        in_strides: dict[str, int],
        in_stages: Sequence[str] = ("det_s8", "det_s16", "det_s32"),
        num_classes: int = 1,
        anchors: Sequence[Sequence[int]] = _TRILITE_ANCHORS,
        nms_iou_thr: float = 0.45,
        score_thr: float = 0.05,
        max_per_img: int = 100,
    ) -> None:
        super().__init__(task_name, in_channels, in_strides, in_stages=in_stages)
        self._ordered_stages = tuple(sorted(self.in_stages, key=lambda s: self.in_strides[s]))
        if len(anchors) != len(self._ordered_stages):
            raise ValueError(
                f"Expected {len(self._ordered_stages)} anchor sets, got {len(anchors)}"
            )
        self.num_classes = num_classes
        self.no = num_classes + 5
        self.na = len(anchors[0]) // 2
        self.nms_iou_thr = float(nms_iou_thr)
        self.score_thr = float(score_thr)
        self.max_per_img = int(max_per_img)
        self.strides = [self.in_strides[s] for s in self._ordered_stages]

        a = torch.tensor(anchors, dtype=torch.float32).view(len(self._ordered_stages), self.na, 2)
        strides_t = torch.tensor(self.strides, dtype=torch.float32).view(-1, 1, 1)
        self.register_buffer("anchors", a / strides_t)
        self.register_buffer("anchor_grid", a.view(len(self._ordered_stages), 1, self.na, 1, 1, 2))

        self.heads = nn.ModuleList(
            [nn.Conv2d(self.in_channels[s], self.no * self.na, kernel_size=1) for s in self._ordered_stages]
        )

    def forward(
        self,
        features: FeaturePyramid,
        image_size: tuple[int, int],
        targets: Any = None,
        aux_inputs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        raw_preds: list[torch.Tensor] = []
        decoded_list: list[torch.Tensor] = []

        for idx, s in enumerate(self._ordered_stages):
            p = self.heads[idx](features[s])
            b, _, ny, nx = p.shape
            p = p.view(b, self.na, self.no, ny, nx).permute(0, 1, 3, 4, 2).contiguous()
            raw_preds.append(p)

            if not self.training:
                yv, xv = torch.meshgrid(
                    torch.arange(ny, device=p.device, dtype=p.dtype),
                    torch.arange(nx, device=p.device, dtype=p.dtype),
                    indexing="ij",
                )
                grid = torch.stack((xv, yv), dim=2).view(1, 1, ny, nx, 2)
                y = p.sigmoid()
                y_xy = (y[..., 0:2] * 2.0 - 0.5 + grid) * float(self.strides[idx])
                y_wh = (y[..., 2:4] * 2.0) ** 2 * self.anchor_grid[idx].to(dtype=p.dtype)
                dec = torch.cat([y_xy, y_wh, y[..., 4:]], dim=-1)
                decoded_list.append(dec.view(b, -1, self.no))

        out: dict[str, Any] = {
            "raw_preds": raw_preds,
            "strides": self.strides,
            "anchors_px": self.anchor_grid.view(len(self.strides), self.na, 2),  # for YOLOv5DetLoss
        }
        if decoded_list:
            dec_all = torch.cat(decoded_list, dim=1)
            out["decoded"] = dec_all
            out["proposals"] = self._decode_nms(dec_all, image_size)
        return out

    @torch.no_grad()
    def _decode_nms(
        self, dec_all: torch.Tensor, image_size: tuple[int, int]
    ) -> list[dict[str, torch.Tensor]]:
        h_img, w_img = float(image_size[0]), float(image_size[1])
        proposals: list[dict[str, torch.Tensor]] = []
        for b in range(dec_all.shape[0]):
            pred = dec_all[b].float()
            obj = pred[:, 4:5]
            cls_probs = pred[:, 5:] * obj
            flat_scores = cls_probs.reshape(-1)
            if flat_scores.numel() > 1000:
                scores_k, idx_k = flat_scores.topk(1000)
            else:
                scores_k = flat_scores
                idx_k = torch.arange(flat_scores.numel(), device=pred.device)
            keep = scores_k >= self.score_thr
            if not keep.any():
                proposals.append(
                    {
                        "boxes": torch.zeros((0, 4), device=pred.device, dtype=torch.float32),
                        "scores": torch.zeros((0,), device=pred.device, dtype=torch.float32),
                        "labels": torch.zeros((0,), device=pred.device, dtype=torch.long),
                    }
                )
                continue
            scores_k = scores_k[keep]
            idx_k = idx_k[keep]
            box_idx = torch.div(idx_k, self.num_classes, rounding_mode="floor")
            labels = idx_k % self.num_classes
            xywh = pred[box_idx, :4]
            x1 = (xywh[:, 0] - 0.5 * xywh[:, 2]).clamp(0.0, w_img)
            y1 = (xywh[:, 1] - 0.5 * xywh[:, 3]).clamp(0.0, h_img)
            x2 = (xywh[:, 0] + 0.5 * xywh[:, 2]).clamp(0.0, w_img)
            y2 = (xywh[:, 1] + 0.5 * xywh[:, 3]).clamp(0.0, h_img)
            boxes = torch.stack([x1, y1, x2, y2], dim=-1)
            keep_nms = batched_nms(boxes, scores_k, labels, self.nms_iou_thr)[: self.max_per_img]
            proposals.append(
                {
                    "boxes": boxes[keep_nms],
                    "scores": scores_k[keep_nms],
                    "labels": labels[keep_nms],
                }
            )
        return proposals
