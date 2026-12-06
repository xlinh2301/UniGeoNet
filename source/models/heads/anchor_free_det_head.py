"""Lightweight Anchor-Free Decoupled Detection Head (YOLOv8-style with DFL)."""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import batched_nms

from core.registry import HEADS
from core.types import FeaturePyramid

from .base import BaseTaskHead


class _ConvBNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=k // 2, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


@HEADS.register("AnchorFreeDetHead")
class AnchorFreeDetHead(BaseTaskHead):
    """Decoupled anchor-free detection head with Distribution Focal Loss (DFL) bins."""

    def __init__(
        self,
        task_name: str,
        in_channels: dict[str, int],
        in_strides: dict[str, int],
        in_stages: Sequence[str] = ("det_s8", "det_s16", "det_s32"),
        num_classes: int = 1,
        reg_max: int = 16,
        stem_channels: int = 64,
        nms_iou_thr: float = 0.5,
        score_thr: float = 0.05,
        max_per_img: int = 100,
    ) -> None:
        super().__init__(task_name, in_channels, in_strides, in_stages=in_stages)
        self._ordered_stages = tuple(sorted(self.in_stages, key=lambda s: self.in_strides[s]))
        self.num_classes = int(num_classes)
        self.reg_max = int(reg_max)
        self.strides = [int(self.in_strides[s]) for s in self._ordered_stages]
        self.nms_iou_thr = float(nms_iou_thr)
        self.score_thr = float(score_thr)
        self.max_per_img = int(max_per_img)

        c_reg = max(stem_channels, 4 * self.reg_max)
        c_cls = max(stem_channels, self.num_classes)

        self.reg_branches = nn.ModuleList([
            nn.Sequential(
                _ConvBNAct(self.in_channels[s], c_reg, 3),
                _ConvBNAct(c_reg, c_reg, 3),
                nn.Conv2d(c_reg, 4 * self.reg_max, 1),
            )
            for s in self._ordered_stages
        ])
        self.cls_branches = nn.ModuleList([
            nn.Sequential(
                _ConvBNAct(self.in_channels[s], c_cls, 3),
                _ConvBNAct(c_cls, c_cls, 3),
                nn.Conv2d(c_cls, self.num_classes, 1),
            )
            for s in self._ordered_stages
        ])
        self.register_buffer("dfl_proj", torch.arange(self.reg_max, dtype=torch.float32), persistent=False)
        self._init_cls_bias()

    def _init_cls_bias(self) -> None:
        # Prior prob ~0.01 for focal/BCE stability at step 0
        bias_val = -math.log((1.0 - 0.01) / 0.01)
        for branch in self.cls_branches:
            nn.init.constant_(branch[-1].bias, bias_val)

    def _make_grid_points(
        self, feats: list[torch.Tensor], device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        anchor_pts, stride_vals = [], []
        for feat, stride in zip(feats, self.strides):
            _, _, h, w = feat.shape
            sx = torch.arange(w, device=device, dtype=dtype) + 0.5
            sy = torch.arange(h, device=device, dtype=dtype) + 0.5
            gy, gx = torch.meshgrid(sy, sx, indexing="ij")
            pts = torch.stack((gx, gy), dim=-1).reshape(-1, 2) * float(stride)
            anchor_pts.append(pts)
            stride_vals.append(torch.full((h * w, 1), float(stride), device=device, dtype=dtype))
        return torch.cat(anchor_pts, dim=0), torch.cat(stride_vals, dim=0)

    def _dist2bbox(self, dist: torch.Tensor, anchor_pts: torch.Tensor, stride_vals: torch.Tensor) -> torch.Tensor:
        # dist: (B, N, 4) in stride units (l, t, r, b)
        lt = dist[..., :2] * stride_vals.unsqueeze(0)
        rb = dist[..., 2:] * stride_vals.unsqueeze(0)
        x1y1 = anchor_pts.unsqueeze(0) - lt
        x2y2 = anchor_pts.unsqueeze(0) + rb
        return torch.cat((x1y1, x2y2), dim=-1)

    def forward(
        self,
        features: FeaturePyramid,
        image_size: tuple[int, int],
        targets: Any = None,
        aux_inputs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        feats = [features[s] for s in self._ordered_stages]
        b = feats[0].shape[0]
        reg_list, cls_list = [], []
        for idx, feat in enumerate(feats):
            r = self.reg_branches[idx](feat).flatten(2).transpose(1, 2)  # (B, HW, 4*reg_max)
            c = self.cls_branches[idx](feat).flatten(2).transpose(1, 2)  # (B, HW, C)
            reg_list.append(r)
            cls_list.append(c)

        reg_preds = torch.cat(reg_list, dim=1)  # (B, N, 4*reg_max)
        cls_logits = torch.cat(cls_list, dim=1)  # (B, N, C)
        anchor_pts, stride_vals = self._make_grid_points(feats, feats[0].device, torch.float32)

        # Decode DFL distribution -> ltrb distances in stride units
        dfl = reg_preds.float().view(b, -1, 4, self.reg_max)
        prob = F.softmax(dfl, dim=-1)
        dist = (prob * self.dfl_proj.to(device=dfl.device, dtype=dfl.dtype)).sum(dim=-1)
        pred_boxes = self._dist2bbox(dist, anchor_pts, stride_vals)

        out: dict[str, Any] = {
            "reg_preds": reg_preds,
            "cls_logits": cls_logits,
            "pred_boxes": pred_boxes,
            "feat_shapes": tuple((int(f.shape[-2]), int(f.shape[-1])) for f in feats),
            "strides": tuple(self.strides),
            "reg_max": self.reg_max,
        }
        if not self.training:
            out["proposals"] = self._decode_nms(pred_boxes, cls_logits.sigmoid(), image_size)
        return out

    @torch.no_grad()
    def _decode_nms(
        self,
        pred_boxes: torch.Tensor,
        cls_scores: torch.Tensor,
        image_size: tuple[int, int],
    ) -> list[dict[str, torch.Tensor]]:
        h_img, w_img = float(image_size[0]), float(image_size[1])
        proposals: list[dict[str, torch.Tensor]] = []
        for b in range(pred_boxes.shape[0]):
            boxes_b = pred_boxes[b].float()
            scores_b = cls_scores[b].float()  # (N, C)
            flat_scores = scores_b.reshape(-1)
            if flat_scores.numel() > 1000:
                scores_k, idx_k = flat_scores.topk(1000)
            else:
                scores_k = flat_scores
                idx_k = torch.arange(flat_scores.numel(), device=scores_b.device)
            keep = scores_k >= self.score_thr
            if not keep.any():
                proposals.append({
                    "boxes": torch.zeros((0, 4), device=scores_b.device, dtype=torch.float32),
                    "scores": torch.zeros((0,), device=scores_b.device, dtype=torch.float32),
                    "labels": torch.zeros((0,), device=scores_b.device, dtype=torch.long),
                })
                continue
            scores_k = scores_k[keep]
            idx_k = idx_k[keep]
            box_idx = torch.div(idx_k, self.num_classes, rounding_mode="floor")
            labels = idx_k % self.num_classes
            boxes = boxes_b[box_idx].clone()
            boxes[:, 0::2] = boxes[:, 0::2].clamp(0.0, w_img)
            boxes[:, 1::2] = boxes[:, 1::2].clamp(0.0, h_img)
            keep_nms = batched_nms(boxes, scores_k, labels, self.nms_iou_thr)[: self.max_per_img]
            proposals.append({
                "boxes": boxes[keep_nms],
                "scores": scores_k[keep_nms],
                "labels": labels[keep_nms],
            })
        return proposals
