"""Lightweight prototype-based instance segmentation head (F1: real-time 4-task)."""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align

from core.registry import HEADS
from core.types import FeaturePyramid

from .base import BaseTaskHead


@HEADS.register("PrototypeInsSegHead")
class PrototypeInsSegHead(BaseTaskHead):
    """YOLACT-style global spatial prototypes + lightweight per-RoI mask coefficients."""

    def __init__(
        self,
        task_name: str,
        in_channels: dict[str, int],
        in_strides: dict[str, int],
        proto_stage: str = "img_s4",
        coeff_stages: Sequence[str] = ("det_s8", "det_s16"),
        num_classes: int = 8,
        num_protos: int = 16,
        proto_channels: int = 64,
        coeff_channels: int = 128,
        mask_size: int = 28,
        det_task_name: str = "det",
        max_rois_per_img: int = 32,
        detach_proto_backbone: bool = False,
    ) -> None:
        all_stages = tuple(dict.fromkeys([proto_stage, *coeff_stages]))
        super().__init__(task_name, in_channels, in_strides, in_stages=all_stages)
        self.proto_stage = proto_stage
        self.coeff_stages = tuple(sorted(coeff_stages, key=lambda s: self.in_strides[s]))
        self.num_classes = int(num_classes)
        self.num_protos = int(num_protos)
        self.mask_size = int(mask_size)
        self.det_task_name = det_task_name
        self.max_rois_per_img = int(max_rois_per_img)
        self.detach_proto_backbone = bool(detach_proto_backbone)

        self.proto_net = nn.Sequential(
            nn.Conv2d(self.in_channels[proto_stage], proto_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(proto_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(proto_channels, proto_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(proto_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(proto_channels, self.num_protos, kernel_size=1),
        )

        self.coeff_projs = nn.ModuleDict(
            {
                s: nn.Conv2d(self.in_channels[s], coeff_channels, kernel_size=1, bias=False)
                for s in self.coeff_stages
            }
        )
        self.coeff_head = nn.Sequential(
            nn.Conv2d(coeff_channels, coeff_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(coeff_channels),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(coeff_channels, self.num_classes * self.num_protos),
        )

    def _collect_rois(
        self,
        batch_size: int,
        image_size: tuple[int, int],
        device: torch.device,
        targets: Any,
        aux_inputs: dict[str, Any] | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        roi_list: list[torch.Tensor] = []
        batch_idx_list: list[torch.Tensor] = []
        label_list: list[torch.Tensor] = []
        score_list: list[torch.Tensor] = []

        det_preds = (aux_inputs or {}).get(self.det_task_name, {})
        proposals = det_preds.get("proposals") if isinstance(det_preds, dict) else None

        for b in range(batch_size):
            boxes_b = None
            labels_b = None
            scores_b = None
            if self.training and isinstance(targets, list) and b < len(targets) and isinstance(targets[b], dict):
                gt_boxes = targets[b].get("boxes")
                gt_labels = targets[b].get("labels")
                if gt_boxes is not None and len(gt_boxes) > 0:
                    boxes_b = gt_boxes[: self.max_rois_per_img].to(device=device, dtype=torch.float32)
                    labels_b = (
                        gt_labels[: self.max_rois_per_img].to(device=device, dtype=torch.long)
                        if gt_labels is not None
                        else torch.zeros((boxes_b.shape[0],), device=device, dtype=torch.long)
                    )
                    scores_b = torch.ones((boxes_b.shape[0],), device=device, dtype=torch.float32)

            if boxes_b is None and proposals is not None and b < len(proposals):
                p_boxes = proposals[b].get("boxes")
                p_labels = proposals[b].get("labels")
                p_scores = proposals[b].get("scores")
                if p_boxes is not None and len(p_boxes) > 0:
                    boxes_b = p_boxes[: self.max_rois_per_img].to(device=device, dtype=torch.float32)
                    labels_b = (
                        p_labels[: self.max_rois_per_img].to(device=device, dtype=torch.long)
                        if p_labels is not None
                        else torch.zeros((boxes_b.shape[0],), device=device, dtype=torch.long)
                    )
                    scores_b = (
                        p_scores[: self.max_rois_per_img].to(device=device, dtype=torch.float32)
                        if p_scores is not None
                        else torch.ones((boxes_b.shape[0],), device=device, dtype=torch.float32)
                    )

            if boxes_b is None:
                continue

            b_idx = torch.full((boxes_b.shape[0], 1), float(b), device=device, dtype=torch.float32)
            roi_list.append(torch.cat([b_idx, boxes_b], dim=1))
            batch_idx_list.append(torch.full((boxes_b.shape[0],), b, device=device, dtype=torch.long))
            label_list.append(labels_b)
            score_list.append(scores_b)

        if not roi_list:
            if not self.training:
                return (
                    torch.zeros((0, 5), device=device, dtype=torch.float32),
                    torch.zeros((0,), device=device, dtype=torch.long),
                    torch.zeros((0,), device=device, dtype=torch.long),
                    torch.zeros((0,), device=device, dtype=torch.float32),
                )
            h, w = image_size
            return (
                torch.tensor([[0.0, 0.0, 0.0, float(w), float(h)]], device=device, dtype=torch.float32),
                torch.tensor([0], device=device, dtype=torch.long),
                torch.tensor([0], device=device, dtype=torch.long),
                torch.tensor([0.0], device=device, dtype=torch.float32),
            )

        return (
            torch.cat(roi_list, dim=0),
            torch.cat(batch_idx_list, dim=0),
            torch.cat(label_list, dim=0),
            torch.cat(score_list, dim=0),
        )

    def forward(
        self,
        features: FeaturePyramid,
        image_size: tuple[int, int],
        targets: Any = None,
        aux_inputs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        proto_in = features[self.proto_stage]
        if self.detach_proto_backbone:
            proto_in = proto_in.detach()
        batch_size = int(proto_in.shape[0])
        rois, roi_batch_idx, roi_labels, roi_scores = self._collect_rois(
            batch_size, image_size, proto_in.device, targets, aux_inputs
        )

        if rois.shape[0] == 0:
            return {
                "mask_logits": proto_in.new_zeros((0, self.num_classes, self.mask_size, self.mask_size)),
                "roi_boxes": rois[:, 1:],
                "roi_batch_idx": roi_batch_idx,
                "roi_labels": roi_labels,
                "roi_scores": roi_scores,
            }

        protos = self.proto_net(proto_in)
        proto_rois = roi_align(
            protos,
            rois.to(dtype=protos.dtype),
            output_size=(self.mask_size, self.mask_size),
            spatial_scale=1.0 / float(self.in_strides[self.proto_stage]),
            aligned=True,
        )

        coeff_rois = []
        for s in self.coeff_stages:
            f = self.coeff_projs[s](features[s])
            coeff_rois.append(
                roi_align(
                    f,
                    rois.to(dtype=f.dtype),
                    output_size=(4, 4),
                    spatial_scale=1.0 / float(self.in_strides[s]),
                    aligned=True,
                )
            )
        coeff_feat = sum(coeff_rois) / len(coeff_rois)
        coeffs = self.coeff_head(coeff_feat).view(-1, self.num_classes, self.num_protos)
        mask_logits = torch.einsum("nck,nkhw->nchw", coeffs, proto_rois)

        return {
            "mask_logits": mask_logits,
            "roi_boxes": rois[:, 1:],
            "roi_batch_idx": roi_batch_idx,
            "roi_labels": roi_labels,
            "roi_scores": roi_scores,
        }
