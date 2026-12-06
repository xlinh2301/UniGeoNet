"""RoIAlign + Spatial Attention Module (SAM) instance mask head (UniPercepNet-S & -L)."""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn
from torchvision.ops import roi_align

from core.registry import HEADS
from core.types import FeaturePyramid
from models.layers import SpatialAttention

from .base import BaseTaskHead


@HEADS.register("RoISAMMaskHead")
class RoISAMMaskHead(BaseTaskHead):
    """Extracts 14x14 RoI features across 1 or more strides, applies SAM, and predicts 28x28 masks."""

    def __init__(
        self,
        task_name: str,
        in_channels: dict[str, int],
        in_strides: dict[str, int],
        in_stages: Sequence[str] = ("s32",),
        num_classes: int = 8,
        roi_size: int = 14,
        conv_out_channels: int = 256,
        num_convs: int = 4,
        sam_on: bool = True,
        det_task_name: str = "det",
        max_rois_per_img: int = 32,
    ) -> None:
        super().__init__(task_name, in_channels, in_strides, in_stages=in_stages)
        self.num_classes = num_classes
        self.roi_size = roi_size
        self.det_task_name = det_task_name
        self.max_rois_per_img = max_rois_per_img
        self._ordered_stages = tuple(sorted(self.in_stages, key=lambda s: self.in_strides[s]))

        first_ch = self.in_channels[self._ordered_stages[0]]
        if len({self.in_channels[s] for s in self._ordered_stages}) != 1:
            self.stage_projs = nn.ModuleDict(
                {
                    s: nn.Conv2d(self.in_channels[s], conv_out_channels, kernel_size=1, bias=False)
                    for s in self._ordered_stages
                }
            )
            roi_in_ch = conv_out_channels
        else:
            self.stage_projs = None
            roi_in_ch = first_ch

        convs: list[nn.Module] = []
        for idx in range(num_convs):
            in_c = roi_in_ch if idx == 0 else conv_out_channels
            convs.extend(
                [
                    nn.Conv2d(in_c, conv_out_channels, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(conv_out_channels),
                    nn.ReLU(inplace=True),
                ]
            )
        self.convs = nn.Sequential(*convs)
        self.sam = SpatialAttention(kernel_size=7) if sam_on else None
        self.refine_conv = nn.Sequential(
            nn.Conv2d(conv_out_channels, conv_out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(conv_out_channels),
            nn.ReLU(inplace=True),
        )
        self.upsample = nn.ConvTranspose2d(
            conv_out_channels, conv_out_channels, kernel_size=2, stride=2
        )
        self.upsample_act = nn.ReLU(inplace=True)
        self.predictor = nn.Conv2d(conv_out_channels, num_classes, kernel_size=1)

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
            # Never leak GT boxes at evaluation time even when targets are passed for val loss.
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
            # Dummy 1-box fallback to keep training graph well-typed on empty batches.
            h, w = image_size
            rois = torch.tensor([[0.0, 0.0, 0.0, float(w), float(h)]], device=device, dtype=torch.float32)
            b_idx = torch.tensor([0], device=device, dtype=torch.long)
            lbls = torch.tensor([0], device=device, dtype=torch.long)
            scrs = torch.tensor([0.0], device=device, dtype=torch.float32)
            return rois, b_idx, lbls, scrs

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
        first_feat = features[self._ordered_stages[0]]
        batch_size = int(first_feat.shape[0])
        rois, roi_batch_idx, roi_labels, roi_scores = self._collect_rois(
            batch_size, image_size, first_feat.device, targets, aux_inputs
        )

        if rois.shape[0] == 0:
            mask_dim = self.roi_size * 2
            return {
                "mask_logits": first_feat.new_zeros((0, self.num_classes, mask_dim, mask_dim)),
                "roi_boxes": rois[:, 1:],
                "roi_batch_idx": roi_batch_idx,
                "roi_labels": roi_labels,
                "roi_scores": roi_scores,
            }

        roi_feats = []
        for s in self._ordered_stages:
            f = features[s]
            if self.stage_projs is not None:
                f = self.stage_projs[s](f)
            aligned = roi_align(
                f,
                rois.to(dtype=f.dtype),
                output_size=(self.roi_size, self.roi_size),
                spatial_scale=1.0 / float(self.in_strides[s]),
                aligned=True,
            )
            roi_feats.append(aligned)

        fused = sum(roi_feats) / len(roi_feats)
        x = self.convs(fused)
        if self.sam is not None:
            x = self.sam(x)
        x = self.refine_conv(x)
        x = self.upsample_act(self.upsample(x))
        mask_logits = self.predictor(x)

        return {
            "mask_logits": mask_logits,
            "roi_boxes": rois[:, 1:],
            "roi_batch_idx": roi_batch_idx,
            "roi_labels": roi_labels,
            "roi_scores": roi_scores,
        }
