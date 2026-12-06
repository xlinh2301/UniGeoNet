"""TOOD Task-Aligned One-Stage Object Detection head (UniPercepNet-S Eqs. 9-20)."""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import batched_nms, deform_conv2d

from core.registry import HEADS
from core.types import FeaturePyramid

from .base import BaseTaskHead


def _make_anchors(
    feat_hw: tuple[int, int],
    stride: int,
    scales: Sequence[float],
    ratios: Sequence[float],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    h, w = feat_hw
    base_sizes = torch.tensor(scales, device=device, dtype=dtype) * stride
    ratios_t = torch.tensor(ratios, device=device, dtype=dtype)
    w_ratios = torch.sqrt(ratios_t)
    h_ratios = 1.0 / w_ratios

    ws = (base_sizes[:, None] * w_ratios[None, :]).reshape(-1)
    hs = (base_sizes[:, None] * h_ratios[None, :]).reshape(-1)
    base_anchors = torch.stack([-0.5 * ws, -0.5 * hs, 0.5 * ws, 0.5 * hs], dim=1)

    shift_x = (torch.arange(w, device=device, dtype=dtype) + 0.5) * stride
    shift_y = (torch.arange(h, device=device, dtype=dtype) + 0.5) * stride
    sy, sx = torch.meshgrid(shift_y, shift_x, indexing="ij")
    shifts = torch.stack([sx.reshape(-1), sy.reshape(-1), sx.reshape(-1), sy.reshape(-1)], dim=1)
    return (shifts[:, None, :] + base_anchors[None, :, :]).reshape(-1, 4)


def _decode_boxes(
    anchors: torch.Tensor,
    deltas: torch.Tensor,
    image_size: tuple[int, int],
    means: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    stds: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
) -> torch.Tensor:
    px = 0.5 * (anchors[:, 0] + anchors[:, 2])
    py = 0.5 * (anchors[:, 1] + anchors[:, 3])
    pw = (anchors[:, 2] - anchors[:, 0]).clamp(min=1e-4)
    ph = (anchors[:, 3] - anchors[:, 1]).clamp(min=1e-4)

    dx = deltas[:, 0] * stds[0] + means[0]
    dy = deltas[:, 1] * stds[1] + means[1]
    dw = (deltas[:, 2] * stds[2] + means[2]).clamp(min=-4.0, max=4.0)
    dh = (deltas[:, 3] * stds[3] + means[3]).clamp(min=-4.0, max=4.0)

    gx = px + pw * dx
    gy = py + ph * dy
    gw = pw * torch.exp(dw)
    gh = ph * torch.exp(dh)

    h_img, w_img = image_size
    x1 = (gx - 0.5 * gw).clamp(min=0.0, max=float(w_img))
    y1 = (gy - 0.5 * gh).clamp(min=0.0, max=float(h_img))
    x2 = (gx + 0.5 * gw).clamp(min=0.0, max=float(w_img))
    y2 = (gy + 0.5 * gh).clamp(min=0.0, max=float(h_img))
    return torch.stack([x1, y1, x2, y2], dim=-1)


@HEADS.register("TOODDetHead")
class TOODDetHead(BaseTaskHead):
    """Task-aligned one-stage detector head using interactive convs and deform-conv alignment."""

    def __init__(
        self,
        task_name: str,
        in_channels: dict[str, int],
        in_strides: dict[str, int],
        in_stages: Sequence[str] = ("s32",),
        num_classes: int = 8,
        feat_channels: int = 256,
        stacked_convs: int = 6,
        anchor_scales: Sequence[float] = (1.0, 2.0, 4.0, 8.0, 16.0),
        anchor_ratios: Sequence[float] = (1.0,),
        nms_iou_thr: float = 0.6,
        score_thr: float = 0.05,
        nms_pre: int = 1000,
        max_per_img: int = 100,
    ) -> None:
        super().__init__(task_name, in_channels, in_strides, in_stages=in_stages)
        self.num_classes = num_classes
        self.feat_channels = feat_channels
        self.stacked_convs = stacked_convs
        self.anchor_scales = tuple(anchor_scales)
        self.anchor_ratios = tuple(anchor_ratios)
        self.num_anchors = len(self.anchor_scales) * len(self.anchor_ratios)
        self.nms_iou_thr = nms_iou_thr
        self.score_thr = score_thr
        self.nms_pre = nms_pre
        self.max_per_img = max_per_img

        self._ordered_stages = tuple(sorted(self.in_stages, key=lambda s: self.in_strides[s]))
        first_ch = self.in_channels[self._ordered_stages[0]]
        if len({self.in_channels[s] for s in self._ordered_stages}) != 1:
            self.input_projs = nn.ModuleDict(
                {
                    s: nn.Conv2d(self.in_channels[s], feat_channels, kernel_size=1, bias=False)
                    for s in self._ordered_stages
                }
            )
            stem_in = feat_channels
        else:
            self.input_projs = None
            stem_in = first_ch

        self.inter_convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(
                        stem_in if i == 0 else feat_channels,
                        feat_channels,
                        kernel_size=3,
                        padding=1,
                        bias=False,
                    ),
                    nn.GroupNorm(32, feat_channels),
                    nn.ReLU(inplace=True),
                )
                for i in range(stacked_convs)
            ]
        )

        concat_ch = feat_channels * stacked_convs
        red_ch = max(1, concat_ch // 8)
        self.cls_decomp = nn.Sequential(
            nn.Conv2d(concat_ch, red_ch, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(red_ch, stacked_convs, kernel_size=1),
            nn.Sigmoid(),
        )
        self.reg_decomp = nn.Sequential(
            nn.Conv2d(concat_ch, red_ch, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(red_ch, stacked_convs, kernel_size=1),
            nn.Sigmoid(),
        )

        self.cls_conv1 = nn.Conv2d(concat_ch, feat_channels, kernel_size=1)
        self.cls_conv2 = nn.Conv2d(feat_channels, self.num_anchors * num_classes, kernel_size=3, padding=1)
        self.reg_conv1 = nn.Conv2d(concat_ch, feat_channels, kernel_size=1)
        self.reg_conv2 = nn.Conv2d(feat_channels, self.num_anchors * 4, kernel_size=3, padding=1)

        self.prob_map_conv = nn.Conv2d(concat_ch, self.num_anchors, kernel_size=1)
        self.offset_map_conv = nn.Conv2d(concat_ch, 2 * 3 * 3, kernel_size=3, padding=1)
        self.reg_align_weight = nn.Parameter(
            torch.eye(self.num_anchors * 4).view(self.num_anchors * 4, self.num_anchors * 4, 1, 1).repeat(1, 1, 3, 3) / 9.0
        )
        self.reg_align_bias = nn.Parameter(torch.zeros(self.num_anchors * 4))
        self._init_weights()

    def _init_weights(self) -> None:
        prior_bias = -math.log((1.0 - 0.01) / 0.01)
        nn.init.normal_(self.cls_conv2.weight, std=0.01)
        nn.init.constant_(self.cls_conv2.bias, prior_bias)
        nn.init.normal_(self.reg_conv2.weight, std=0.01)
        nn.init.constant_(self.reg_conv2.bias, 0.0)
        nn.init.normal_(self.prob_map_conv.weight, std=0.01)
        nn.init.constant_(self.prob_map_conv.bias, 0.0)
        nn.init.constant_(self.offset_map_conv.weight, 0.0)
        nn.init.constant_(self.offset_map_conv.bias, 0.0)

    def _forward_single(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inter_feats: list[torch.Tensor] = []
        cur = feat
        for conv in self.inter_convs:
            cur = conv(cur)
            inter_feats.append(cur)

        concat_feat = torch.cat(inter_feats, dim=1)
        gap = concat_feat.mean(dim=(-2, -1), keepdim=True)
        w_cls = self.cls_decomp(gap)  # (B, stacked_convs, 1, 1)
        w_reg = self.reg_decomp(gap)

        cls_feat = torch.cat([w_cls[:, i : i + 1] * f for i, f in enumerate(inter_feats)], dim=1)
        reg_feat = torch.cat([w_reg[:, i : i + 1] * f for i, f in enumerate(inter_feats)], dim=1)

        cls_probs = torch.sigmoid(self.cls_conv2(F.relu(self.cls_conv1(cls_feat))))
        prob_map = torch.sigmoid(self.prob_map_conv(concat_feat))
        b, _, h, w = cls_probs.shape
        cls_aligned = (
            cls_probs.view(b, self.num_anchors, self.num_classes, h, w) * prob_map.unsqueeze(2)
        ).view(b, self.num_anchors * self.num_classes, h, w)

        bbox_raw = self.reg_conv2(F.relu(self.reg_conv1(reg_feat)))
        offsets = self.offset_map_conv(concat_feat)
        bbox_aligned = deform_conv2d(
            bbox_raw,
            offsets,
            self.reg_align_weight,
            self.reg_align_bias,
            padding=1,
        )
        return cls_aligned, bbox_aligned

    @torch.no_grad()
    def _decode_proposals(
        self,
        cls_preds: list[torch.Tensor],
        bbox_preds: list[torch.Tensor],
        anchors_per_lvl: list[torch.Tensor],
        image_size: tuple[int, int],
    ) -> list[dict[str, torch.Tensor]]:
        batch_size = cls_preds[0].shape[0]
        device = cls_preds[0].device
        proposals: list[dict[str, torch.Tensor]] = []
        for b in range(batch_size):
            all_boxes: list[torch.Tensor] = []
            all_scores: list[torch.Tensor] = []
            all_labels: list[torch.Tensor] = []
            best_fallback: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

            for cls_map, box_map, anc in zip(cls_preds, bbox_preds, anchors_per_lvl):
                _, _, h, w = cls_map.shape
                c_flat = (
                    cls_map[b]
                    .view(self.num_anchors, self.num_classes, h, w)
                    .permute(2, 3, 0, 1)
                    .reshape(-1, self.num_classes)
                    .float()
                )
                b_flat = (
                    box_map[b]
                    .view(self.num_anchors, 4, h, w)
                    .permute(2, 3, 0, 1)
                    .reshape(-1, 4)
                    .float()
                )
                anc_f = anc.float()
                flat_scores = c_flat.reshape(-1)
                if flat_scores.numel() == 0:
                    continue

                if self.nms_pre > 0 and flat_scores.numel() > self.nms_pre:
                    topk_scores, topk_idx = flat_scores.topk(self.nms_pre)
                else:
                    topk_scores = flat_scores
                    topk_idx = torch.arange(flat_scores.numel(), device=device)

                anc_idx = torch.div(topk_idx, self.num_classes, rounding_mode="floor")
                lbl_idx = topk_idx % self.num_classes

                if self.training and best_fallback is None:
                    top1 = topk_scores.argmax().unsqueeze(0)
                    best_fallback = (
                        _decode_boxes(anc_f[anc_idx[top1]], b_flat[anc_idx[top1]], image_size),
                        topk_scores[top1],
                        lbl_idx[top1],
                    )

                keep = topk_scores >= self.score_thr
                if not keep.any():
                    continue
                keep_anc = anc_idx[keep]
                dec = _decode_boxes(anc_f[keep_anc], b_flat[keep_anc], image_size)
                all_boxes.append(dec)
                all_scores.append(topk_scores[keep])
                all_labels.append(lbl_idx[keep])

            if not all_boxes:
                if self.training and best_fallback is not None:
                    proposals.append(
                        {
                            "boxes": best_fallback[0],
                            "scores": best_fallback[1],
                            "labels": best_fallback[2],
                        }
                    )
                else:
                    proposals.append(
                        {
                            "boxes": torch.zeros((0, 4), device=device, dtype=torch.float32),
                            "scores": torch.zeros((0,), device=device, dtype=torch.float32),
                            "labels": torch.zeros((0,), device=device, dtype=torch.long),
                        }
                    )
                continue

            boxes_b = torch.cat(all_boxes, dim=0)
            scores_b = torch.cat(all_scores, dim=0)
            labels_b = torch.cat(all_labels, dim=0)
            keep_nms = batched_nms(boxes_b, scores_b, labels_b, self.nms_iou_thr)[: self.max_per_img]
            proposals.append(
                {
                    "boxes": boxes_b[keep_nms],
                    "scores": scores_b[keep_nms],
                    "labels": labels_b[keep_nms],
                }
            )
        return proposals

    def forward(
        self,
        features: FeaturePyramid,
        image_size: tuple[int, int],
        targets: Any = None,
        aux_inputs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        cls_preds: list[torch.Tensor] = []
        bbox_preds: list[torch.Tensor] = []
        anchors_per_lvl: list[torch.Tensor] = []
        strides: list[int] = []

        for stage in self._ordered_stages:
            x = features[stage]
            if self.input_projs is not None:
                x = self.input_projs[stage](x)
            c, b = self._forward_single(x)
            cls_preds.append(c)
            bbox_preds.append(b)
            stride = self.in_strides[stage]
            strides.append(stride)
            anchors_per_lvl.append(
                _make_anchors(
                    (int(c.shape[-2]), int(c.shape[-1])),
                    stride=stride,
                    scales=self.anchor_scales,
                    ratios=self.anchor_ratios,
                    device=c.device,
                    dtype=c.dtype,
                )
            )

        proposals = self._decode_proposals(cls_preds, bbox_preds, anchors_per_lvl, image_size)
        return {
            "cls_probs": cls_preds,
            "bbox_deltas": bbox_preds,
            "anchors": anchors_per_lvl,
            "strides": strides,
            "proposals": proposals,
        }
