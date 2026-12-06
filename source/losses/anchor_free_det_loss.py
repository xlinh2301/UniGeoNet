"""Task-Aligned Assigner + BCE + CIoU + DFL loss for AnchorFreeDetHead (YOLOv8-style)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torchvision.ops import box_iou, complete_box_iou_loss

from core.registry import LOSSES

from .base import BaseTaskLoss


@LOSSES.register("AnchorFreeDetLoss")
class AnchorFreeDetLoss(BaseTaskLoss):
    """YOLOv8-style Task-Aligned Assigner (TAL) with BCE cls, CIoU box, and DFL losses."""

    def __init__(
        self,
        cls_weight: float = 0.5,
        box_weight: float = 7.5,
        dfl_weight: float = 1.5,
        tal_topk: int = 10,
        tal_alpha: float = 0.5,
        tal_beta: float = 6.0,
    ) -> None:
        super().__init__()
        self.cls_weight = float(cls_weight)
        self.box_weight = float(box_weight)
        self.dfl_weight = float(dfl_weight)
        self.tal_topk = int(tal_topk)
        self.tal_alpha = float(tal_alpha)
        self.tal_beta = float(tal_beta)

    @torch.no_grad()
    def _assign_tal(
        self,
        pred_scores: torch.Tensor,  # (B, N, C)
        pred_boxes: torch.Tensor,   # (B, N, 4) xyxy
        anchor_pts: torch.Tensor,   # (N, 2)
        gt_boxes: torch.Tensor,     # (M, 4)
        gt_labels: torch.Tensor,    # (M,)
        b_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (fg_mask (N,), target_boxes (N,4), target_scores (N,C)) for one image."""
        n_anchors = anchor_pts.shape[0]
        num_classes = pred_scores.shape[-1]
        dev = pred_scores.device
        if gt_boxes.numel() == 0:
            return (
                torch.zeros((n_anchors,), device=dev, dtype=torch.bool),
                torch.zeros((n_anchors, 4), device=dev, dtype=torch.float32),
                torch.zeros((n_anchors, num_classes), device=dev, dtype=torch.float32),
            )

        m = gt_boxes.shape[0]
        # 1. Anchor points inside GT boxes
        px, py = anchor_pts[:, 0:1], anchor_pts[:, 1:2]  # (N, 1)
        in_box = (
            (px >= gt_boxes[:, 0].unsqueeze(0))
            & (px <= gt_boxes[:, 2].unsqueeze(0))
            & (py >= gt_boxes[:, 1].unsqueeze(0))
            & (py <= gt_boxes[:, 3].unsqueeze(0))
        )  # (N, M)

        # 2. Alignment metric: s^alpha * iou^beta
        ious = box_iou(pred_boxes[b_idx], gt_boxes).clamp(min=0.0)  # (N, M)
        cls_s = pred_scores[b_idx][:, gt_labels.long()].clamp(min=1e-6)  # (N, M)
        align = (cls_s ** self.tal_alpha) * (ious ** self.tal_beta) * in_box.float()

        # 3. Top-k candidates per GT
        k = min(self.tal_topk, n_anchors)
        topk_vals, topk_idx = torch.topk(align, k=k, dim=0)  # (k, M)
        cand_mask = torch.zeros_like(in_box)
        cand_mask.scatter_(0, topk_idx, topk_vals > 0)
        cand_mask &= in_box

        # Resolve multi-GT conflicts by highest IoU
        pos_mask = cand_mask.any(dim=1)  # (N,)
        masked_ious = torch.where(cand_mask, ious, torch.full_like(ious, -1.0))
        best_iou, best_gt = masked_ious.max(dim=1)  # (N,)

        target_boxes = gt_boxes[best_gt]
        target_scores = torch.zeros((n_anchors, num_classes), device=dev, dtype=torch.float32)
        if pos_mask.any():
            # Soft target weighted by normalized alignment
            max_align_per_gt = align.masked_fill(~cand_mask, 0.0).max(dim=0).values.clamp_min(1e-6)
            max_iou_per_gt = ious.masked_fill(~cand_mask, 0.0).max(dim=0).values.clamp_min(1e-6)
            norm_align = align[pos_mask, best_gt[pos_mask]] * max_iou_per_gt[best_gt[pos_mask]] / max_align_per_gt[best_gt[pos_mask]]
            target_scores[pos_mask, gt_labels[best_gt[pos_mask]].long()] = norm_align.clamp(0.0, 1.0)

        return pos_mask, target_boxes, target_scores

    def _dfl_loss(self, pred_dist: torch.Tensor, target_ltrb: torch.Tensor, reg_max: int) -> torch.Tensor:
        # pred_dist: (P, 4, reg_max), target_ltrb: (P, 4) in [0, reg_max - 1 - eps]
        t = target_ltrb.clamp(0.0, float(reg_max - 1) - 1e-4)
        tl = t.long()
        tr = tl + 1
        wl = tr.float() - t
        wr = 1.0 - wl
        pred_flat = pred_dist.view(-1, reg_max)
        loss_l = F.cross_entropy(pred_flat, tl.view(-1), reduction="none") * wl.view(-1)
        loss_r = F.cross_entropy(pred_flat, tr.view(-1), reduction="none") * wr.view(-1)
        return (loss_l + loss_r).view(-1, 4).mean(dim=-1)

    def _make_grid_points(
        self,
        feat_shapes: list[tuple[int, int]],
        strides: list[int],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        anchor_pts, stride_vals = [], []
        for (h, w), stride in zip(feat_shapes, strides):
            sx = torch.arange(w, device=device, dtype=torch.float32) + 0.5
            sy = torch.arange(h, device=device, dtype=torch.float32) + 0.5
            gy, gx = torch.meshgrid(sy, sx, indexing="ij")
            anchor_pts.append(torch.stack((gx, gy), dim=-1).reshape(-1, 2) * float(stride))
            stride_vals.append(torch.full((h * w, 1), float(stride), device=device, dtype=torch.float32))
        return torch.cat(anchor_pts, dim=0), torch.cat(stride_vals, dim=0)

    def forward(self, preds: dict[str, Any], targets: Any) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        with torch.amp.autocast("cuda", enabled=False):
            reg_preds = preds["reg_preds"].float()      # (B, N, 4*reg_max)
            cls_logits = preds["cls_logits"].float()    # (B, N, C)
            pred_boxes = preds["pred_boxes"].float()    # (B, N, 4)
            anchor_pts, stride_vals = self._make_grid_points(
                preds["feat_shapes"], preds["strides"], cls_logits.device
            )
            reg_max = int(preds["reg_max"])

            b = cls_logits.shape[0]
            dev = cls_logits.device
            pred_scores = cls_logits.detach().sigmoid()

            fg_masks, tgt_boxes_list, tgt_scores_list = [], [], []
            for bi in range(b):
                t = targets[bi] if isinstance(targets, list) and bi < len(targets) else {}
                gt_b = t.get("boxes")
                gt_l = t.get("labels")
                if gt_b is None or len(gt_b) == 0:
                    gt_b = torch.zeros((0, 4), device=dev, dtype=torch.float32)
                    gt_l = torch.zeros((0,), device=dev, dtype=torch.long)
                else:
                    gt_b = gt_b.to(dev, torch.float32)
                    gt_l = gt_l.to(dev, torch.long)
                    valid_gt = (gt_b[:, 2] > gt_b[:, 0] + 0.5) & (gt_b[:, 3] > gt_b[:, 1] + 0.5)
                    gt_b = gt_b[valid_gt]
                    gt_l = gt_l[valid_gt]
                fg, tb, ts = self._assign_tal(pred_scores, pred_boxes.detach(), anchor_pts, gt_b, gt_l, bi)
                fg_masks.append(fg)
                tgt_boxes_list.append(tb)
                tgt_scores_list.append(ts)

            fg_mask = torch.stack(fg_masks, dim=0)        # (B, N)
            tgt_boxes = torch.stack(tgt_boxes_list, dim=0) # (B, N, 4)
            tgt_scores = torch.stack(tgt_scores_list, dim=0) # (B, N, C)

            target_scores_sum = tgt_scores.sum().clamp_min(1.0)
            l_cls = F.binary_cross_entropy_with_logits(cls_logits, tgt_scores, reduction="sum") / target_scores_sum

            if fg_mask.any():
                weight = tgt_scores.sum(dim=-1)[fg_mask]
                pb_raw = pred_boxes[fg_mask]
                x1, y1, x2, y2 = pb_raw.unbind(dim=-1)
                pb_pos = torch.stack(
                    [x1, y1, torch.maximum(x2, x1 + 1e-2), torch.maximum(y2, y1 + 1e-2)],
                    dim=-1,
                )
                tb_pos = tgt_boxes[fg_mask]
                ciou = complete_box_iou_loss(pb_pos, tb_pos, reduction="none")
                l_box = (ciou * weight).sum() / target_scores_sum

                # DFL target in stride units
                anc_pos = anchor_pts.unsqueeze(0).expand(b, -1, -1)[fg_mask]
                str_pos = stride_vals.unsqueeze(0).expand(b, -1, -1)[fg_mask]
                ltrb = torch.cat([anc_pos - tb_pos[:, :2], tb_pos[:, 2:] - anc_pos], dim=-1) / str_pos
                reg_pos = reg_preds[fg_mask].view(-1, 4, reg_max)
                l_dfl = (self._dfl_loss(reg_pos, ltrb, reg_max) * weight).sum() / target_scores_sum
            else:
                l_box = reg_preds.sum() * 0.0
                l_dfl = reg_preds.sum() * 0.0

            total = self.cls_weight * l_cls + self.box_weight * l_box + self.dfl_weight * l_dfl
        return total, {"cls": l_cls.detach(), "box": l_box.detach(), "dfl": l_dfl.detach()}
