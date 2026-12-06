"""Detection, RoI instance mask, YOLO, and QuantLaneNet loss functions."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from torchvision.ops import (
    box_iou,
    complete_box_iou_loss,
    distance_box_iou_loss,
    generalized_box_iou_loss,
    roi_align,
)

from core.registry import LOSSES

from .base import BaseTaskLoss


def _decode_deltas_diff(anchors: torch.Tensor, deltas: torch.Tensor) -> torch.Tensor:
    px = 0.5 * (anchors[:, 0] + anchors[:, 2])
    py = 0.5 * (anchors[:, 1] + anchors[:, 3])
    pw = (anchors[:, 2] - anchors[:, 0]).clamp(min=1e-4)
    ph = (anchors[:, 3] - anchors[:, 1]).clamp(min=1e-4)
    gx = px + pw * deltas[:, 0]
    gy = py + ph * deltas[:, 1]
    gw = pw * torch.exp(deltas[:, 2].clamp(-4.0, 4.0))
    gh = ph * torch.exp(deltas[:, 3].clamp(-4.0, 4.0))
    return torch.stack([gx - 0.5 * gw, gy - 0.5 * gh, gx + 0.5 * gw, gy + 0.5 * gh], dim=-1)


@LOSSES.register("DummyDenseDetLoss")
class DummyDenseDetLoss(BaseTaskLoss):
    """Lightweight surrogate detection/mask loss verifying end-to-end gradient flow."""

    def __init__(self, cls_weight: float = 1.0, box_weight: float = 1.0, mask_weight: float = 1.0) -> None:
        super().__init__()
        self.cls_weight = cls_weight
        self.box_weight = box_weight
        self.mask_weight = mask_weight

    def forward(
        self, preds: dict[str, Any], targets: Any
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        cls_logits: list[torch.Tensor] = preds["cls_logits"]
        bbox_preds: list[torch.Tensor] = preds["bbox_preds"]
        device = cls_logits[0].device

        batch_size = cls_logits[0].shape[0]
        cls_loss = cls_logits[0].new_zeros(())
        box_loss = cls_logits[0].new_zeros(())
        for lvl_cls, lvl_box in zip(cls_logits, bbox_preds):
            cls_target = torch.zeros_like(lvl_cls)
            if isinstance(targets, list):
                for b in range(min(batch_size, len(targets))):
                    labels = targets[b].get("labels")
                    if labels is not None and len(labels) > 0:
                        unique_lbls = labels.to(device=device).unique()
                        valid_lbls = unique_lbls[
                            (unique_lbls >= 0) & (unique_lbls < lvl_cls.shape[1])
                        ]
                        if len(valid_lbls) > 0:
                            cls_target[b, valid_lbls] = 0.1
            cls_loss = cls_loss + F.binary_cross_entropy_with_logits(lvl_cls, cls_target)
            box_loss = box_loss + F.smooth_l1_loss(lvl_box, torch.ones_like(lvl_box) * 0.5)

        cls_loss = cls_loss / len(cls_logits)
        box_loss = box_loss / len(bbox_preds)
        total = self.cls_weight * cls_loss + self.box_weight * box_loss

        details = {"cls": cls_loss.detach(), "box": box_loss.detach()}
        if "mask_protos" in preds:
            protos = preds["mask_protos"]
            mask_loss = F.binary_cross_entropy_with_logits(
                protos, torch.zeros_like(protos)
            )
            total = total + self.mask_weight * mask_loss
            details["mask"] = mask_loss.detach()
        return total, details


@LOSSES.register("TOODDetLoss")
class TOODDetLoss(BaseTaskLoss):
    """UniPercepNet-S detection loss: Uniform->TaskAligned assigner, Focal/QFL, DIoU/GIoU."""

    def __init__(
        self,
        cls_weight: float = 1.5,
        box_weight: float = 1.0,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        initial_epoch: int = 4,
        topk_init: int = 9,
        topk_align: int = 13,
        align_alpha: float = 1.0,
        align_beta: float = 6.0,
        loss_bbox_type: str = "diou",
    ) -> None:
        super().__init__()
        self.cls_weight = cls_weight
        self.box_weight = box_weight
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.initial_epoch = initial_epoch
        self.topk_init = topk_init
        self.topk_align = topk_align
        self.align_alpha = align_alpha
        self.align_beta = align_beta
        self.loss_bbox_type = loss_bbox_type.lower()
        self.epoch = 1

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _bbox_loss(self, pred_boxes: torch.Tensor, gt_boxes: torch.Tensor) -> torch.Tensor:
        if self.loss_bbox_type == "giou":
            return generalized_box_iou_loss(pred_boxes, gt_boxes, reduction="none")
        return distance_box_iou_loss(pred_boxes, gt_boxes, reduction="none")

    def forward(
        self, preds: dict[str, Any], targets: Any
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        cls_maps: list[torch.Tensor] = preds["cls_probs"]
        box_maps: list[torch.Tensor] = preds["bbox_deltas"]
        anchors_list: list[torch.Tensor] = preds["anchors"]

        batch_size = cls_maps[0].shape[0]
        device = cls_maps[0].device
        anchors_all = torch.cat(anchors_list, dim=0).float()
        anc_centers = 0.5 * (anchors_all[:, :2] + anchors_all[:, 2:])
        n_anc = anchors_all.shape[0]

        total_cls = cls_maps[0].new_zeros((), dtype=torch.float32)
        total_box = cls_maps[0].new_zeros((), dtype=torch.float32)
        pos_weight_sum = 0.0
        num_pos_total = 0

        for b in range(batch_size):
            c_flat_list = []
            b_flat_list = []
            for c_map, b_map in zip(cls_maps, box_maps):
                _, c_ch, h, w = c_map.shape
                na = b_map.shape[1] // 4
                nc = c_ch // na
                c_flat_list.append(
                    c_map[b].view(na, nc, h, w).permute(2, 3, 0, 1).reshape(-1, nc)
                )
                b_flat_list.append(
                    b_map[b].view(na, 4, h, w).permute(2, 3, 0, 1).reshape(-1, 4)
                )
            cls_pred = torch.cat(c_flat_list, dim=0).float().clamp(1e-5, 1.0 - 1e-5)
            box_delta = torch.cat(b_flat_list, dim=0).float()

            cls_tgt = torch.zeros_like(cls_pred)
            gt_dict = targets[b] if isinstance(targets, list) and b < len(targets) else {}
            gt_boxes = gt_dict.get("boxes") if isinstance(gt_dict, dict) else None
            gt_labels = gt_dict.get("labels") if isinstance(gt_dict, dict) else None

            if gt_boxes is not None and len(gt_boxes) > 0:
                gt_b = gt_boxes.to(device=device, dtype=torch.float32)
                gt_l = gt_labels.to(device=device, dtype=torch.long).clamp(0, cls_tgt.shape[1] - 1)
                n_gt = gt_b.shape[0]

                with torch.no_grad():
                    in_box = (
                        (anc_centers[:, 0:1] >= gt_b[None, :, 0])
                        & (anc_centers[:, 0:1] <= gt_b[None, :, 2])
                        & (anc_centers[:, 1:2] >= gt_b[None, :, 1])
                        & (anc_centers[:, 1:2] <= gt_b[None, :, 3])
                    )
                    # Fallback to all anchors for tiny GTs with 0 anchor centers inside.
                    no_in = ~in_box.any(dim=0, keepdim=True)
                    in_box = in_box | no_in

                    if self.epoch <= self.initial_epoch:
                        gt_centers = 0.5 * (gt_b[:, :2] + gt_b[:, 2:])
                        dists = torch.cdist(anc_centers, gt_centers)
                        cost = torch.where(in_box, dists, dists + 1e9)
                        k = min(self.topk_init, n_anc)
                        _, topk_idx = torch.topk(cost, k=k, dim=0, largest=False)
                        pos_mask = torch.zeros_like(in_box)
                        pos_mask.scatter_(0, topk_idx, True)
                        pos_cost = torch.where(pos_mask, dists, torch.full_like(dists, 1e9))
                        assigned_gt = pos_cost.argmin(dim=1)
                        fg_mask = pos_mask.any(dim=1)
                        gt_idx_fg = assigned_gt[fg_mask]
                        cls_weights_fg = torch.ones(
                            (int(fg_mask.sum().item()),), device=device, dtype=torch.float32
                        )
                        box_weights_fg = cls_weights_fg
                    else:
                        dec_all = _decode_deltas_diff(anchors_all, box_delta)
                        overlaps = box_iou(dec_all, gt_b)  # (N_anc, M)
                        cls_gt = cls_pred[:, gt_l]
                        align_metric = (cls_gt ** self.align_alpha) * (overlaps.clamp(min=0.0) ** self.align_beta)
                        cand_metric = torch.where(in_box, align_metric, torch.full_like(align_metric, -1.0))
                        k = min(self.topk_align, n_anc)
                        _, topk_idx = torch.topk(cand_metric, k=k, dim=0, largest=True)
                        pos_mask = torch.zeros_like(in_box)
                        pos_mask.scatter_(0, topk_idx, True)
                        pos_ov = torch.where(pos_mask, overlaps, torch.full_like(overlaps, -1.0))
                        assigned_gt = pos_ov.argmax(dim=1)
                        fg_mask = pos_mask.any(dim=1)
                        gt_idx_fg = assigned_gt[fg_mask]

                        # Normalize alignment quality per GT instance (TOOD Eqs. 16-18).
                        max_ov_per_gt = pos_ov.max(dim=0).values.clamp(min=1e-6)
                        pos_metric = torch.where(pos_mask, align_metric, torch.zeros_like(align_metric))
                        max_met_per_gt = pos_metric.max(dim=0).values.clamp(min=1e-6)
                        fg_indices = fg_mask.nonzero(as_tuple=True)[0]
                        fg_align = align_metric[fg_indices, gt_idx_fg]
                        cls_weights_fg = (
                            fg_align * max_ov_per_gt[gt_idx_fg] / max_met_per_gt[gt_idx_fg]
                        ).clamp(1e-3, 1.0)
                        box_weights_fg = cls_weights_fg

                if fg_mask.any():
                    fg_indices = fg_mask.nonzero(as_tuple=True)[0]
                    cls_tgt[fg_indices, gt_l[gt_idx_fg]] = cls_weights_fg
                    dec = _decode_deltas_diff(anchors_all[fg_mask], box_delta[fg_mask])
                    box_losses = self._bbox_loss(dec, gt_b[gt_idx_fg]) * box_weights_fg
                    total_box = total_box + box_losses.sum()
                    pos_weight_sum += float(box_weights_fg.sum().item())
                    num_pos_total += int(fg_indices.numel())
                else:
                    total_box = total_box + 0.0 * box_delta.sum()
            else:
                total_box = total_box + 0.0 * box_delta.sum()

            bce = -(
                cls_tgt * torch.log(cls_pred) + (1.0 - cls_tgt) * torch.log(1.0 - cls_pred)
            )
            mod_factor = (cls_tgt - cls_pred).abs() ** self.focal_gamma
            is_pos = (cls_tgt > 0).to(dtype=cls_pred.dtype)
            alpha_t = is_pos * self.focal_alpha + (1.0 - is_pos) * (1.0 - self.focal_alpha)
            focal = alpha_t * mod_factor * bce
            total_cls = total_cls + focal.sum()

        cls_loss = total_cls / max(1, num_pos_total)
        box_loss = total_box / max(1e-6, pos_weight_sum) if pos_weight_sum > 0 else total_box
        total = self.cls_weight * cls_loss + self.box_weight * box_loss
        return total, {"cls": cls_loss.detach(), self.loss_bbox_type: box_loss.detach()}


@LOSSES.register("RoIMaskBCELoss")
class RoIMaskBCELoss(BaseTaskLoss):
    """UniPercepNet-S/-L instance mask BCE loss on 28x28 aligned RoI masks."""

    def __init__(self, mask_size: int = 28, boxinst_weight: float = 0.0,
                 pairwise_weight: float = 0.0, pairwise_tau: float = 0.3,
                 pairwise_theta: float = 2.0, pairwise_warmup_steps: int = 10000,
                 mean: tuple[float, float, float] = (123.675, 116.28, 103.53),
                 std: tuple[float, float, float] = (58.395, 57.12, 57.375),
                 bgr_order: bool = True, imagenet_norm: bool = True) -> None:
        super().__init__()
        self.mask_size = mask_size
        self.boxinst_weight = float(boxinst_weight)
        self.pairwise_weight = float(pairwise_weight)
        self.pairwise_tau = float(pairwise_tau)
        self.pairwise_theta = float(pairwise_theta)
        self.pairwise_warmup_steps = int(pairwise_warmup_steps)
        self.mean, self.std, self.bgr_order = tuple(mean), tuple(std), bool(bgr_order)
        self.imagenet_norm = bool(imagenet_norm)
        self.step = 0

    def set_step(self, step: int) -> None:
        self.step = int(step)

    def _pairwise_loss(self, probabilities: torch.Tensor, image: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
        image = image.detach().float()
        if self.imagenet_norm:
            mean = self.mean[::-1] if self.bgr_order else self.mean
            std = self.std[::-1] if self.bgr_order else self.std
            image = image * image.new_tensor(std).view(1, 3, 1, 1) + image.new_tensor(mean).view(1, 3, 1, 1)
        else:
            image = image * 255.0
        if self.bgr_order:
            image = image[:, [2, 1, 0]]
        rois = torch.cat([torch.zeros((len(boxes), 1), device=boxes.device), boxes], dim=1)
        crops = roi_align(image.clamp(0, 255), rois, output_size=(self.mask_size, self.mask_size), aligned=True)
        raw = crops.permute(0, 2, 3, 1).cpu().numpy().astype(np.float32) / 255.0
        lab = torch.from_numpy(np.stack([cv2.cvtColor(x, cv2.COLOR_RGB2LAB) for x in raw])).to(probabilities.device, dtype=torch.float32)
        total = probabilities.sum() * 0.0
        positive_count = 0
        h, w = probabilities.shape[-2:]
        for dy, dx in ((-2,-2),(-2,0),(-2,2),(0,-2),(0,2),(2,-2),(2,0),(2,2)):
            y0, y1 = max(0, -dy), min(h, h-dy)
            x0, x1 = max(0, -dx), min(w, w-dx)
            p, q = probabilities[:, y0:y1, x0:x1], probabilities[:, y0+dy:y1+dy, x0+dx:x1+dx]
            delta = lab[:, y0:y1, x0:x1] - lab[:, y0+dy:y1+dy, x0+dx:x1+dx]
            positive = torch.exp(-delta.norm(dim=-1) / self.pairwise_theta) >= self.pairwise_tau
            edge = -(p*q + (1-p)*(1-q)).clamp_min(1e-6).log()
            if positive.any():
                total = total + edge[positive].sum()
                positive_count += int(positive.sum().item())
        return total / positive_count if positive_count else total

    def forward(
        self, preds: dict[str, Any], targets: Any
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        mask_logits: torch.Tensor = preds["mask_logits"]  # (N_rois, C, 28, 28)
        roi_boxes: torch.Tensor = preds["roi_boxes"]
        roi_bidx: torch.Tensor = preds["roi_batch_idx"]
        roi_labels: torch.Tensor = preds["roi_labels"]

        if not isinstance(targets, list) or mask_logits.shape[0] == 0:
            zero = 0.0 * mask_logits.sum()
            return zero, {"mask_bce": zero.detach()}

        losses: list[torch.Tensor] = []
        for b in range(len(targets)):
            tgt_b = targets[b]
            if not isinstance(tgt_b, dict):
                continue
            gt_masks = tgt_b.get("masks")
            gt_boxes = tgt_b.get("boxes")
            if gt_boxes is None or len(gt_boxes) == 0:
                continue

            b_sel = (roi_bidx == b).nonzero(as_tuple=True)[0]
            if b_sel.numel() == 0:
                continue

            cls_ids = roi_labels[b_sel].clamp(0, mask_logits.shape[1] - 1)
            pred_b = mask_logits[b_sel, cls_ids].float()

            if gt_masks is None or len(gt_masks) == 0:
                if self.boxinst_weight <= 0.0 and self.pairwise_weight <= 0.0:
                    continue
                prob_b = torch.sigmoid(pred_b)
                if self.boxinst_weight > 0:
                    proj_y = prob_b.max(dim=-1).values
                    proj_x = prob_b.max(dim=-2).values
                    ones_p = torch.ones_like(proj_y)
                    dice_y = 1.0 - (2.0 * proj_y.sum(dim=-1) + 1.0) / (proj_y.sum(dim=-1) + ones_p.sum(dim=-1) + 1.0)
                    dice_x = 1.0 - (2.0 * proj_x.sum(dim=-1) + 1.0) / (proj_x.sum(dim=-1) + ones_p.sum(dim=-1) + 1.0)
                    losses.append(self.boxinst_weight * 0.5 * (dice_y.mean() + dice_x.mean()))
                if self.pairwise_weight > 0 and "input_image" in preds:
                    ramp = min(1.0, (self.step + 1) / max(1, self.pairwise_warmup_steps))
                    pair = self._pairwise_loss(prob_b, preds["input_image"][b:b+1].expand(len(b_sel), -1, -1, -1), roi_boxes[b_sel].float())
                    losses.append(self.pairwise_weight * ramp * pair)
                continue

            r_boxes = roi_boxes[b_sel].float()
            gt_b = gt_boxes.to(device=r_boxes.device, dtype=torch.float32)
            r_ctr = 0.5 * (r_boxes[:, :2] + r_boxes[:, 2:])
            g_ctr = 0.5 * (gt_b[:, :2] + gt_b[:, 2:])
            gt_idx = torch.cdist(r_ctr, g_ctr).argmin(dim=1)

            gt_masks_4d = gt_masks.unsqueeze(1).to(device=r_boxes.device, dtype=torch.float32)
            rois_gt = torch.cat([gt_idx.unsqueeze(1).float(), r_boxes], dim=1)
            gt_crops = roi_align(
                gt_masks_4d,
                rois_gt,
                output_size=(self.mask_size, self.mask_size),
                spatial_scale=1.0,
                aligned=True,
            ).squeeze(1)
            gt_bin = (gt_crops >= 0.5).to(dtype=torch.float32)

            losses.append(F.binary_cross_entropy_with_logits(pred_b, gt_bin))

        if not losses:
            zero = 0.0 * mask_logits.sum()
            return zero, {"mask_bce": zero.detach()}
        loss = torch.stack(losses).mean()
        return loss, {"mask_bce": loss.detach()}


@LOSSES.register("YOLODetLoss")
class YOLODetLoss(BaseTaskLoss):
    """TriLiteNet Eq. 1 loss: 0.5 * cls_BCE + 1.0 * obj_BCE + 0.05 * CIoU box loss."""

    def __init__(
        self,
        cls_weight: float = 0.5,
        obj_weight: float = 1.0,
        box_weight: float = 0.05,
    ) -> None:
        super().__init__()
        self.cls_weight = cls_weight
        self.obj_weight = obj_weight
        self.box_weight = box_weight

    def forward(
        self, preds: dict[str, Any], targets: Any
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        raw_preds: list[torch.Tensor] = preds["raw_preds"]
        strides: list[int] = preds["strides"]
        device = raw_preds[0].device

        l_obj = raw_preds[0].new_zeros(())
        l_cls = raw_preds[0].new_zeros(())
        l_box = raw_preds[0].new_zeros(())
        box_cnt = 0

        gts_b = gts_l = gts_i = torch.zeros((0,), device=device)
        if isinstance(targets, list):
            bl, ll, il = [], [], []
            for b, gt_dict in enumerate(targets):
                if not isinstance(gt_dict, dict) or gt_dict.get("boxes") is None or len(gt_dict["boxes"]) == 0:
                    continue
                bl.append(gt_dict["boxes"].to(device=device, dtype=torch.float32))
                ll.append(gt_dict["labels"].to(device=device, dtype=torch.long))
                il.append(torch.full((len(gt_dict["boxes"]),), b, device=device, dtype=torch.long))
            if bl:
                gts_b, gts_l, gts_i = torch.cat(bl), torch.cat(ll), torch.cat(il)

        for lvl_pred, stride in zip(raw_preds, strides):
            b_sz, na, ny, nx, no = lvl_pred.shape
            obj_tgt = torch.zeros((b_sz, na, ny, nx), device=device, dtype=lvl_pred.dtype)
            cls_tgt = torch.zeros((b_sz, na, ny, nx, no - 5), device=device, dtype=lvl_pred.dtype)

            if isinstance(targets, list) and len(gts_b):
                # Vectorised over all GTs of the batch (same math as the former per-GT loop,
                # which issued thousands of tiny kernels + .item() syncs per step).
                gt_b, gt_l, b_idx = gts_b, gts_l, gts_i
                cx = ((0.5 * (gt_b[:, 0] + gt_b[:, 2])) / stride).long().clamp(0, nx - 1)
                cy = ((0.5 * (gt_b[:, 1] + gt_b[:, 3])) / stride).long().clamp(0, ny - 1)
                keep = b_idx < b_sz
                gt_b, gt_l, b_idx, cx, cy = gt_b[keep], gt_l[keep], b_idx[keep], cx[keep], cy[keep]
                zero = torch.zeros_like(b_idx)
                obj_tgt[b_idx, zero, cy, cx] = 1.0
                cls_tgt[b_idx, zero, cy, cx, gt_l.clamp(0, no - 6)] = 1.0
                pr = lvl_pred[b_idx, zero, cy, cx]  # (N, no)
                pxy = torch.sigmoid(pr[:, 0:2])
                pwh = (torch.sigmoid(pr[:, 2:4]) * 2.0) ** 2 * stride
                pcx = (pxy[:, 0] * 2.0 - 0.5 + cx.to(pxy.dtype)) * stride
                pcy = (pxy[:, 1] * 2.0 - 0.5 + cy.to(pxy.dtype)) * stride
                pbox = torch.stack(
                    [pcx - 0.5 * pwh[:, 0], pcy - 0.5 * pwh[:, 1], pcx + 0.5 * pwh[:, 0], pcy + 0.5 * pwh[:, 1]], dim=1
                )
                l_box = l_box + complete_box_iou_loss(pbox, gt_b.to(pbox.dtype), reduction="sum")
                box_cnt += int(gt_b.shape[0])

            l_obj = l_obj + F.binary_cross_entropy_with_logits(lvl_pred[..., 4], obj_tgt)
            l_cls = l_cls + F.binary_cross_entropy_with_logits(lvl_pred[..., 5:], cls_tgt)

        l_obj = l_obj / len(raw_preds)
        l_cls = l_cls / len(raw_preds)
        l_box = l_box / max(1, box_cnt)
        total = self.cls_weight * l_cls + self.obj_weight * l_obj + self.box_weight * l_box
        return total, {"cls": l_cls.detach(), "obj": l_obj.detach(), "box": l_box.detach()}


@LOSSES.register("QuantLaneLoss")
class QuantLaneLoss(BaseTaskLoss):
    """QuantLaneNet Eqs. 4-6 loss: row-wise x-bin CE + vertical presence CE."""

    def __init__(self, cls_weight: float = 1.0, vert_weight: float = 1.0) -> None:
        super().__init__()
        self.cls_weight = cls_weight
        self.vert_weight = vert_weight

    def forward(
        self, preds: dict[str, Any], targets: Any
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        cls_logits: torch.Tensor = preds["cls_logits"]  # (B, C, R, W_bins)
        vert_logits: torch.Tensor = preds["vert_logits"].squeeze(-1)  # (B, C, R)

        cls_bins = targets["cls_bins"].to(device=cls_logits.device, dtype=torch.long)  # (B, C, R)
        vert_mask = targets["vert_mask"].to(device=vert_logits.device, dtype=vert_logits.dtype)  # (B, C, R)

        b, c, r, w_bins = cls_logits.shape
        l_cls = F.cross_entropy(
            cls_logits.reshape(b * c * r, w_bins),
            cls_bins.reshape(b * c * r).clamp(0, w_bins - 1),
        )
        l_vert = F.binary_cross_entropy_with_logits(vert_logits, vert_mask)
        total = self.cls_weight * l_cls + self.vert_weight * l_vert
        return total, {"cls": l_cls.detach(), "vert": l_vert.detach()}
