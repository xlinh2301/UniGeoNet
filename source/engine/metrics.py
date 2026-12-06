"""Task evaluators (IoU, Recall, Acc_bal, mIoU, COCO AP) and latency/parameter profiler."""

from __future__ import annotations

import contextlib
import csv
import io
import math
import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align as _roi_align
from pycocotools import mask as mask_util
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from core.config import EvalConfig
from core.registry import EVALUATORS, build_from_cfg
from core.types import MultiTaskBatch


class BaseEvaluator(ABC):
    """Streaming confusion/prediction accumulator for a single task."""

    @abstractmethod
    def reset(self) -> None:
        ...

    @abstractmethod
    def update(self, preds: dict[str, Any], targets: Any, valid_mask: torch.Tensor | None = None) -> None:
        ...

    @abstractmethod
    def compute(self) -> dict[str, float]:
        ...


@EVALUATORS.register("BinarySegEvaluator")
class BinarySegEvaluator(BaseEvaluator):
    """Computes binary segmentation IoU, Recall, Precision, and Balanced Accuracy (Acc_bal)."""

    def __init__(self, threshold: float = 0.5, crop_tb: tuple[int, int] | None = None) -> None:
        self.threshold = threshold
        self.crop_tb = tuple(crop_tb) if crop_tb else None
        self.reset()

    def reset(self) -> None:
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0

    def update(
        self,
        preds: dict[str, Any],
        targets: Any,
        valid_mask: torch.Tensor | None = None,
    ) -> None:
        logits = preds["logits"]
        target = targets["mask"] if isinstance(targets, dict) else targets
        if valid_mask is not None:
            valid_idx = valid_mask.to(device=logits.device, dtype=torch.bool).nonzero(as_tuple=True)[0]
            if valid_idx.numel() == 0:
                return
            logits = logits.index_select(0, valid_idx)
            target = target.index_select(0, valid_idx)

        if self.crop_tb:
            top, bottom = int(self.crop_tb[0]), int(self.crop_tb[1])
            end = logits.shape[-2] - bottom if bottom > 0 else logits.shape[-2]
            logits = logits[..., top:end, :]
            target = target[..., top:end, :]

        if logits.ndim == 4 and logits.shape[1] == 2:
            pred_bin = logits.argmax(dim=1) == 1
        else:
            if logits.ndim == 4 and logits.shape[1] == 1:
                logits = logits.squeeze(1)
            pred_bin = torch.sigmoid(logits) >= self.threshold

        if target.ndim == 4 and target.shape[1] == 1:
            target = target.squeeze(1)
        elif target.ndim == 4 and target.shape[1] == 2:
            target = target.argmax(dim=1)
        gt_bin = target.to(device=logits.device) >= 0.5

        self.tp += int((pred_bin & gt_bin).sum().item())
        self.fp += int((pred_bin & ~gt_bin).sum().item())
        self.fn += int((~pred_bin & gt_bin).sum().item())
        self.tn += int((~pred_bin & ~gt_bin).sum().item())

    def compute(self) -> dict[str, float]:
        eps = 1e-7
        iou = self.tp / (self.tp + self.fp + self.fn + eps)
        bg_iou = self.tn / (self.tn + self.fp + self.fn + eps)
        miou = 0.5 * (iou + bg_iou)
        recall = self.tp / (self.tp + self.fn + eps)
        specificity = self.tn / (self.tn + self.fp + eps)
        precision = self.tp / (self.tp + self.fp + eps)
        acc_bal = 0.5 * (recall + specificity)
        return {
            "iou": float(iou),
            "miou": float(miou),
            "recall": float(recall),
            "precision": float(precision),
            "acc_bal": float(acc_bal),
        }


@EVALUATORS.register("MultiClassSegEvaluator")
class MultiClassSegEvaluator(BaseEvaluator):
    """Computes pixel mIoU over ``num_classes`` semantic classes."""

    def __init__(self, num_classes: int = 3, ignore_index: int = 255) -> None:
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.reset()

    def reset(self) -> None:
        self.conf_mat = torch.zeros(
            (self.num_classes, self.num_classes), dtype=torch.int64
        )

    def update(
        self,
        preds: dict[str, Any],
        targets: Any,
        valid_mask: torch.Tensor | None = None,
    ) -> None:
        logits = preds["logits"]
        target = targets["mask"] if isinstance(targets, dict) else targets
        if valid_mask is not None:
            valid_idx = valid_mask.to(device=logits.device, dtype=torch.bool).nonzero(as_tuple=True)[0]
            if valid_idx.numel() == 0:
                return
            logits = logits.index_select(0, valid_idx)
            target = target.index_select(0, valid_idx)

        pred_cls = logits.argmax(dim=1).view(-1).cpu()
        gt_cls = target.to(dtype=torch.long).view(-1).cpu()
        keep = (gt_cls != self.ignore_index) & (gt_cls >= 0) & (gt_cls < self.num_classes)
        if not keep.any():
            return
        hist = torch.bincount(
            self.num_classes * gt_cls[keep] + pred_cls[keep],
            minlength=self.num_classes ** 2,
        ).reshape(self.num_classes, self.num_classes)
        self.conf_mat += hist

    def compute(self) -> dict[str, float]:
        inter = torch.diag(self.conf_mat).to(torch.float64)
        union = (
            self.conf_mat.sum(dim=1) + self.conf_mat.sum(dim=0) - torch.diag(self.conf_mat)
        ).to(torch.float64)
        valid = union > 0
        miou = float((inter[valid] / union[valid]).mean().item()) if valid.any() else 0.0
        fg_valid = valid[1:] if self.num_classes > 1 else valid
        fg_miou = (
            float((inter[1:][fg_valid] / union[1:][fg_valid]).mean().item())
            if (self.num_classes > 1 and fg_valid.any())
            else miou
        )
        # Collapsed foreground (classes >= 1) binary IoU for direct comparison with 2-class drivable papers.
        if self.num_classes > 1:
            fg_tp = float(self.conf_mat[1:, 1:].sum().item())
            fg_fp = float(self.conf_mat[0, 1:].sum().item())
            fg_fn = float(self.conf_mat[1:, 0].sum().item())
            fg_tn = float(self.conf_mat[0, 0].item())
            eps = 1e-7
            bin_fg_iou = fg_tp / (fg_tp + fg_fp + fg_fn + eps)
            bin_bg_iou = fg_tn / (fg_tn + fg_fp + fg_fn + eps)
            bin_miou = 0.5 * (bin_fg_iou + bin_bg_iou)
        else:
            bin_fg_iou, bin_miou = miou, miou
        return {
            "miou": miou,
            "fg_miou": fg_miou,
            "bin_iou": float(bin_fg_iou),
            "bin_miou": float(bin_miou),
        }


@EVALUATORS.register("QuantLaneEvaluator")
class QuantLaneEvaluator(BaseEvaluator):
    """Evaluates QuantLaneNet row-wise x-bin & vertical presence accuracy/F1."""

    def __init__(self, bin_tolerance: int = 2, vert_thr: float = 0.5) -> None:
        self.bin_tolerance = int(bin_tolerance)
        self.vert_thr = float(vert_thr)
        self.reset()

    def reset(self) -> None:
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0
        self.x_hit = 0
        self.x_total = 0

    def update(
        self,
        preds: dict[str, Any],
        targets: Any,
        valid_mask: torch.Tensor | None = None,
    ) -> None:
        cls_logits: torch.Tensor = preds["cls_logits"]  # (B, C, R, W_bins)
        vert_logits: torch.Tensor = preds["vert_logits"].squeeze(-1)  # (B, C, R)
        cls_bins: torch.Tensor = targets["cls_bins"].to(device=cls_logits.device, dtype=torch.long)
        vert_mask: torch.Tensor = targets["vert_mask"].to(device=vert_logits.device) >= 0.5

        if valid_mask is not None:
            v_idx = valid_mask.to(device=cls_logits.device, dtype=torch.bool).nonzero(as_tuple=True)[0]
            if v_idx.numel() == 0:
                return
            cls_logits = cls_logits.index_select(0, v_idx)
            vert_logits = vert_logits.index_select(0, v_idx)
            cls_bins = cls_bins.index_select(0, v_idx)
            vert_mask = vert_mask.index_select(0, v_idx)

        pred_vert = torch.sigmoid(vert_logits) >= self.vert_thr
        self.tp += int((pred_vert & vert_mask).sum().item())
        self.fp += int((pred_vert & ~vert_mask).sum().item())
        self.fn += int((~pred_vert & vert_mask).sum().item())
        self.tn += int((~pred_vert & ~vert_mask).sum().item())

        pred_bins = cls_logits.argmax(dim=-1)
        if vert_mask.any():
            err = (pred_bins[vert_mask] - cls_bins[vert_mask]).abs()
            correct_x = (err <= self.bin_tolerance) & pred_vert[vert_mask]
            self.x_hit += int(correct_x.sum().item())
            self.x_total += int(vert_mask.sum().item())

    def compute(self) -> dict[str, float]:
        eps = 1e-7
        recall = self.tp / (self.tp + self.fn + eps)
        precision = self.tp / (self.tp + self.fp + eps)
        f1 = 2 * precision * recall / (precision + recall + eps)
        vert_acc = (self.tp + self.tn) / (self.tp + self.fp + self.fn + self.tn + eps)
        lane_acc = self.x_hit / max(1, self.x_total) if self.x_total > 0 else 0.0
        return {
            "lane_acc": float(lane_acc),
            "f1": float(f1),
            "precision": float(precision),
            "recall": float(recall),
            "vert_acc": float(vert_acc),
        }


@EVALUATORS.register("COCOEvaluator")
class COCOEvaluator(BaseEvaluator):
    """Evaluates object detection (bbox) and instance segmentation (segm) using pycocotools."""

    needs_meta = True

    def __init__(
        self,
        iou_types: Sequence[str] = ("bbox", "segm"),
        mask_threshold: float = 0.5,
        score_thr: float = 0.0,
        rescale_to_ori: bool = True,
        max_dets: int = 100,
    ) -> None:
        self.iou_types = tuple(iou_types)
        self.mask_threshold = float(mask_threshold)
        self.score_thr = float(score_thr)
        self.rescale_to_ori = bool(rescale_to_ori)
        self.max_dets = int(max_dets)
        self.reset()

    def reset(self) -> None:
        self._img_idx = 0
        self._images: list[dict[str, Any]] = []
        self._annotations: list[dict[str, Any]] = []
        self._cat_ids: set[int] = set()
        self._ann_id = 1
        self._det_results: list[dict[str, Any]] = []
        self._seg_results: list[dict[str, Any]] = []

    @staticmethod
    def _empty_metrics(iou_type: str) -> dict[str, float]:
        prefix = "box" if iou_type == "bbox" else "segm"
        return {
            f"{prefix}_AP": 0.0,
            f"{prefix}_AP50": 0.0,
            f"{prefix}_AP75": 0.0,
            f"{prefix}_AP_S": 0.0,
            f"{prefix}_AP_M": 0.0,
            f"{prefix}_AP_L": 0.0,
        }

    def update(
        self,
        preds: dict[str, Any],
        targets: Any,
        valid_mask: torch.Tensor | None = None,
        meta: list[dict[str, Any]] | None = None,
    ) -> None:
        if not isinstance(targets, list):
            return
        batch_size = len(targets)

        has_roi_masks = "mask_logits" in preds and "roi_batch_idx" in preds
        has_full_masks = "full_mask_logits" in preds and "roi_batch_idx" in preds
        proposals = preds.get("proposals")

        for b in range(batch_size):
            if valid_mask is not None and not bool(valid_mask[b].item()):
                continue
            tgt = targets[b]
            if not isinstance(tgt, dict):
                continue

            gt_boxes = tgt.get("boxes")
            gt_labels = tgt.get("labels")
            gt_masks = tgt.get("masks")

            m_b = meta[b] if (meta is not None and b < len(meta) and isinstance(meta[b], dict)) else {}
            if self.rescale_to_ori and "ori_shape" in m_b and "scale_xy" in m_b:
                eval_h, eval_w = int(m_b["ori_shape"][0]), int(m_b["ori_shape"][1])
                img_h, img_w = int(m_b.get("img_shape", (eval_h, eval_w))[0]), int(
                    m_b.get("img_shape", (eval_h, eval_w))[1]
                )
                sx, sy = float(m_b["scale_xy"][0]), float(m_b["scale_xy"][1])
            elif gt_masks is not None and gt_masks.ndim == 3 and gt_masks.shape[-2] > 0:
                eval_h, eval_w = int(gt_masks.shape[-2]), int(gt_masks.shape[-1])
                img_h, img_w = eval_h, eval_w
                sx, sy = 1.0, 1.0
            else:
                eval_h, eval_w = 512, 512
                img_h, img_w = 512, 512
                sx, sy = 1.0, 1.0

            inv_sx = 1.0 / max(1e-6, sx)
            inv_sy = 1.0 / max(1e-6, sy)

            self._img_idx += 1
            image_id = self._img_idx
            self._images.append({"id": image_id, "height": eval_h, "width": eval_w})

            if gt_boxes is not None and len(gt_boxes) > 0:
                gt_b_np = gt_boxes.detach().cpu().numpy().astype(np.float64)
                gt_l_np = (
                    gt_labels.detach().cpu().numpy().astype(np.int64)
                    if gt_labels is not None
                    else np.zeros((len(gt_b_np),), dtype=np.int64)
                )
                rles_gt: list[dict[str, Any]] | None = None
                if "segm" in self.iou_types and gt_masks is not None and len(gt_masks) > 0:
                    n_gt = min(len(gt_b_np), len(gt_masks))
                    gm_all = gt_masks[:n_gt, :img_h, :img_w].detach()
                    if (img_h, img_w) != (eval_h, eval_w):
                        gm_all = F.interpolate(
                            gm_all.unsqueeze(1).float(),
                            size=(eval_h, eval_w),
                            mode="nearest",
                        ).squeeze(1)
                    gm_np = (gm_all.cpu().numpy() >= 0.5).astype(np.uint8)  # (N, H, W)
                    rles_gt = mask_util.encode(np.asfortranarray(gm_np.transpose(1, 2, 0)))

                for i in range(len(gt_b_np)):
                    x1 = float(np.clip(gt_b_np[i, 0] * inv_sx, 0.0, eval_w))
                    y1 = float(np.clip(gt_b_np[i, 1] * inv_sy, 0.0, eval_h))
                    x2 = float(np.clip(gt_b_np[i, 2] * inv_sx, 0.0, eval_w))
                    y2 = float(np.clip(gt_b_np[i, 3] * inv_sy, 0.0, eval_h))
                    bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
                    if bw < 1.0 or bh < 1.0:
                        continue
                    cid = int(gt_l_np[i]) + 1
                    self._cat_ids.add(cid)

                    ann_dict: dict[str, Any] = {
                        "id": self._ann_id,
                        "image_id": image_id,
                        "category_id": cid,
                        "bbox": [x1, y1, bw, bh],
                        "area": float(bw * bh),
                        "iscrowd": 0,
                    }
                    if rles_gt is not None and i < len(rles_gt):
                        rle = rles_gt[i]
                        ann_dict["segmentation"] = rle
                        ann_dict["area"] = float(mask_util.area(rle))

                    self._annotations.append(ann_dict)
                    self._ann_id += 1

            # Extract predictions for image b
            pred_masks_b: torch.Tensor | None = None
            if has_roi_masks or has_full_masks:
                sel = (preds["roi_batch_idx"] == b).nonzero(as_tuple=True)[0]
                if sel.numel() == 0:
                    continue
                p_boxes = preds["roi_boxes"][sel].detach().float().cpu()
                p_labels = preds["roi_labels"][sel].detach().long().cpu()
                p_scores = (
                    preds["roi_scores"][sel].detach().float().cpu()
                    if "roi_scores" in preds
                    else torch.ones((sel.numel(),), dtype=torch.float32)
                )
                pred_masks_b = preds["mask_logits"][sel].detach().float().cpu() if has_roi_masks else preds["full_mask_logits"][sel].detach().float().cpu()
            elif proposals is not None and b < len(proposals):
                p_b = proposals[b]
                p_boxes = p_b["boxes"].detach().float().cpu()
                p_labels = p_b["labels"].detach().long().cpu()
                p_scores = p_b["scores"].detach().float().cpu()
            else:
                continue

            if self.score_thr > 0.0:
                keep = p_scores >= self.score_thr
                p_boxes = p_boxes[keep]
                p_labels = p_labels[keep]
                p_scores = p_scores[keep]
                if pred_masks_b is not None:
                    pred_masks_b = pred_masks_b[keep]

            if p_scores.numel() > self.max_dets:
                order = p_scores.argsort(descending=True)[: self.max_dets]
                p_boxes = p_boxes[order]
                p_labels = p_labels[order]
                p_scores = p_scores[order]
                if pred_masks_b is not None:
                    pred_masks_b = pred_masks_b[order]

            seg_patches: list[tuple[int, int, int, int, np.ndarray, int, float]] = []
            for j in range(p_boxes.shape[0]):
                x1 = float(np.clip(float(p_boxes[j, 0].item()) * inv_sx, 0.0, eval_w))
                y1 = float(np.clip(float(p_boxes[j, 1].item()) * inv_sy, 0.0, eval_h))
                x2 = float(np.clip(float(p_boxes[j, 2].item()) * inv_sx, 0.0, eval_w))
                y2 = float(np.clip(float(p_boxes[j, 3].item()) * inv_sy, 0.0, eval_h))
                bw, bh = x2 - x1, y2 - y1
                if bw < 1.0 or bh < 1.0:
                    continue
                lbl_0 = int(p_labels[j].item())
                cid = lbl_0 + 1
                score = float(p_scores[j].item())
                self._cat_ids.add(cid)

                if "bbox" in self.iou_types:
                    self._det_results.append(
                        {
                            "image_id": image_id,
                            "category_id": cid,
                            "bbox": [x1, y1, bw, bh],
                            "score": score,
                        }
                    )

                if "segm" in self.iou_types and pred_masks_b is not None:
                    ix1 = max(0, min(eval_w - 1, int(math.floor(x1))))
                    iy1 = max(0, min(eval_h - 1, int(math.floor(y1))))
                    ix2 = max(ix1 + 1, min(eval_w, int(math.ceil(x2))))
                    iy2 = max(iy1 + 1, min(eval_h, int(math.ceil(y2))))
                    if has_full_masks:
                        # Full-image logits cover the padded network input at a fixed stride:
                        # sample exactly the eval-pixel patch [iy1:iy2, ix1:ix2] mapped into input coords.
                        full = pred_masks_b[j : j + 1, None]
                        pad_h, pad_w = (m_b.get("pad_shape") or (img_h, img_w))[:2]
                        stride_in = float(pad_w) / float(full.shape[-1])
                        sxx = sx if self.rescale_to_ori and "scale_xy" in m_b else 1.0
                        syy = sy if self.rescale_to_ori and "scale_xy" in m_b else 1.0
                        roi = torch.tensor([[0.0, ix1 * sxx, iy1 * syy, ix2 * sxx, iy2 * syy]], dtype=full.dtype)
                        patch = _roi_align(full, roi, output_size=(iy2 - iy1, ix2 - ix1),
                                           spatial_scale=1.0 / stride_in, sampling_ratio=2, aligned=True)
                        m_bin = (torch.sigmoid(patch[0, 0]) >= self.mask_threshold).numpy().astype(np.uint8)
                    else:
                        cls_idx = max(0, min(pred_masks_b.shape[1] - 1, lbl_0))
                        m_logit = pred_masks_b[j : j + 1, cls_idx : cls_idx + 1]
                        m_resized = F.interpolate(m_logit, size=(iy2 - iy1, ix2 - ix1), mode="bilinear", align_corners=False)
                        m_bin = (torch.sigmoid(m_resized[0, 0]) >= self.mask_threshold).numpy().astype(np.uint8)
                    seg_patches.append((iy1, iy2, ix1, ix2, m_bin, cid, score))

            if seg_patches:
                buf = np.zeros((eval_h, eval_w, len(seg_patches)), dtype=np.uint8, order="F")
                for k, (iy1, iy2, ix1, ix2, m_bin, _, _) in enumerate(seg_patches):
                    buf[iy1:iy2, ix1:ix2, k] = m_bin
                rles = mask_util.encode(buf)
                for rle, (_, _, _, _, _, cid, score) in zip(rles, seg_patches):
                    self._seg_results.append(
                        {
                            "image_id": image_id,
                            "category_id": cid,
                            "segmentation": rle,
                            "score": score,
                        }
                    )

    def compute(self) -> dict[str, float]:
        out: dict[str, float] = {}
        if not self._annotations or not self._images:
            for iou_type in self.iou_types:
                out.update(self._empty_metrics(iou_type))
            return out

        gt_coco = COCO()
        gt_coco.dataset = {
            "images": self._images,
            "annotations": self._annotations,
            "categories": [{"id": cid, "name": str(cid)} for cid in sorted(self._cat_ids)],
        }
        with contextlib.redirect_stdout(io.StringIO()):
            gt_coco.createIndex()

        for iou_type in self.iou_types:
            results = self._det_results if iou_type == "bbox" else self._seg_results
            prefix = "box" if iou_type == "bbox" else "segm"
            if not results:
                out.update(self._empty_metrics(iou_type))
                continue

            with contextlib.redirect_stdout(io.StringIO()):
                dt_coco = gt_coco.loadRes(results)
                coco_eval = COCOeval(gt_coco, dt_coco, iou_type)
                coco_eval.evaluate()
                coco_eval.accumulate()
                coco_eval.summarize()

            stats = coco_eval.stats
            out[f"{prefix}_AP"] = max(0.0, float(stats[0]))
            out[f"{prefix}_AP50"] = max(0.0, float(stats[1]))
            out[f"{prefix}_AP75"] = max(0.0, float(stats[2]))
            out[f"{prefix}_AP_S"] = float(stats[3])
            out[f"{prefix}_AP_M"] = float(stats[4])
            out[f"{prefix}_AP_L"] = float(stats[5])
        return out


def build_evaluators(cfg: EvalConfig) -> dict[str, BaseEvaluator]:
    """Instantiate configured per-task evaluators."""
    return {
        task_name: build_from_cfg(eval_cfg, EVALUATORS)
        for task_name, eval_cfg in cfg.evaluators.items()
    }


def evaluate_batch(
    evaluators: dict[str, BaseEvaluator],
    outputs: dict[str, dict[str, Any]],
    batch: MultiTaskBatch,
) -> None:
    """Update all configured evaluators with one batch."""
    for task_name, evaluator in evaluators.items():
        if task_name in outputs and task_name in batch.targets:
            if getattr(evaluator, "needs_meta", False):
                evaluator.update(
                    outputs[task_name],
                    batch.targets[task_name],
                    valid_mask=batch.task_masks.get(task_name),
                    meta=batch.meta,
                )
            else:
                evaluator.update(
                    outputs[task_name],
                    batch.targets[task_name],
                    valid_mask=batch.task_masks.get(task_name),
                )


def benchmark_model(
    model: nn.Module,
    input_shape: tuple[int, int, int, int] = (1, 3, 256, 256),
    device: torch.device | str = "cpu",
    warmup: int = 5,
    iters: int = 20,
) -> dict[str, float]:
    """Measure trainable/total parameters and forward latency/FPS."""
    dev = torch.device(device)
    model = model.to(dev)
    was_training = model.training
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    dummy = torch.randn(input_shape, device=dev)

    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

        start = time.perf_counter()
        for _ in range(iters):
            _ = model(dummy)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        elapsed = time.perf_counter() - start

    if was_training:
        model.train()

    latency_ms = (elapsed / max(1, iters)) * 1000.0
    fps = (iters / elapsed) if elapsed > 0 else 0.0
    return {
        "params_total": float(total_params),
        "params_trainable": float(trainable_params),
        "latency_ms": float(latency_ms),
        "fps": float(fps),
    }


def upsert_results_csv(
    csv_path: str | Path,
    row: dict[str, Any],
    key_fields: tuple[str, ...] = ("name", "dataset", "split"),
) -> Path:
    """Insert or update an experiment summary row in a unified CSV file atomically."""
    out_path = Path(csv_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    normalized: dict[str, str] = {}
    for k, v in row.items():
        if v is None:
            normalized[k] = ""
        elif isinstance(v, float):
            normalized[k] = f"{v:.6f}"
        else:
            normalized[k] = str(v)
    normalized.setdefault("timestamp_utc", datetime.now(timezone.utc).isoformat())

    existing_rows: list[dict[str, str]] = []
    field_order: list[str] = [
        "name",
        "dataset",
        "split",
        "status",
        "epochs",
        "best_epoch",
        "best_metric_name",
        "best_metric_value",
        "params_M",
        "latency_ms",
        "fps",
    ]
    if out_path.is_file():
        with out_path.open("r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames:
                for col in reader.fieldnames:
                    if col not in field_order:
                        field_order.append(col)
            existing_rows = list(reader)

    for col in normalized:
        if col not in field_order:
            field_order.append(col)

    match_key = tuple(normalized.get(k, "") for k in key_fields)
    updated = False
    for idx, old in enumerate(existing_rows):
        if tuple(old.get(k, "") for k in key_fields) == match_key:
            merged = {**old, **normalized}
            existing_rows[idx] = merged
            updated = True
            break
    if not updated:
        existing_rows.append(normalized)

    tmp_path = out_path.with_suffix(".csv.tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=field_order)
        writer.writeheader()
        for r in existing_rows:
            writer.writerow({col: r.get(col, "") for col in field_order})
    tmp_path.replace(out_path)
    return out_path
