"""Lane IoU at several protocol widths from one forward pass (SubLane width-at-decode)."""

from __future__ import annotations

from typing import Any, Sequence

import torch

from core.registry import EVALUATORS

from .metrics import BaseEvaluator


@EVALUATORS.register("LaneMultiWidthEvaluator")
class LaneMultiWidthEvaluator(BaseEvaluator):
    """Each pair compares ``preds[pred_key]`` (logits, >0 = lane) with ``targets[gt_key]`` (0/1).

    The first pair is also reported as ``iou`` so ``best_metric: val/lane/iou`` keeps working.
    """

    def __init__(
        self,
        pairs: Sequence[dict[str, str]] = (
            {"name": "2px", "pred": "logits", "gt": "mask"},
            {"name": "8px", "pred": "logits_w5", "gt": "mask8"},
        ),
        crop_tb: Sequence[int] | None = (12, 12),
    ) -> None:
        self.pairs = [dict(p) for p in pairs]
        self.crop_tb = tuple(int(v) for v in crop_tb) if crop_tb else None
        self.reset()

    def reset(self) -> None:
        self.acc = {p["name"]: [0, 0, 0, 0] for p in self.pairs}

    def update(self, preds: dict[str, Any], targets: Any, valid_mask: torch.Tensor | None = None) -> None:
        if not isinstance(targets, dict):
            targets = {"mask": targets}
        idx = None
        if valid_mask is not None:
            idx = valid_mask.to(dtype=torch.bool).nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                return
        for p in self.pairs:
            if p["pred"] not in preds or p["gt"] not in targets:
                continue
            lg, gt = preds[p["pred"]], targets[p["gt"]]
            if idx is not None:
                lg = lg.index_select(0, idx.to(lg.device))
                gt = gt.index_select(0, idx.to(gt.device))
            if lg.ndim == 4 and lg.shape[1] == 2:
                pb = lg.argmax(1) == 1
            else:
                pb = (lg.squeeze(1) if lg.ndim == 4 else lg) > 0
            gb = (gt.squeeze(1) if gt.ndim == 4 else gt).to(pb.device) >= 0.5
            if self.crop_tb:
                t, b = self.crop_tb
                pb, gb = pb[..., t: pb.shape[-2] - b, :], gb[..., t: gb.shape[-2] - b, :]
            a = self.acc[p["name"]]
            a[0] += int((pb & gb).sum())
            a[1] += int((pb & ~gb).sum())
            a[2] += int((~pb & gb).sum())
            a[3] += int(pb.numel())

    def compute(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for i, p in enumerate(self.pairs):
            tp, fp, fn, n = self.acc[p["name"]]
            iou = tp / (tp + fp + fn + 1e-7)
            out[f"iou_{p['name']}"] = float(iou)
            out[f"precision_{p['name']}"] = float(tp / (tp + fp + 1e-7))
            out[f"recall_{p['name']}"] = float(tp / (tp + fn + 1e-7))
            tn = n - tp - fp - fn
            # balanced accuracy (TriLiteNet/YOLOP "lane acc"): mean of TPR and TNR
            out[f"acc_bal_{p['name']}"] = float(0.5 * (tp / (tp + fn + 1e-7) + tn / (tn + fp + 1e-7)))
            if i == 0:
                out["iou"] = float(iou)
        return out
