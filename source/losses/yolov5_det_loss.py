"""YOLOv5/YOLOP-style anchor loss matching YOLODetectHead's decode (wh = (2*sigmoid)^2 * anchor).

The legacy ``YOLODetLoss`` assigns every GT to anchor 0 only and scales wh by the stride, which does
not match the head's anchor-based decode; fine-tuning the paper TriLiteNet checkpoint with it collapses
detection (val AP50 69 -> 0.3, observed 01/12). This loss reproduces the YOLOv5 recipe used by
YOLOP/TriLiteNet: ratio-based anchor matching (anchor_t), centre + 2 neighbour cells, CIoU box loss,
IoU-valued objectness with per-level balance, class BCE on positives only.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torchvision.ops import box_iou, complete_box_iou_loss

from core.registry import LOSSES

from .base import BaseTaskLoss


@LOSSES.register("YOLOv5DetLoss")
class YOLOv5DetLoss(BaseTaskLoss):
    def __init__(self, cls_weight: float = 0.5, obj_weight: float = 1.0, box_weight: float = 0.05,
                 anchor_t: float = 4.0, balance: tuple[float, ...] = (4.0, 1.0, 0.4),
                 scale_by_batch: bool = False) -> None:
        super().__init__()
        self.cls_weight, self.obj_weight, self.box_weight = float(cls_weight), float(obj_weight), float(box_weight)
        self.anchor_t = float(anchor_t)
        self.balance = tuple(float(b) for b in balance)
        self.scale_by_batch = bool(scale_by_batch)

    def forward(self, preds: dict[str, Any], targets: Any) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        raw: list[torch.Tensor] = preds["raw_preds"]
        strides: list[int] = preds["strides"]
        anchors_px: torch.Tensor = preds["anchors_px"]  # (L, na, 2)
        dev = raw[0].device
        # gather all GTs: (N, 6) = [b, cls, x1, y1, x2, y2]
        rows = []
        if isinstance(targets, list):
            for b, t in enumerate(targets):
                if isinstance(t, dict) and t.get("boxes") is not None and len(t["boxes"]):
                    bx = t["boxes"].to(dev, torch.float32)
                    lb = t["labels"].to(dev, torch.float32).view(-1, 1)
                    rows.append(torch.cat([torch.full_like(lb, float(b)), lb, bx], 1))
        gts = torch.cat(rows) if rows else torch.zeros((0, 6), device=dev)

        l_box = raw[0].new_zeros((), dtype=torch.float32)
        l_obj = raw[0].new_zeros((), dtype=torch.float32)
        l_cls = raw[0].new_zeros((), dtype=torch.float32)
        n_box = 0
        off = torch.tensor([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1]], device=dev, dtype=torch.float32) * 0.5
        for li, (p, stride) in enumerate(zip(raw, strides)):
            p = p.float()
            bsz, na, ny, nx, no = p.shape
            tobj = torch.zeros((bsz, na, ny, nx), device=dev)
            if len(gts):
                anc = anchors_px[li].to(dev, torch.float32)  # (na, 2) px
                cxy = 0.5 * (gts[:, 2:4] + gts[:, 4:6]) / stride  # grid units
                wh = (gts[:, 4:6] - gts[:, 2:4]).clamp_min(1e-3)
                r = wh[None] / anc[:, None]  # (na, N, 2)
                match = torch.max(r, 1.0 / r).max(2).values < self.anchor_t  # (na, N)
                ai, gi = match.nonzero(as_tuple=True)
                g = cxy[gi]
                gxi = torch.tensor([nx, ny], device=dev, dtype=torch.float32) - g
                j, k = ((g % 1 < 0.5) & (g > 1)).T
                l, m = ((gxi % 1 < 0.5) & (gxi > 1)).T
                sel = torch.stack([torch.ones_like(j), j, k, l, m])  # (5, M)
                ai5 = ai.repeat(5, 1)[sel]
                gi5 = gi.repeat(5, 1)[sel]
                g5 = g.repeat(5, 1, 1)[sel]
                o5 = (torch.zeros_like(g)[None] + off[:, None])[sel]
                ij = (g5 - o5).long()
                ii = ij[:, 0].clamp(0, nx - 1)
                jj = ij[:, 1].clamp(0, ny - 1)
                bidx = gts[gi5, 0].long()
                keep = bidx < bsz
                ai5, gi5, ii, jj, bidx = ai5[keep], gi5[keep], ii[keep], jj[keep], bidx[keep]
                if len(gi5):
                    ps = p[bidx, ai5, jj, ii]  # (P, no)
                    pxy = (ps[:, 0:2].sigmoid() * 2 - 0.5 + torch.stack([ii, jj], 1).float()) * stride
                    pwh = (ps[:, 2:4].sigmoid() * 2) ** 2 * anc[ai5]
                    pbox = torch.cat([pxy - pwh / 2, pxy + pwh / 2], 1)
                    tbox = gts[gi5, 2:6]
                    l_box = l_box + complete_box_iou_loss(pbox, tbox, reduction="mean")
                    iou = torch.diagonal(box_iou(pbox.detach(), tbox)).clamp(0)
                    tobj[bidx, ai5, jj, ii] = iou
                    if no > 6:
                        tc = torch.zeros_like(ps[:, 5:])
                        tc[torch.arange(len(gi5), device=dev), gts[gi5, 1].long().clamp(0, no - 6)] = 1.0
                        l_cls = l_cls + F.binary_cross_entropy_with_logits(ps[:, 5:], tc)
                    n_box += len(gi5)
            bal = self.balance[li] if li < len(self.balance) else 1.0
            l_obj = l_obj + bal * F.binary_cross_entropy_with_logits(p[..., 4], tobj)
        total = self.box_weight * l_box + self.obj_weight * l_obj + self.cls_weight * l_cls
        if self.scale_by_batch:
            total = total * raw[0].shape[0]
        return total, {"box": l_box.detach(), "obj": l_obj.detach(), "cls": l_cls.detach()}
