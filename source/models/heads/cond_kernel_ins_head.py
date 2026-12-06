"""CondInst-style dynamic-kernel instance segmentation head (TopoKernel T1).

Each instance gets a tiny generated network (3 x 1x1 conv) that runs over one shared
full-image mask feature F (stride 4) plus coordinates relative to the instance's
sampling location. Masks are never cropped to a box.

Train: kernels are sampled at the GT box centre (+ up to K-1 neighbouring cells that lie
inside the GT mask) on the FPN level chosen by box size.
Eval: kernels are sampled at the centre of each post-NMS detection of the det head.
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.registry import HEADS
from core.types import FeaturePyramid
from .base import BaseTaskHead

_NEIGHBOURS = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))


def _gn_conv(cin: int, cout: int, kernel: int = 3) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, padding=kernel // 2, bias=False),
        nn.GroupNorm(min(8, cout), cout),
        nn.ReLU(inplace=True),
    )


@HEADS.register("CondKernelInsHead")
class CondKernelInsHead(BaseTaskHead):
    def __init__(
        self,
        task_name: str,
        in_channels: dict[str, int],
        in_strides: dict[str, int],
        mask_stage: str = "feat_s4",
        fpn_stages: Sequence[str] = ("det_s8", "det_s16", "det_s32"),
        num_classes: int = 8,
        mask_channels: int = 16,
        controller_channels: int = 64,
        hidden_channels: int = 8,
        det_task_name: str = "det",
        max_dets: int = 100,
        max_instances_per_img: int = 50,
        max_samples_per_instance: int = 4,
        level_ranges: Sequence[float] = (64.0, 128.0),
        coord_scale: float = 64.0,
        train_mask_stride: int = 2,
        eval_mask_stride: int = 4,
    ) -> None:
        stages = (mask_stage, *fpn_stages)
        super().__init__(task_name, in_channels, in_strides, in_stages=stages)
        self.mask_stage, self.fpn_stages = mask_stage, tuple(fpn_stages)
        self.num_classes, self.det_task_name = int(num_classes), det_task_name
        self.max_dets, self.max_instances_per_img = int(max_dets), int(max_instances_per_img)
        self.max_samples_per_instance = int(max_samples_per_instance)
        self.level_ranges = tuple(float(x) for x in level_ranges)
        self.coord_scale = float(coord_scale)
        self.mask_channels, self.hidden_channels = int(mask_channels), int(hidden_channels)
        self.train_mask_stride, self.eval_mask_stride = int(train_mask_stride), int(eval_mask_stride)
        self.mask_stride = self.in_strides[mask_stage]

        self.mask_laterals = nn.ModuleDict(
            {s: nn.Conv2d(self.in_channels[s], mask_channels, 1) for s in self.fpn_stages[:2]}
        )
        self.mask_skip = nn.Conv2d(self.in_channels[mask_stage], mask_channels, 1)
        self.mask_net = nn.Sequential(_gn_conv(mask_channels, mask_channels), _gn_conv(mask_channels, mask_channels))
        self.controller_projs = nn.ModuleDict(
            {s: nn.Conv2d(self.in_channels[s], controller_channels, 1) for s in self.fpn_stages}
        )
        self.controller = nn.Sequential(
            _gn_conv(controller_channels, controller_channels),
            _gn_conv(controller_channels, controller_channels),
            nn.Conv2d(controller_channels, self.num_dynamic_params, 3, padding=1),
        )
        nn.init.normal_(self.controller[-1].weight, std=0.01)
        nn.init.zeros_(self.controller[-1].bias)

    # ------------------------------------------------------------------ dynamic head
    @property
    def _layer_dims(self) -> list[tuple[int, int]]:
        cin0 = self.mask_channels + 2
        return [(cin0, self.hidden_channels), (self.hidden_channels, self.hidden_channels), (self.hidden_channels, 1)]

    @property
    def num_dynamic_params(self) -> int:
        return sum(ci * co + co for ci, co in self._layer_dims)

    def _mask_features(self, features: FeaturePyramid) -> torch.Tensor:
        size = features[self.mask_stage].shape[-2:]
        f = self.mask_skip(features[self.mask_stage])
        for s in self.fpn_stages[:2]:
            f = f + F.interpolate(self.mask_laterals[s](features[s]), size=size, mode="bilinear", align_corners=False)
        return self.mask_net(f)

    def _run_dynamic(self, feat: torch.Tensor, params: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
        """feat (C,H,W), params (K,P), centers (K,2) in input px -> logits (K,H,W) at mask stride."""
        k, (c, h, w) = params.shape[0], feat.shape
        s = float(self.mask_stride)
        ys = (torch.arange(h, device=feat.device, dtype=feat.dtype) + 0.5) * s
        xs = (torch.arange(w, device=feat.device, dtype=feat.dtype) + 0.5) * s
        rel_x = (xs[None, None, :] - centers[:, 0, None, None].to(feat.dtype)) / self.coord_scale
        rel_y = (ys[None, :, None] - centers[:, 1, None, None].to(feat.dtype)) / self.coord_scale
        coords = torch.stack((rel_x.expand(k, h, w), rel_y.expand(k, h, w)), dim=1)
        x = torch.cat((feat[None].expand(k, -1, -1, -1), coords), dim=1).reshape(1, k * (c + 2), h, w)
        params = params.to(feat.dtype)
        off = 0
        dims = self._layer_dims
        for i, (ci, co) in enumerate(dims):
            wgt = params[:, off : off + ci * co].reshape(k * co, ci, 1, 1)
            off += ci * co
            bias = params[:, off : off + co].reshape(k * co)
            off += co
            x = F.conv2d(x, wgt, bias, groups=k)
            if i < len(dims) - 1:
                x = F.relu(x)
        return x.reshape(k, h, w)

    def _level_for(self, side: torch.Tensor) -> torch.Tensor:
        lvl = torch.zeros_like(side, dtype=torch.long)
        for t in self.level_ranges:
            lvl = lvl + (side >= t).long()
        return lvl.clamp(max=len(self.fpn_stages) - 1)

    def _gather(self, maps: list[torch.Tensor], b: int, lvl: int, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Controller params at the cells containing points xy (N,2) on level lvl -> (params, cell centres)."""
        fmap = maps[lvl][b]
        stride = float(self.in_strides[self.fpn_stages[lvl]])
        ix = (xy[:, 0] / stride).floor().long().clamp(0, fmap.shape[-1] - 1)
        iy = (xy[:, 1] / stride).floor().long().clamp(0, fmap.shape[-2] - 1)
        params = fmap[:, iy, ix].t()
        centres = torch.stack(((ix.float() + 0.5) * stride, (iy.float() + 0.5) * stride), dim=1)
        return params, centres

    # ------------------------------------------------------------------ forward
    def forward(
        self,
        features: FeaturePyramid,
        image_size: tuple[int, int],
        targets: Any = None,
        aux_inputs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        mf = self._mask_features(features)
        maps = [self.controller(self.controller_projs[s](features[s])) for s in self.fpn_stages]
        if self.training and isinstance(targets, list):
            return self._forward_train(mf, maps, image_size, targets)
        return self._forward_eval(mf, maps, image_size, aux_inputs)

    def _forward_train(self, mf, maps, image_size, targets) -> dict[str, Any]:
        out_h = image_size[0] // self.train_mask_stride
        out_w = image_size[1] // self.train_mask_stride
        logits_all, targets_all, bidx_all = [], [], []
        for b in range(mf.shape[0]):
            tgt = targets[b] if b < len(targets) and isinstance(targets[b], dict) else {}
            tb, tm = tgt.get("boxes"), tgt.get("masks")
            if tb is None or tm is None or len(tb) == 0 or len(tm) == 0:
                continue
            n_all = min(len(tb), len(tm))
            n = min(n_all, self.max_instances_per_img)
            boxes = tb[:n_all].to(mf.device).float()
            masks = tm[:n_all].to(mf.device).float()
            if n_all > n:  # keep the largest instances when capping
                keep = ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])).argsort(descending=True)[:n]
                boxes, masks = boxes[keep], masks[keep]
            centres = (boxes[:, :2] + boxes[:, 2:]) * 0.5
            levels = self._level_for((boxes[:, 2:] - boxes[:, :2]).max(dim=1).values)
            mh, mw = masks.shape[-2:]
            params_b, centres_b, inst_b = [], [], []
            for j in range(n):
                lvl = int(levels[j])
                stride = float(self.in_strides[self.fpn_stages[lvl]])
                pts = [centres[j]]
                for dy, dx in _NEIGHBOURS:
                    if len(pts) >= self.max_samples_per_instance:
                        break
                    p = centres[j] + centres.new_tensor([dx * stride, dy * stride])
                    px, py = int(p[0].clamp(0, mw - 1)), int(p[1].clamp(0, mh - 1))
                    if masks[j, py, px] > 0:
                        pts.append(p)
                pr, ce = self._gather(maps, b, lvl, torch.stack(pts))
                params_b.append(pr)
                centres_b.append(ce)
                inst_b.extend([j] * len(pts))
            logits = self._run_dynamic(mf[b], torch.cat(params_b), torch.cat(centres_b))
            logits = F.interpolate(logits[:, None], size=(out_h, out_w), mode="bilinear", align_corners=False)[:, 0]
            gt = F.interpolate(masks[:, None], size=(out_h, out_w), mode="bilinear", align_corners=False)[:, 0]
            gt = (gt >= 0.5).to(logits.dtype)
            idx = torch.as_tensor(inst_b, device=mf.device)
            logits_all.append(logits)
            targets_all.append(gt.index_select(0, idx))
            bidx_all.append(torch.full((len(inst_b),), b, device=mf.device, dtype=torch.long))
        if logits_all:
            ml, mt, bi = torch.cat(logits_all), torch.cat(targets_all), torch.cat(bidx_all)
        else:  # keep the graph connected on batches without masks
            anchor = (mf.sum() + sum(m.sum() for m in maps)) * 0.0
            ml = mf.new_zeros((0, out_h, out_w)) + anchor
            mt = ml.detach()
            bi = torch.zeros(0, device=mf.device, dtype=torch.long)
        return {"train_mask_logits": ml, "train_mask_targets": mt, "roi_batch_idx": bi}

    @torch.no_grad()
    def _forward_eval(self, mf, maps, image_size, aux_inputs) -> dict[str, Any]:
        det = (aux_inputs or {}).get(self.det_task_name, {}) or {}
        proposals = det.get("proposals", []) if isinstance(det, dict) else []
        out_h = image_size[0] // self.eval_mask_stride
        out_w = image_size[1] // self.eval_mask_stride
        masks, boxes, labels, scores, bidx = [], [], [], [], []
        for b in range(mf.shape[0]):
            prop = proposals[b] if b < len(proposals) else {}
            pb = prop.get("boxes")
            if pb is None or len(pb) == 0:
                continue
            pb = pb[: self.max_dets].to(mf.device).float()
            pl = prop.get("labels", torch.zeros(len(pb), dtype=torch.long))[: len(pb)].to(mf.device).long()
            ps = prop.get("scores", torch.ones(len(pb)))[: len(pb)].to(mf.device).float()
            centres = (pb[:, :2] + pb[:, 2:]) * 0.5
            levels = self._level_for((pb[:, 2:] - pb[:, :2]).max(dim=1).values)
            params = mf.new_zeros((len(pb), self.num_dynamic_params))
            cell_c = mf.new_zeros((len(pb), 2))
            for lvl in range(len(self.fpn_stages)):
                sel = (levels == lvl).nonzero(as_tuple=True)[0]
                if sel.numel():
                    pr, ce = self._gather(maps, b, lvl, centres[sel])
                    params[sel] = pr.to(params.dtype)
                    cell_c[sel] = ce.to(cell_c.dtype)
            logits = self._run_dynamic(mf[b], params, cell_c)
            if logits.shape[-2:] != (out_h, out_w):
                logits = F.interpolate(logits[:, None], size=(out_h, out_w), mode="bilinear", align_corners=False)[:, 0]
            masks.append(logits)
            boxes.append(pb)
            labels.append(pl)
            scores.append(ps)
            bidx.append(torch.full((len(pb),), b, device=mf.device, dtype=torch.long))
        if not masks:
            return {
                "full_mask_logits": mf.new_zeros((0, out_h, out_w)),
                "roi_boxes": mf.new_zeros((0, 4)),
                "roi_labels": torch.zeros(0, device=mf.device, dtype=torch.long),
                "roi_scores": mf.new_zeros((0,)),
                "roi_batch_idx": torch.zeros(0, device=mf.device, dtype=torch.long),
            }
        return {
            "full_mask_logits": torch.cat(masks),
            "roi_boxes": torch.cat(boxes),
            "roi_labels": torch.cat(labels),
            "roi_scores": torch.cat(scores),
            "roi_batch_idx": torch.cat(bidx),
        }
