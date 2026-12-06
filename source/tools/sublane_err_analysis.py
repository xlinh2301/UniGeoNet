"""FP/FN distance analysis for a SubLane checkpoint at 2px (CPU ok).

For each FP pixel: distance to nearest GT lane pixel; for each FN pixel: distance to nearest pred pixel.
Also counts images with empty GT but predictions (possible missing labels) and per-image IoU spread.

usage: python tools/sublane_err_analysis.py --config C --ckpt best.pt [--n 500] [--thr 0.5] [--w 2.5]
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

import datasets, losses, models  # noqa: F401
from core.config import load_config
from datasets import build_dataloader
from models import build_model
from models.heads.sublane_head import decode_sublane

BINS = [0, 1, 2, 4, 8, 16, 1e9]


def hist(d: np.ndarray) -> list[int]:
    return [int(((d > lo) & (d <= hi)).sum()) if lo > 0 else int((d <= hi).sum())
            for lo, hi in zip(BINS[:-1], BINS[1:])]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--split", default="val")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--w", type=float, default=2.5)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config, overrides=[f"dataset.{a.split}.params.max_samples={a.n}", "dataset.num_workers=4"])
    m = build_model(cfg.model)
    m.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"], strict=True)
    m.eval()
    head = m.heads["lane"]
    dl = build_dataloader(cfg.dataset, split=a.split, expected_tasks=("lane",), batch_size_override=8)
    fp_h = np.zeros(len(BINS) - 1, np.int64); fn_h = np.zeros_like(fp_h)
    tp_tot = 0; img_iou = []; empty_gt_pred = 0; empty_gt = 0; fp_on_empty = 0
    with torch.no_grad():
        for batch in dl:
            feats = m.backbone(batch.images)
            if isinstance(m.neck, torch.nn.ModuleList):
                for nm in m.neck:
                    feats = nm(feats)
            elif m.neck is not None:
                feats = m.neck(feats)
            head.train(True)
            out = head(feats, tuple(batch.images.shape[-2:]))
            head.train(False)
            masks = decode_sublane(torch.sigmoid(out["heat_logits"]), out["offset"], out["direction"], head.stride,
                                   tuple(batch.images.shape[-2:]), [a.w], thr=a.thr, nms="normal",
                                   render_shift=getattr(head, "decode_render_shift", (0.25, 0.25)))
            P = masks[a.w][..., 12:-12, :].cpu().numpy().astype(bool)
            G = (batch.targets["lane"]["mask"][..., 12:-12, :] >= 0.5).cpu().numpy()
            P = P.reshape(-1, *P.shape[-2:]); G = G.reshape(-1, *G.shape[-2:])
            for p, g in zip(P, G):
                tp = int((p & g).sum()); fp = p & ~g; fn = g & ~p
                tp_tot += tp
                if not g.any():
                    empty_gt += 1
                    if p.any():
                        empty_gt_pred += 1; fp_on_empty += int(p.sum())
                    fp_h[-1] += int(p.sum())
                    continue
                img_iou.append(tp / max(1, int((p | g).sum())))
                fp_h += hist(distance_transform_edt(~g)[fp])
                fn_h += hist(distance_transform_edt(~p)[fn] if p.any() else np.full(int(fn.sum()), 1e8))
    labels = [f"<={BINS[1]}"] + [f"({lo},{hi}]" for lo, hi in zip(BINS[1:-2], BINS[2:-1])] + [f">{BINS[-2]}"]
    iou = np.array(img_iou)
    res = {
        "n_img": len(img_iou) + empty_gt, "thr": a.thr, "w": a.w, "tp": tp_tot,
        "fp_dist_to_gt": dict(zip(labels, fp_h.tolist())), "fn_dist_to_pred": dict(zip(labels, fn_h.tolist())),
        "fp_frac": (fp_h / max(1, fp_h.sum())).round(3).tolist(), "fn_frac": (fn_h / max(1, fn_h.sum())).round(3).tolist(),
        "empty_gt_imgs": empty_gt, "empty_gt_with_pred": empty_gt_pred, "fp_px_on_empty_gt": fp_on_empty,
        "img_iou_quantiles": dict(zip(["p10", "p25", "p50", "p75", "p90"], np.quantile(iou, [.1, .25, .5, .75, .9]).round(3).tolist())),
    }
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
