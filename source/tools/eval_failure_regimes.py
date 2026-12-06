"""Point 2.5 Audit: Quantitative Failure-Regime & Scene-Difficulty Breakdown on Full BDD100K Val (9,996)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

import datasets, losses, models  # noqa: F401
from core.config import load_config
from datasets import build_dataloader
from datasets.sublane_targets import load_lane_polylines
from models import build_model
from models.heads.sublane_head import decode_sublane


@torch.no_grad()
def main() -> None:
    cfg = load_config(
        "configs/unigeonet.yaml",
        overrides=["dataset.val.params.max_samples=null", "dataset.val.params.lane_mask8=true"],
    )
    dl = build_dataloader(cfg.dataset, split="val", expected_tasks=("lane",), batch_size_override=16)
    samples = dl.dataset.samples

    model = build_model(cfg.model).cuda().eval()
    raw = torch.load(
        str(Path(__file__).resolve().parents[2] / "runs/unigeonet/best.pt"),
        map_location="cpu",
        weights_only=False,
    )
    model.load_state_dict(raw.get("model", raw), strict=False)

    buckets = {k: {"tp": 0, "fp": 0, "fn": 0, "n": 0, "ious": []} for k in ("all", "empty_gt", "daytime", "night", "rainy", "sparse_le3", "dense_ge6")}
    empty_fp_frames = 0
    low_iou_frames = 0  # IoU < 0.15 among non-empty GT frames

    idx = 0
    for b in dl:
        imgs = b.images.cuda()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(imgs)["lane"]
        pred = decode_sublane(
            out["heat_logits"].sigmoid(), out["offset"], out["direction"],
            2, (384, 640), [2.5], thr=0.55, nms="normal",
        )[2.5][..., 12:-12, :].cpu().numpy()
        gt = b.targets["lane"]["mask"][..., 12:-12, :].numpy() >= 0.5

        for bi in range(imgs.shape[0]):
            jsn_p = Path(samples[idx][1]).with_suffix(".json")
            idx += 1
            data = json.loads(jsn_p.read_text(encoding="utf-8")) if jsn_p.is_file() else {}
            attrs = data.get("attributes") or {}
            tod = str(attrs.get("timeofday", "")).lower()
            wth = str(attrs.get("weather", "")).lower()
            n_lanes = len(load_lane_polylines(jsn_p)) if jsn_p.is_file() else 0

            p, g = pred[bi, 0], gt[bi, 0]
            tp = int((p & g).sum()); fp = int((p & ~g).sum()); fn = int((~p & g).sum())
            has_gt = bool(g.any())
            iou = tp / max(1, tp + fp + fn) if has_gt else (1.0 if fp == 0 else 0.0)

            tags = ["all"]
            if not has_gt:
                tags.append("empty_gt")
                if fp > 0:
                    empty_fp_frames += 1
            else:
                if iou < 0.15:
                    low_iou_frames += 1
                if tod == "daytime":
                    tags.append("daytime")
                elif tod == "night":
                    tags.append("night")
                if wth == "rainy":
                    tags.append("rainy")
                if n_lanes <= 3:
                    tags.append("sparse_le3")
                elif n_lanes >= 6:
                    tags.append("dense_ge6")

            for t in tags:
                buckets[t]["tp"] += tp
                buckets[t]["fp"] += fp
                buckets[t]["fn"] += fn
                buckets[t]["n"] += 1
                buckets[t]["ious"].append(iou)

    summary = {}
    for k, v in buckets.items():
        iou_micro = 100.0 * v["tp"] / max(1, v["tp"] + v["fp"] + v["fn"])
        arr = np.asarray(v["ious"], dtype=np.float64)
        summary[k] = {
            "n": v["n"],
            "micro_iou2_pct": round(iou_micro, 2),
            "median_iou2_pct": round(float(np.median(arr) * 100.0), 2) if len(arr) else None,
            "avg_fp_px_per_frame": round(v["fp"] / max(1, v["n"]), 1),
        }
    n_non_empty = buckets["all"]["n"] - buckets["empty_gt"]["n"]
    summary["empty_gt_fp_frame_pct"] = round(100.0 * empty_fp_frames / max(1, buckets["empty_gt"]["n"]), 2)
    summary["low_iou_lt15_frame_pct"] = round(100.0 * low_iou_frames / max(1, n_non_empty), 2)

    out_p = Path(__file__).resolve().parents[2] / "runs/unigeonet/q1_failure_regimes.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
