"""Fairness check: tune a seg-head lane baseline's probability threshold (+ optional dilation) on val,
then apply the best setting to test. Mirrors the decode tuning given to SubLane.

usage: python tools/seg_lane_thr_sweep.py --config C --ckpt best.pt --gt mask|mask8 [--n 1000]
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

import torch
import torch.nn.functional as F

import datasets, losses, models  # noqa: F401
from core.config import load_config
from datasets import build_dataloader
from models import build_model

THRS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
DIL = [0, 1, 2, 3]


def run(cfg, m, split, n, gt_key, grid):
    over = [f"dataset.{split}.params.lane_mask8=true"]
    if n:
        over.append(f"dataset.{split}.params.max_samples={n}")
    dl = build_dataloader(cfg.dataset, split=split, expected_tasks=("lane",), batch_size_override=8)
    acc = {g: [0, 0, 0] for g in grid}
    dev = next(m.parameters()).device
    with torch.no_grad():
        for b in dl:
            out = m(b.images.to(dev))["lane"]["logits"].float()
            p = out.softmax(1)[:, 1:2] if out.shape[1] == 2 else torch.sigmoid(out)
            t = b.targets["lane"]
            g = (t[gt_key] if isinstance(t, dict) else t).to(dev)[..., 12:-12, :] >= 0.5
            for thr, d in grid:
                pb = (p >= thr).float()
                if d:
                    pb = F.max_pool2d(pb, 2 * d + 1, 1, d)
                pb = pb.bool()[..., 12:-12, :]
                a = acc[(thr, d)]
                a[0] += int((pb & g).sum()); a[1] += int((pb & ~g).sum()); a[2] += int((~pb & g).sum())
    return {k: tp / (tp + fp + fn) for k, (tp, fp, fn) in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--gt", default="mask"); ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config, overrides=["dataset.num_workers=4", f"dataset.val.params.max_samples={a.n}",
                                           "dataset.val.params.lane_mask8=true", "dataset.test.params.lane_mask8=true"])
    m = build_model(cfg.model)
    m.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"], strict=True)
    m = m.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    grid = [(t, d) for t in THRS for d in DIL]
    val = run(cfg, m, "val", a.n, a.gt, grid)
    best = max(val, key=val.get)
    default = val[(0.5, 0)]
    test = run(cfg, m, "test", None, a.gt, [best, (0.5, 0)])
    res = {"gt": a.gt, "val_default": default, "val_best": val[best], "best": list(best),
           "test_default": test[(0.5, 0)], "test_best": test[best]}
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
