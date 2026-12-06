"""S0: oracle check of SubLane targets + decode on CPU.

Feeds ground-truth (heat, offset, direction) through the real decoder and measures lane IoU
against the official 2px mask and the WMD 8px mask. Validates the target/decode code and gives
the ceiling for each decode width. Also reports a no-offset oracle (centres snapped to cell
centres) to quantify what the sub-pixel offset buys.

usage: python tools/sublane_s0_oracle.py [--n 300] [--stride 2] [--out runs/sublane/S0_oracle.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from datasets.bdd100k_driving import BDD100KDrivingDataset
from models.heads.sublane_head import decode_sublane

ROOT = str(Path(__file__).resolve().parents[2])


def iou_acc(acc: dict, key: str, pred: torch.Tensor, gt: torch.Tensor, crop=(12, 12)) -> None:
    H = pred.shape[-2]
    p = pred[..., crop[0]: H - crop[1], :].bool()
    g = gt[..., crop[0]: H - crop[1], :] >= 0.5
    a = acc.setdefault(key, [0, 0, 0])
    a[0] += int((p & g).sum())
    a[1] += int((p & ~g).sum())
    a[2] += int((~p & g).sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--split", default="val")
    ap.add_argument("--shift", type=float, nargs=2, default=(0.25, 0.25))
    ap.add_argument("--out", default=f"{ROOT}/runs/sublane/S0_oracle_s{{stride}}.json")
    args = ap.parse_args()
    s = args.stride
    ds = BDD100KDrivingDataset(
        manifest_path=f"{ROOT}/manifests/bdd100k_100k_manifest.csv",
        lock_path=f"{ROOT}/manifests/bdd100k_100k.lock.json",
        data_root=f"{ROOT}/data",
        split=args.split, tasks=("lane",), image_size=(384, 640), resize_mode="stretch",
        pad_tb=(12, 12), imagenet_norm=True, lane_thickness=2, flip_prob=0.0,
        max_samples=args.n, sublane={"stride": s}, lane_mask8=True,
    )
    w2 = [0.75, 1.0, 1.25, 1.5, 2.0]
    w8 = [3.0, 4.0, 5.0, 6.0, 7.0]
    acc: dict = {}
    for i in range(len(ds)):
        t = ds[i]["targets"]["lane"]
        heat, off, dirn = t["heat"][None], t["offset"][None], t["direction"][None]
        for tag, o in (("offset", off), ("no_offset", torch.zeros_like(off))):
            masks = decode_sublane(heat, o, dirn, s, (384, 640), w2 + w8, thr=0.5, nms="normal",
                                   render_shift=args.shift)
            for w in w2:
                iou_acc(acc, f"{tag}/2px/w{w:g}", masks[w], t["mask"][None])
            for w in w8:
                iou_acc(acc, f"{tag}/8px/w{w:g}", masks[w], t["mask8"][None])
        if i % 50 == 0:
            print(f"[S0] {i}/{len(ds)}", flush=True)
    res = {k: round(tp / max(1, tp + fp + fn), 4) for k, (tp, fp, fn) in acc.items()}
    out = Path(args.out.format(stride=s))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"n": len(ds), "stride": s, "shift": list(args.shift), "iou": res}, indent=2))
    for k, v in sorted(res.items()):
        print(f"{k:28s} {v:.4f}")


if __name__ == "__main__":
    main()
