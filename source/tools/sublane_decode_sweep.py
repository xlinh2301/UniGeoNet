"""Sweep SubLane decode params (thr, nms, widths) on val for a trained checkpoint (CPU ok).

usage: python tools/sublane_decode_sweep.py --config C --ckpt best.pt [--n 1000] [--out json]
"""
from __future__ import annotations

import argparse, itertools, json
from pathlib import Path

import torch

import datasets, losses, models  # noqa: F401
from core.config import load_config
from datasets import build_dataloader
from models import build_model
from models.heads.sublane_head import decode_sublane


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", default=None)
    ap.add_argument("--grid", default=None, help='JSON: {"thr":[..],"nms":[..],"w2":[..],"w8":[..]}')
    a = ap.parse_args()
    cfg = load_config(a.config, overrides=[f"dataset.{a.split}.params.max_samples={a.n}",
                                           "dataset.num_workers=4"])
    m = build_model(cfg.model)
    sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    m.load_state_dict(sd["model"], strict=True)
    m.eval()
    head = m.heads["lane"]
    dl = build_dataloader(cfg.dataset, split=a.split, expected_tasks=("lane",), batch_size_override=8)
    ap_grid = json.loads(a.grid) if a.grid else {}
    thrs = ap_grid.get("thr", [0.2, 0.3, 0.4, 0.5])
    nmss = ap_grid.get("nms", ["normal", "max3"])
    w2s = ap_grid.get("w2", [1.25, 1.5, 1.75])
    w8s = ap_grid.get("w8", [4.0, 5.0, 6.0])
    acc: dict = {}
    with torch.no_grad():
        for batch in dl:
            feats = m.backbone(batch.images)
            if isinstance(m.neck, torch.nn.ModuleList):
                for nm in m.neck:
                    feats = nm(feats)
            elif m.neck is not None:
                feats = m.neck(feats)
            head.train(True)  # raw maps only
            out = head(feats, tuple(batch.images.shape[-2:]))
            head.train(False)
            heat = torch.sigmoid(out["heat_logits"])
            t = batch.targets["lane"]
            for thr, nms in itertools.product(thrs, nmss):
                masks = decode_sublane(heat, out["offset"], out["direction"], head.stride,
                                       tuple(batch.images.shape[-2:]), w2s + w8s, thr=thr, nms=nms,
                                       render_shift=head.decode_render_shift)
                for w, gk in [(w, "mask") for w in w2s] + [(w, "mask8") for w in w8s]:
                    p = masks[w][..., 12:-12, :]
                    g = t[gk][..., 12:-12, :] >= 0.5
                    k = (gk, thr, nms, w)
                    s = acc.setdefault(k, [0, 0, 0])
                    s[0] += int((p & g).sum()); s[1] += int((p & ~g).sum()); s[2] += int((~p & g).sum())
    res = sorted(([k[0], k[1], k[2], k[3], tp / (tp + fp + fn)] for k, (tp, fp, fn) in acc.items()),
                 key=lambda r: (r[0], -r[4]))
    for gk in ("mask", "mask8"):
        rows = [r for r in res if r[0] == gk][:5]
        for r in rows:
            print(gk, "thr", r[1], r[2], "w", r[3], "iou", round(r[4], 4))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
