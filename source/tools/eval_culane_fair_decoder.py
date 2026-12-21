"""Item #9: Fair CULane decoder comparison for PixelHead-Dual & TriLiteNet-2px-CoTrain.
Feeds the pixel probability map (stride-2 avg-pooled) + smoothed structure-tensor tangent + O=0
directly into the EXACT same `trace_spatial_directional` tracker used by UniGeoNet-Dual!
First calibrates scalar thr on CULane val (default 4,000-frame stratified sample or full), then evaluates CULane Test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

import datasets, losses, models  # noqa: F401
from core.config import load_config
from models.meta_arch import build_model
from tools.eval_peer_review_fast import _structure_tensor_tangent
from tools.eval_unigeo_poly import (
    _ImageEvalDataset,
    _culane_categories,
    _match_culane,
    _prf,
    _read_culane_lines,
    _unmap_polys,
    trace_spatial_directional,
)

ROOT = Path(__file__).resolve().parents[2]


def _extract_ego_prob(lane_out: dict) -> torch.Tensor:
    if "heat_ego_logits" in lane_out:
        return torch.sigmoid(lane_out["heat_ego_logits"].float())
    if "seg_ego_logits" in lane_out:
        lg = lane_out["seg_ego_logits"].float()
        return lg.softmax(1)[:, 1:2] if lg.shape[1] == 2 else lg.sigmoid()
    if "logits_ego" in lane_out:
        lg = lane_out["logits_ego"].float()
        return lg.softmax(1)[:, 1:2] if lg.shape[1] == 2 else lg.sigmoid()
    if "logits" in lane_out:
        lg = lane_out["logits"].float()
        if lg.shape[1] == 2:
            return lg.softmax(1)[:, 1:2]
        return lg.sigmoid()[:, 0:1]
    raise KeyError(f"Cannot find ego prob key in {list(lane_out.keys())}")


def _eval_split(model, items, root: Path, thrs: list[float], batch_size: int, cats: dict | None):
    ds = _ImageEvalDataset(items, aspect_mode="crop_letterbox", crop_top=130)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    agg = {t: [0, 0, 0] for t in thrs}
    cat_agg = {t: {c: [0, 0, 0] for c in (cats or {})} for t in thrs}

    with torch.no_grad():
        for imgs, rels, metas in dl:
            imgs = imgs.cuda(non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lane_out = model(imgs)["lane"]
            p_full = _extract_ego_prob(lane_out)  # (B, 1, 384, 640)
            p_s2 = F.avg_pool2d(p_full, 2, 2)
            t_s2 = _structure_tensor_tangent(p_s2[:, 0], sigma=1.2)
            o_s2 = torch.zeros_like(t_s2)

            b = imgs.shape[0]
            for i in range(b):
                rel = rels[i]
                gt_polys = _read_culane_lines((root / rel).with_suffix(".lines.txt"))
                meta = tuple(float(v) for v in metas[i].tolist())
                for t in thrs:
                    polys_net = trace_spatial_directional(
                        p_s2[i : i + 1], o_s2[i : i + 1], t_s2[i : i + 1],
                        embed=None, stride=2, thr=t, embed_weight=0.0, spline_fit=False,
                    )
                    polys_ori = _unmap_polys(polys_net, meta)
                    tp, fp, fn = _match_culane(polys_ori, gt_polys, h=590, w=1640, iou_thr=0.5)
                    agg[t][0] += tp; agg[t][1] += fp; agg[t][2] += fn
                    if cats is not None:
                        for cname, cset in cats.items():
                            if rel in cset:
                                cat_agg[t][cname][0] += tp
                                cat_agg[t][cname][1] += fp
                                cat_agg[t][cname][2] += fn
    return agg, cat_agg


def _load_list(root: Path, list_rel: str, max_samples: int = 0) -> list[tuple[str, Path]]:
    lines = (root / list_rel).read_text(encoding="utf-8").splitlines()
    items = []
    for ln in lines:
        rel = ln.strip().split()[0].lstrip("/")
        if not rel:
            continue
        img_p = root / rel
        if img_p.is_file():
            items.append((rel, img_p))
    if max_samples > 0 and max_samples < len(items):
        idx = np.linspace(0, len(items) - 1, max_samples, dtype=np.int64)
        items = [items[i] for i in idx]
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--val-max", type=int, default=2000)
    ap.add_argument("--test-max", type=int, default=0, help="0 = full 34,680 test set")
    ap.add_argument("--thrs", default="0.15,0.20,0.25,0.30,0.35,0.40,0.45")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    culane_root = ROOT / "data/culane"
    thrs = [float(x) for x in args.thrs.split(",")]
    cfg = load_config(args.config)
    model = build_model(cfg.model).cuda().eval()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck.get("model", ck), strict=False)

    print(f"[#9] {args.name}: inspecting output keys...")
    with torch.no_grad():
        dummy = torch.zeros(1, 3, 384, 640, device="cuda")
        lo = model(dummy)["lane"]
        print("  lane output keys:", {k: tuple(v.shape) for k, v in lo.items() if isinstance(v, torch.Tensor)})

    val_items = _load_list(culane_root, "list/val_gt.txt", max_samples=args.val_max)
    print(f"[#9] Calibrating on {len(val_items)} val frames across thrs={thrs}...")
    v_agg, _ = _eval_split(model, val_items, culane_root, thrs, args.batch_size, cats=None)
    v_scores = {f"{t:.2f}": _prf(*v_agg[t]) for t in thrs}
    best_t = max(thrs, key=lambda t: v_scores[f"{t:.2f}"]["F1"])
    print(f"  val best_thr={best_t:.2f} F1={v_scores[f'{best_t:.2f}']['F1']*100:.2f}%")
    for t in thrs:
        s = v_scores[f"{t:.2f}"]
        print(f"    thr={t:.2f} P={s['P']*100:.2f} R={s['R']*100:.2f} F1={s['F1']*100:.2f}")

    test_items = _load_list(culane_root, "list/test.txt", max_samples=args.test_max)
    cats = _culane_categories(culane_root)
    print(f"[#9] Evaluating {len(test_items)} test frames at frozen thr={best_t:.2f}...")
    t_agg, t_cat = _eval_split(model, test_items, culane_root, [best_t], args.batch_size, cats=cats)
    res = {
        "name": args.name,
        "decoder": "StructTensor-s2 + Normal-dir NMS + Track (exact same trace_spatial_directional as UniGeoNet-Dual)",
        "val_max": len(val_items),
        "val_sweep": v_scores,
        "frozen_thr": best_t,
        "test_max": len(test_items),
        "test_overall": _prf(*t_agg[best_t]),
        "test_categories": {c: _prf(*t_cat[best_t][c]) for c in t_cat[best_t]},
    }
    print(f"  TEST overall: P={res['test_overall']['P']*100:.2f} R={res['test_overall']['R']*100:.2f} F1={res['test_overall']['F1']*100:.2f}")
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print(f"Saved -> {out_p}")


if __name__ == "__main__":
    main()
