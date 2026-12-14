"""P1.3 fair double-line protocol on BDD100K (revision).

For every model, one forward pass per frame, then three mask variants are scored with identical topology code:
  raw   : the model's default output (geo: Normal-NMS render at w=2.5 px, tau=0.55; pixel: prob>=0.5)
  w6    : (geo only) the same field rendered at w=6.0 px (the 8 px protocol width)
  skel2 : every model's raw mask thinned to a 1-px skeleton (skimage) and dilated to a common 2-px width
Double-line separation is evaluated for a sweep of GT pair-distance ranges x |cos| thresholds; duplicate rate and
fragmentation (same definitions as eval_topology_metrics.py) are reported per variant.
Pair definition replicates eval_topology_metrics._detect_topology_regions for the default cell ([2.5,10], cos>=0.94).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import shlex
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

import datasets, losses, models  # noqa: F401
from core.config import load_config
from datasets import build_dataloader
from datasets.sublane_targets import load_lane_polylines, transform_polylines
from models import build_model
from models.heads.sublane_head import decode_sublane
from models.paper_checkpoints import load_paper_checkpoint
from tools.eval_topology_metrics import _densify_poly, _detect_topology_regions, _poly_dirs

D_RANGES = [(2.5, 10.0), (4.0, 12.0), (6.0, 16.0)]
COS_THRS = [0.90, 0.94, 0.97]
CELLS = [(dr, c) for dr in D_RANGES for c in COS_THRS]


def _cell_key(dr, c) -> str:
    return f"d{dr[0]:g}-{dr[1]:g}_cos{c:.2f}"


def _pairs_all_cells(dense_list, trees, dirs):
    """Return {cell: [(pts_a, pts_b), ...]} using one KD query per polyline pair (bound = max d_hi)."""
    out = {cell: [] for cell in CELLS}
    dmax_all = max(d[1] for d in D_RANGES)
    for i in range(len(dense_list)):
        pi, di = dense_list[i], dirs[i]
        for j in range(i + 1, len(dense_list)):
            dists, idx = trees[j].query(pi, distance_upper_bound=dmax_all + 0.5)
            hit = np.isfinite(dists)
            if not hit.any():
                continue
            hi = np.flatnonzero(hit)
            cosv = np.abs((di[hit] * dirs[j][idx[hit]]).sum(axis=1)).clip(0.0, 1.0)
            dh = dists[hit]
            for (dr, c) in CELLS:
                m = (dh >= dr[0]) & (dh <= dr[1]) & (cosv >= c)
                if int(m.sum()) >= 6:
                    out[(dr, c)].append((pi[hi[m]], dense_list[j][idx[hi[m]]]))
    return out


def _sep_counts(pred, pairs, dr):
    hit = tot = 0
    for p_a, p_b in pairs:
        step_p = max(1, len(p_a) // 8)
        for k in range(0, len(p_a), step_p):
            mid = 0.5 * (p_a[k] + p_b[k])
            nvec = p_b[k] - p_a[k]
            dist_ab = float(np.linalg.norm(nvec))
            if dist_ab < dr[0] or dist_ab > dr[1] + 0.5:
                continue
            u = nvec / dist_ab
            ts = np.linspace(-dist_ab * 0.5 - 3.5, dist_ab * 0.5 + 3.5, 21)
            vals = []
            for t in ts:
                rx, ry = int(round(mid[0] + t * u[0])), int(round(mid[1] + t * u[1]))
                vals.append(1 if (0 <= rx < 640 and 0 <= ry < 360 and pred[ry, rx]) else 0)
            runs = sum(1 for m in range(len(vals)) if vals[m] == 1 and (m == 0 or vals[m - 1] == 0))
            tot += 1
            hit += int(runs >= 2)
    return hit, tot


def _frag_dup(pred, dense_list, isol):
    """Fragmentation / duplicate counts, copied from eval_topology_metrics (same definitions)."""
    pred_skel = skeletonize(pred) if pred.any() else pred.astype(bool)
    n_lines = n_frag = dup_hit = dup_tot = 0
    n_cc, cc_lbl = cv2.connectedComponents(pred.astype(np.uint8), connectivity=8)
    for p in dense_list:
        arc_len = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
        if arc_len < 30.0:
            continue
        n_lines += 1
        matched = []
        for pt in p[::2]:
            x0, y0 = int(round(pt[0])), int(round(pt[1]))
            if not (0 <= x0 < 640 and 0 <= y0 < 360):
                continue
            patch = cc_lbl[max(0, y0 - 3): min(360, y0 + 4), max(0, x0 - 3): min(640, x0 + 4)]
            nz = patch[patch > 0]
            if len(nz) > 0:
                matched.append(int(np.bincount(nz).argmax()))
        if matched:
            _, counts_cc = np.unique(matched, return_counts=True)
            if int((counts_cc >= 3).sum()) >= 2:
                n_frag += 1
        dvec = _poly_dirs(p)
        for k in range(2, len(p) - 2, max(2, len(p) // 6)):
            x0, y0 = int(round(p[k][0])), int(round(p[k][1]))
            if not (0 <= x0 < 640 and 0 <= y0 < 360) or not isol[y0, x0]:
                continue
            nx, ny = -dvec[k][1], dvec[k][0]
            vals = []
            for t in np.linspace(-5.0, 5.0, 17):
                rx, ry = int(round(p[k][0] + t * nx)), int(round(p[k][1] + t * ny))
                vals.append(1 if (0 <= rx < 640 and 0 <= ry < 360 and pred_skel[ry, rx]) else 0)
            runs = sum(1 for m in range(len(vals)) if vals[m] == 1 and (m == 0 or vals[m - 1] == 0))
            dup_tot += 1
            dup_hit += int(runs >= 2)
    return n_lines, n_frag, dup_hit, dup_tot


def _skel2(mask: np.ndarray) -> np.ndarray:
    sk = skeletonize(mask) if mask.any() else mask.astype(bool)
    return cv2.dilate(sk.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0


@torch.no_grad()
def eval_model(name, cfg_p, ckpt_p, mode, n_imgs, split, geo_thr, num_workers, bs):
    cfg = load_config(cfg_p, overrides=["dataset.val.params.max_samples=null", "dataset.val.params.lane_mask8=true",
                                        f"dataset.num_workers={num_workers}"])
    if split == "test":
        import copy
        cfg.dataset.test = copy.deepcopy(cfg.dataset.val)
        cfg.dataset.test.params["split"] = "test"
    model = build_model(cfg.model).cuda().eval()
    if mode == "auto":
        load_paper_checkpoint(model, ckpt_p, family="auto", strict=False)
    else:
        raw = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        model.load_state_dict(raw.get("model", raw), strict=False)
    dl = build_dataloader(cfg.dataset, split=split, expected_tasks=("lane",), batch_size_override=bs)
    samples = dl.dataset.samples
    is_geo = mode == "geo"
    variants = ["raw", "w6", "skel2"] if is_geo else ["raw", "skel2"]
    acc = {v: {"sep": {_cell_key(*c): [0, 0] for c in CELLS}, "frag": [0, 0], "dup": [0, 0]} for v in variants}
    idx = 0
    for b in dl:
        imgs = b.images.cuda()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(imgs)["lane"]
        if is_geo:
            ren = decode_sublane(out["heat_logits"].sigmoid(), out["offset"], out["direction"], 2, (384, 640),
                                 [2.5, 6.0], thr=geo_thr, nms="normal")
            raw_b = ren[2.5][..., 12:-12, :].cpu().numpy()[:, 0]
            w6_b = ren[6.0][..., 12:-12, :].cpu().numpy()[:, 0]
        else:
            lg = out["logits"].float()
            prob = lg.softmax(1)[:, 1:2] if lg.shape[1] == 2 else torch.sigmoid(lg)
            raw_b = (prob >= 0.5).cpu().numpy()[..., 12:-12, :][:, 0]
            w6_b = None
        for bi in range(imgs.shape[0]):
            jsn_p = Path(samples[idx][1]).with_suffix(".json")
            idx += 1
            polys_raw = load_lane_polylines(jsn_p) if jsn_p.is_file() else []
            polys_net = transform_polylines(polys_raw, 640.0 / 1280.0, 360.0 / 720.0, 0.0, 640, False)
            _, _, isol, dense_list, _ = _detect_topology_regions(polys_net, 360, 640)
            if dense_list:
                trees = [cKDTree(p) for p in dense_list]
                dirs = [_poly_dirs(p) for p in dense_list]
                pairs = _pairs_all_cells(dense_list, trees, dirs)
            else:
                pairs = {c: [] for c in CELLS}
            masks = {"raw": raw_b[bi].astype(bool), "skel2": _skel2(raw_b[bi].astype(bool))}
            if is_geo:
                masks["w6"] = w6_b[bi].astype(bool)
            for v in variants:
                for (dr, c) in CELLS:
                    h, t = _sep_counts(masks[v], pairs[(dr, c)], dr)
                    a = acc[v]["sep"][_cell_key(dr, c)]
                    a[0] += h; a[1] += t
                nl, nf, dh, dt = _frag_dup(masks[v], dense_list, isol)
                acc[v]["frag"][0] += nf; acc[v]["frag"][1] += nl
                acc[v]["dup"][0] += dh; acc[v]["dup"][1] += dt
        if n_imgs and idx >= n_imgs:
            break
    res = {"model": name, "mode": mode, "n_frames": idx, "config": cfg_p, "checkpoint": ckpt_p, "variants": {}}
    for v in variants:
        a = acc[v]
        res["variants"][v] = {
            "double_line_sep_pct": {k: {"pct": round(100.0 * h / max(1, t), 2), "hit": h, "rays": t}
                                    for k, (h, t) in a["sep"].items()},
            "frag_rate_pct": round(100.0 * a["frag"][0] / max(1, a["frag"][1]), 2),
            "duplicate_rate_pct": round(100.0 * a["dup"][0] / max(1, a["dup"][1]), 2),
            "counts": {"gt_lines": a["frag"][1], "frag_lines": a["frag"][0],
                       "dup_rays": a["dup"][1], "dup_hits": a["dup"][0]},
        }
    print(json.dumps({k: (v if k != "variants" else {vv: {"default": res["variants"][vv]["double_line_sep_pct"][_cell_key((2.5, 10.0), 0.94)]["pct"],
                                                          "frag": res["variants"][vv]["frag_rate_pct"],
                                                          "dup": res["variants"][vv]["duplicate_rate_pct"]} for vv in variants})
                      for k, v in res.items()}), flush=True)
    del model
    torch.cuda.empty_cache()
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--n-imgs", type=int, default=2000)
    p.add_argument("--spec", action="append", required=True, help="Name|cfg|ckpt|mode(geo/seg/auto)")
    p.add_argument("--geo-thr", type=float, default=0.55)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parent).stdout.strip()
    except Exception:
        head = None
    prov = {"git_head": head, "cmd": " ".join(shlex.quote(x) for x in sys.argv),
            "timestamp": _dt.datetime.now().astimezone().isoformat(timespec="seconds"), "split": a.split,
            "n_frames_requested": a.n_imgs or "all", "geo_thr": a.geo_thr, "pix_thr": 0.5,
            "tau_source": "fixed paper defaults (geo tau=0.55, pixel p>=0.5); no per-split calibration",
            "d_ranges_px": D_RANGES, "cos_thrs": COS_THRS, "skel2": "skimage skeletonize -> 2x2 dilate"}
    res = []
    for sp in a.spec:
        nm, cfg_p, ck_p, md = sp.split("|")
        res.append(eval_model(nm, cfg_p, ck_p, md, a.n_imgs, a.split, a.geo_thr, a.num_workers, a.batch_size))
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"provenance": prov, "results": res}, indent=2) + "\n")
    print(f"Saved -> {a.out}")


if __name__ == "__main__":
    main()
