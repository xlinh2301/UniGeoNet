"""Point B & C Audit: Topology Metrics (Junction/Branch/Connectivity/Frag/Dup) & Empirical Offset Bound."""

from __future__ import annotations

import argparse
import copy
import datetime as _dt
import json
import shlex
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

import datasets, losses, models  # noqa: F401
from core.config import load_config
from datasets import build_dataloader
from datasets.sublane_targets import build_sublane_targets, load_lane_polylines, transform_polylines
from models import build_model
from models.heads.sublane_head import decode_sublane
from models.paper_checkpoints import load_paper_checkpoint


def _skeletonize_binary(mask_hw: np.ndarray) -> np.ndarray:
    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "thinning"):
        return cv2.ximgproc.thinning(mask_hw.astype(np.uint8) * 255) > 0
    img = (mask_hw.astype(np.uint8) > 0).astype(np.uint8) * 255
    skel = np.zeros_like(img)
    elem = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while True:
        eroded = cv2.erode(img, elem)
        temp = cv2.dilate(eroded, elem)
        temp = cv2.subtract(img, temp)
        skel = cv2.bitwise_or(skel, temp)
        img = eroded
        if cv2.countNonZero(img) == 0:
            break
    return skel > 0


def _densify_poly(p: np.ndarray, step: float = 1.5) -> np.ndarray:
    pts = [p[0]]
    for i in range(len(p) - 1):
        seg = p[i + 1] - p[i]
        L = float(np.linalg.norm(seg))
        if L <= 1e-6:
            continue
        k = max(1, int(np.ceil(L / step)))
        for s in range(1, k + 1):
            pts.append(p[i] + seg * (s / float(k)))
    return np.asarray(pts, dtype=np.float64)


def _poly_dirs(pts: np.ndarray) -> np.ndarray:
    if len(pts) < 2:
        return np.zeros_like(pts)
    d = np.empty_like(pts)
    d[1:-1] = pts[2:] - pts[:-2]
    d[0] = pts[1] - pts[0]
    d[-1] = pts[-1] - pts[-2]
    nrm = np.linalg.norm(d, axis=1, keepdims=True).clip(min=1e-6)
    return d / nrm


def _detect_topology_regions(
    polys: list[np.ndarray], h: int = 360, w: int = 640
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], list[tuple[np.ndarray, np.ndarray]]]:
    """Return (junction_mask, close_parallel_mask, isolated_mask, valid_dense_polys, close_pair_samples)."""
    junc = np.zeros((h, w), dtype=bool)
    para = np.zeros((h, w), dtype=bool)
    isol = np.zeros((h, w), dtype=bool)
    dense_list = [_densify_poly(p, 2.0) for p in polys if len(p) >= 2]
    dense_list = [p for p in dense_list if len(p) >= 2]
    if not dense_list:
        return junc, para, isol, [], []

    trees = [cKDTree(p) for p in dense_list]
    dirs = [_poly_dirs(p) for p in dense_list]
    is_para_pts = [np.zeros(len(p), dtype=bool) for p in dense_list]
    is_junc_pts = [np.zeros(len(p), dtype=bool) for p in dense_list]
    close_pairs: list[tuple[np.ndarray, np.ndarray]] = []

    for i in range(len(dense_list)):
        pi, di = dense_list[i], dirs[i]
        for j in range(i + 1, len(dense_list)):
            dists, idx = trees[j].query(pi, distance_upper_bound=10.5)
            hit = np.isfinite(dists)
            if not hit.any():
                continue
            dj = dirs[j][idx[hit]]
            ang_cos = np.abs((di[hit] * dj).sum(axis=1)).clip(0.0, 1.0)
            d_hit = dists[hit]
            # Crossing / fork: very close (<=4.5px) AND angle > 20 deg (cos < 0.94), or Y-fork endpoint
            cross_mask = (d_hit <= 4.5) & (ang_cos < 0.94)
            para_mask = (d_hit >= 2.5) & (d_hit <= 10.0) & (ang_cos >= 0.94)
            hi = np.flatnonzero(hit)
            if cross_mask.any():
                for pt in pi[hi[cross_mask]]:
                    cv2.circle(junc.view(np.uint8), (int(round(pt[0])), int(round(pt[1]))), 10, 1, -1)
                is_junc_pts[i][hi[cross_mask]] = True
            if para_mask.any():
                is_para_pts[i][hi[para_mask]] = True
                if int(para_mask.sum()) >= 6:
                    close_pairs.append((pi[hi[para_mask]], dense_list[j][idx[hi[para_mask]]]))

    for i, p in enumerate(dense_list):
        if is_para_pts[i].any():
            tmp = np.zeros((h, w), dtype=np.uint8)
            for pt in p[is_para_pts[i]]:
                cv2.circle(tmp, (int(round(pt[0])), int(round(pt[1]))), 3, 1, -1)
            para |= tmp > 0
        else:
            tmp = np.zeros((h, w), dtype=np.uint8)
            pts_int = np.round(p).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(tmp, [pts_int], False, 1, 5)
            isol |= (tmp > 0) & (~junc) & (~para)

    return junc, para, isol, dense_list, close_pairs


def _chamfer_f(pred_hw: np.ndarray, gt_hw: np.ndarray, tau: float = 2.0) -> float:
    ps = np.argwhere(_skeletonize_binary(pred_hw))
    gs = np.argwhere(_skeletonize_binary(gt_hw))
    if len(gs) == 0 and len(ps) == 0:
        return 1.0
    if len(gs) == 0 or len(ps) == 0:
        return 0.0
    dp = cKDTree(gs).query(ps)[0]
    dg = cKDTree(ps).query(gs)[0]
    prec = float((dp <= tau).mean())
    rec = float((dg <= tau).mean())
    return 2.0 * prec * rec / max(1e-8, prec + rec)


@torch.no_grad()
def evaluate_model(name: str, cfg_p: str, ckpt_p: str, mode: str, n_imgs: int | None = 1000,
                   split: str = "val", geo_thr: float = 0.55, geo_width: float = 2.5, pix_thr: float = 0.5,
                   num_workers: int | None = None) -> dict:
    """Defaults reproduce the original val protocol. ``split="test"`` evaluates the first ``n_imgs`` locked-test
    frames (``n_imgs`` None/0 = all); ``geo_width`` re-renders the geometric field at another width (e.g. 6.0)."""
    ov = ["dataset.val.params.max_samples=null", "dataset.val.params.lane_mask8=true"]
    if num_workers is not None:
        ov.append(f"dataset.num_workers={num_workers}")
    cfg = load_config(cfg_p, overrides=ov)
    if split == "test":
        cfg.dataset.test = copy.deepcopy(cfg.dataset.val)
        cfg.dataset.test.params["split"] = "test"
    model = build_model(cfg.model).cuda().eval()
    if mode == "auto":
        load_paper_checkpoint(model, ckpt_p, family="auto", strict=False)
    else:
        raw = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        model.load_state_dict(raw.get("model", raw), strict=False)
    dl = build_dataloader(cfg.dataset, split=split, expected_tasks=("lane",), batch_size_override=8)
    samples = dl.dataset.samples
    is_geo = mode == "geo"

    junc_tp = junc_fp = junc_fn = junc_gt_rec_hit = junc_gt_rec_tot = 0
    para_tp = para_fp = para_fn = 0
    para_sep_hit = para_sep_tot = 0
    dup_hit = dup_tot = 0
    n_gt_lines = n_frag_lines = 0
    conn_cov_sum = 0.0
    off_err_all, off_err_isol, off_err_complex = [], [], []
    chamfer_by_w = {w: [] for w in (2.0, 2.5, 4.0, 6.0, 8.0)} if is_geo else {}

    idx_global = 0
    for b in dl:
        imgs = b.images.cuda()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(imgs)["lane"]
        tl = b.targets["lane"]
        gt2_b = (tl["mask"] if isinstance(tl, dict) else tl)[..., 12:-12, :].numpy() >= 0.5

        if is_geo:
            heat = out["heat_logits"].sigmoid()
            off = out["offset"]
            direc = out["direction"]
            pred_b = decode_sublane(heat, off, direc, 2, (384, 640), [geo_width], thr=geo_thr, nms="normal")[geo_width][..., 12:-12, :].cpu().numpy()
            if idx_global < 400:
                ren_ws = decode_sublane(heat, off, direc, 2, (384, 640), [2.0, 2.5, 4.0, 6.0, 8.0], thr=0.55, nms="normal")
        else:
            lg = out["logits"].float()
            prob = lg.softmax(1)[:, 1:2] if lg.shape[1] == 2 else torch.sigmoid(lg)
            pred_b = (prob >= pix_thr).cpu().numpy()[..., 12:-12, :]

        for bi in range(imgs.shape[0]):
            sid = samples[idx_global][0]
            jsn_p = Path(samples[idx_global][1]).with_suffix(".json")
            idx_global += 1
            gt2 = gt2_b[bi, 0]
            pred2 = pred_b[bi, 0]

            if is_geo and idx_global <= 400:
                for w in (2.0, 2.5, 4.0, 6.0, 8.0):
                    chamfer_by_w[w].append(_chamfer_f(ren_ws[w][bi, 0, 12:-12, :].cpu().numpy(), gt2, tau=1.5))

            polys_raw = load_lane_polylines(jsn_p) if jsn_p.is_file() else []
            polys_net = transform_polylines(polys_raw, 640.0 / 1280.0, 360.0 / 720.0, 0.0, 640, False)
            junc, para, isol, dense_list, close_pairs = _detect_topology_regions(polys_net, 360, 640)

            # Offset empirical error vs discrete bound (for UniGeoNet)
            if is_geo and polys_net:
                polys_padded = [np.stack([p[:, 0], p[:, 1] + 12.0], axis=1) for p in polys_net]
                tg = build_sublane_targets(polys_padded, (384, 640), stride=2, sigma_cells=1.0, reg_radius_cells=2.0)
                h_np = heat[bi, 0].cpu().numpy()
                o_pred = off[bi].cpu().numpy()  # (2, 192, 320)
                o_gt = tg["offset"]
                rmask = (tg["reg_mask"][0] > 0.5) & (h_np >= 0.55)
                rmask[:6, :] = False; rmask[-6:, :] = False
                if rmask.any():
                    errs = np.linalg.norm(o_pred[:, rmask] - o_gt[:, rmask], axis=0) * 2.0  # px at 640x360
                    off_err_all.extend(errs.tolist())
                    ys_r, xs_r = np.nonzero(rmask)
                    for ei, (yy, xx) in enumerate(zip(ys_r, xs_r)):
                        py, px = min(359, max(0, yy * 2 - 12 + 1)), min(639, max(0, xx * 2 + 1))
                        if junc[py, px] or para[py, px]:
                            off_err_complex.append(float(errs[ei]))
                        elif isol[py, px]:
                            off_err_isol.append(float(errs[ei]))

            if junc.any():
                pred_dil = cv2.dilate(pred2.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                gt_j = gt2 & junc
                pr_j = pred2 & junc
                junc_tp += int((pr_j & gt_j).sum())
                junc_fp += int((pr_j & ~gt_j).sum())
                junc_fn += int((~pr_j & gt_j).sum())
                junc_gt_rec_hit += int((gt_j & pred_dil).sum())
                junc_gt_rec_tot += int(gt_j.sum())

            if para.any():
                gt_p = gt2 & para
                pr_p = pred2 & para
                para_tp += int((pr_p & gt_p).sum())
                para_fp += int((pr_p & ~gt_p).sum())
                para_fn += int((~pr_p & gt_p).sum())

            # Close-parallel separation & single-lane duplicate rate along normal rays
            pred_skel = _skeletonize_binary(pred2)
            for p_a, p_b in close_pairs:
                step_p = max(1, len(p_a) // 8)
                for k in range(0, len(p_a), step_p):
                    mid = 0.5 * (p_a[k] + p_b[k])
                    nvec = p_b[k] - p_a[k]
                    dist_ab = float(np.linalg.norm(nvec))
                    if dist_ab < 2.5 or dist_ab > 10.5:
                        continue
                    u = nvec / dist_ab
                    # Count separated clusters along normal ray +- (dist_ab/2 + 4px)
                    ts = np.linspace(-dist_ab * 0.5 - 3.5, dist_ab * 0.5 + 3.5, 21)
                    vals = []
                    for t in ts:
                        rx, ry = int(round(mid[0] + t * u[0])), int(round(mid[1] + t * u[1]))
                        vals.append(1 if (0 <= rx < 640 and 0 <= ry < 360 and pred2[ry, rx]) else 0)
                    # count transitions 0->1 (peaks along ray)
                    runs = sum(1 for m in range(len(vals)) if vals[m] == 1 and (m == 0 or vals[m - 1] == 0))
                    para_sep_tot += 1
                    if runs >= 2:
                        para_sep_hit += 1

            # Connectivity, Fragmentation & Duplicate rate on individual GT polylines >= 30px
            n_cc, cc_lbl = cv2.connectedComponents(pred2.astype(np.uint8), connectivity=8)
            for idx_l, p in enumerate(dense_list):
                arc_len = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
                if arc_len < 30.0:
                    continue
                n_gt_lines += 1
                # Map each GT sample point to nearest predicted pixel within 3px -> check CC IDs
                matched_ccs = []
                cov_cnt = 0
                for pt in p[::2]:
                    x0, y0 = int(round(pt[0])), int(round(pt[1]))
                    if not (0 <= x0 < 640 and 0 <= y0 < 360):
                        continue
                    patch = cc_lbl[max(0, y0 - 3) : min(360, y0 + 4), max(0, x0 - 3) : min(640, x0 + 4)]
                    nz = patch[patch > 0]
                    if len(nz) > 0:
                        cov_cnt += 1
                        matched_ccs.append(int(np.bincount(nz).argmax()))
                total_samples = max(1, len(p[::2]))
                if matched_ccs:
                    vals_cc, counts_cc = np.unique(matched_ccs, return_counts=True)
                    conn_cov_sum += float(counts_cc.max()) / float(total_samples)
                    # Fragmented if covered by >= 2 CCs each having >= 3 hits
                    big_ccs = int((counts_cc >= 3).sum())
                    if big_ccs >= 2:
                        n_frag_lines += 1
                # Duplicate check on isolated portions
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
                    if runs >= 2:
                        dup_hit += 1

        if n_imgs and idx_global >= n_imgs:
            break

    res = {
        "model": name,
        "n_imgs": idx_global,
        "junction_iou2_pct": round(100.0 * junc_tp / max(1, junc_tp + junc_fp + junc_fn), 2),
        "junction_rec3px_pct": round(100.0 * junc_gt_rec_hit / max(1, junc_gt_rec_tot), 2),
        "parallel_iou2_pct": round(100.0 * para_tp / max(1, para_tp + para_fp + para_fn), 2),
        "double_line_sep_pct": round(100.0 * para_sep_hit / max(1, para_sep_tot), 2),
        "conn_cov_pct": round(100.0 * conn_cov_sum / max(1, n_gt_lines), 2),
        "frag_rate_pct": round(100.0 * n_frag_lines / max(1, n_gt_lines), 2),
        "duplicate_rate_pct": round(100.0 * dup_hit / max(1, dup_tot), 2),
        "counts": {"gt_lines": n_gt_lines, "para_rays": para_sep_tot, "isol_rays": dup_tot, "junc_px": junc_gt_rec_tot},
    }
    if split != "val" or geo_width != 2.5 or geo_thr != 0.55 or pix_thr != 0.5:
        res["protocol"] = {"split": split, "geo_thr": geo_thr, "geo_width": geo_width, "pix_thr": pix_thr,
                           "mode": mode, "config": cfg_p, "checkpoint": ckpt_p}
    if is_geo and off_err_all:
        a_all = np.asarray(off_err_all, dtype=np.float64)
        a_iso = np.asarray(off_err_isol, dtype=np.float64) if off_err_isol else a_all
        a_cmp = np.asarray(off_err_complex, dtype=np.float64) if off_err_complex else a_all
        res["offset_rmse_px"] = {
            "overall_rmse": round(float(np.sqrt((a_all ** 2).mean())), 3),
            "overall_mean": round(float(a_all.mean()), 3),
            "isolated_rmse": round(float(np.sqrt((a_iso ** 2).mean())), 3),
            "complex_junc_para_rmse": round(float(np.sqrt((a_cmp ** 2).mean())), 3),
            "discrete_s2_bound_rmse": 0.816,
        }
        res["chamfer_f_vs_width_400"] = {str(w): round(100.0 * float(np.mean(vs)), 2) for w, vs in chamfer_by_w.items()}
    print(json.dumps(res), flush=True)
    del model
    torch.cuda.empty_cache()
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n-imgs", type=int, default=1000)
    p.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "runs/unigeonet/q1_topology_metrics.json"))
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--spec", action="append", default=[], help="Name|cfg|ckpt|mode(geo/seg/auto)")
    p.add_argument("--geo-width", type=float, default=2.5)
    p.add_argument("--geo-thr", type=float, default=0.55)
    p.add_argument("--pix-thr", type=float, default=0.5)
    p.add_argument("--num-workers", type=int, default=None)
    args = p.parse_args()
    if args.spec:
        n_arg = args.n_imgs if args.n_imgs > 0 else None
        try:
            head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                  cwd=Path(__file__).resolve().parent).stdout.strip()
        except Exception:
            head = None
        res = []
        for sp in args.spec:
            nm, cfg_p, ck_p, md = sp.split("|")
            r = evaluate_model(nm, cfg_p, ck_p, md, n_arg, split=args.split, geo_thr=args.geo_thr,
                               geo_width=args.geo_width, pix_thr=args.pix_thr, num_workers=args.num_workers)
            r["provenance"] = {"git_head": head, "cmd": " ".join(shlex.quote(a) for a in sys.argv),
                               "timestamp": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                               "split": args.split, "n_frames_requested": n_arg or "all"}
            res.append(r)
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps({"results": res}, indent=2) + "\n")
        print(f"Saved -> {args.out}", flush=True)
        return

    out = [
        evaluate_model("UniGeoNet (Canonical, 2.37M)", "configs/unigeonet.yaml",
                       str(Path(__file__).resolve().parents[2] / "runs/unigeonet/best.pt"), "geo", args.n_imgs),
        evaluate_model("TriLiteNet-Base (2.35M, 8px)", "configs/trilitenet_bdd100k_base.yaml",
                       str(Path(__file__).resolve().parents[2] / "checkpoints/trilitenet/base.pth"), "auto", args.n_imgs),
        evaluate_model("TriLiteNet-2px (2.35M)", "configs/trilitenet_2px.yaml",
                       str(Path(__file__).resolve().parents[2] / "runs/trilitenet_2px/best.pt"), "seg", args.n_imgs),
    ]
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"results": out}, indent=2) + "\n")
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
