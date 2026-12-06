"""Reviewer Q3.2 & delta_r Audit: Float-Bezier Centerline Error, Causal 5-Rung Ablation & Ridge-Peak Offset RMSE."""

from __future__ import annotations

import argparse
import json
import math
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
from models.heads.sublane_head import decode_sublane, render_segments, sublane_peaks


def _densify_poly(p: np.ndarray, step: float = 0.5) -> np.ndarray:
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


def _skeletonize(mask_hw: np.ndarray) -> np.ndarray:
    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "thinning"):
        return cv2.ximgproc.thinning(mask_hw.astype(np.uint8) * 255) > 0
    img = (mask_hw.astype(np.uint8) > 0).astype(np.uint8) * 255
    skel = np.zeros_like(img)
    elem = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while True:
        er = cv2.erode(img, elem)
        tmp = cv2.subtract(img, cv2.dilate(er, elem))
        skel = cv2.bitwise_or(skel, tmp)
        img = er
        if cv2.countNonZero(img) == 0:
            break
    return skel > 0


def _dense_gt_pts(polys_raw: list[np.ndarray]) -> np.ndarray:
    """Convert raw 1280x720 polylines -> float 640x360 active zone (align_corners=False convention)."""
    polys_net = transform_polylines(polys_raw, 640.0 / 1280.0, 360.0 / 720.0, 0.0, 640, False)
    if not polys_net:
        return np.zeros((0, 2), dtype=np.float64)
    chunks = [_densify_poly(p, 0.5) for p in polys_net if len(p) >= 2]
    return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 2), dtype=np.float64)


def _centerline_metrics(pred_xy_360: np.ndarray, gt_xy_360: np.ndarray, tau: float = 1.5) -> dict[str, float]:
    """Direct continuous centerline localization error (px at 640x360) against float Bezier GT."""
    if len(gt_xy_360) == 0 or len(pred_xy_360) == 0:
        return {"mean_err": float("nan"), "rmse": float("nan"), "prec": 0.0, "rec": 0.0, "cf": 0.0}
    dp = cKDTree(gt_xy_360).query(pred_xy_360)[0]
    dg = cKDTree(pred_xy_360).query(gt_xy_360)[0]
    prec = float((dp <= tau).mean())
    rec = float((dg <= tau).mean())
    cf = 2.0 * prec * rec / max(1e-8, prec + rec)
    return {
        "mean_err": float(dp.mean()),
        "rmse": float(np.sqrt(np.mean(dp ** 2))),
        "prec": prec,
        "rec": rec,
        "cf": cf,
    }


def _agg_center(records: list[dict[str, float]], tp2: int, fp2: int, fn2: int, tp8: int, fp8: int, fn8: int) -> dict:
    valid = [r for r in records if not math.isnan(r["rmse"])]
    return {
        "iou2_pct": round(100.0 * tp2 / max(1, tp2 + fp2 + fn2), 2),
        "iou8_pct": round(100.0 * tp8 / max(1, tp8 + fp8 + fn8), 2),
        "bezier_cl_mean_px": round(float(np.mean([r["mean_err"] for r in valid])), 3) if valid else None,
        "bezier_cl_rmse_px": round(float(np.mean([r["rmse"] for r in valid])), 3) if valid else None,
        "bezier_prec_15_pct": round(100.0 * float(np.mean([r["prec"] for r in records])), 2),
        "bezier_rec_15_pct": round(100.0 * float(np.mean([r["rec"] for r in records])), 2),
        "bezier_cf_15_pct": round(100.0 * float(np.mean([r["cf"] for r in records])), 2),
        "n_valid_cl_imgs": len(valid),
    }


@torch.no_grad()
def _eval_delta_shift(dl, samples, model_spec_list: list[tuple[str, str, str]], n_imgs: int) -> dict:
    """Compare render_shift=(0,0) vs (0.25,0.25) across seeds on IoU@2px/8px, Chamfer-F, and Float Bezier CL error."""
    results = {}
    for seed_name, cfg_p, ckpt_p in model_spec_list:
        cfg = load_config(cfg_p, overrides=["dataset.val.params.max_samples=null", "dataset.val.params.lane_mask8=true"])
        model = build_model(cfg.model).cuda().eval()
        raw = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        model.load_state_dict(raw.get("model", raw), strict=False)

        stats = {
            sh_lbl: {"tp2": 0, "fp2": 0, "fn2": 0, "tp8": 0, "fp8": 0, "fn8": 0, "recs": []}
            for sh_lbl in ("shift_000", "shift_025")
        }
        idx_g = 0
        for b in dl:
            if idx_g >= n_imgs:
                break
            imgs = b.images.cuda()
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(imgs)["lane"]
            heat, off, direc = out["heat_logits"].sigmoid(), out["offset"], out["direction"]
            tl = b.targets["lane"]
            gt2_b = (tl["mask"] if isinstance(tl, dict) else tl)[..., 12:-12, :].numpy() >= 0.5
            gt8_b = (tl["mask8"] if isinstance(tl, dict) else tl)[..., 12:-12, :].numpy() >= 0.5

            for sh_lbl, sh in (("shift_000", (0.0, 0.0)), ("shift_025", (0.25, 0.25))):
                ren = decode_sublane(heat, off, direc, 2, (384, 640), [2.5, 6.0], thr=0.55, nms="normal", render_shift=sh)
                p2_b = ren[2.5][..., 12:-12, :].cpu().numpy()
                p8_b = ren[6.0][..., 12:-12, :].cpu().numpy()
                bi_p, c_p, _, _ = sublane_peaks(heat, off, direc, 2, thr=0.55, nms="normal")
                c_np = (c_p + torch.tensor([sh[0], sh[1] - 12.0], device=c_p.device)).cpu().numpy()
                bi_np = bi_p.cpu().numpy()

                for bi in range(imgs.shape[0]):
                    if idx_g + bi >= n_imgs:
                        break
                    stats[sh_lbl]["tp2"] += int((p2_b[bi, 0] & gt2_b[bi, 0]).sum())
                    stats[sh_lbl]["fp2"] += int((p2_b[bi, 0] & ~gt2_b[bi, 0]).sum())
                    stats[sh_lbl]["fn2"] += int((~p2_b[bi, 0] & gt2_b[bi, 0]).sum())
                    stats[sh_lbl]["tp8"] += int((p8_b[bi, 0] & gt8_b[bi, 0]).sum())
                    stats[sh_lbl]["fp8"] += int((p8_b[bi, 0] & ~gt8_b[bi, 0]).sum())
                    stats[sh_lbl]["fn8"] += int((~p8_b[bi, 0] & gt8_b[bi, 0]).sum())
                    jsn_p = Path(samples[idx_g + bi][1]).with_suffix(".json")
                    polys = load_lane_polylines(jsn_p) if jsn_p.is_file() else []
                    gt_xy = _dense_gt_pts(polys)
                    pr_xy = c_np[bi_np == bi]
                    pr_xy = pr_xy[(pr_xy[:, 1] >= 0) & (pr_xy[:, 1] < 360)] if len(pr_xy) else pr_xy
                    stats[sh_lbl]["recs"].append(_centerline_metrics(pr_xy, gt_xy, tau=1.5))
            idx_g += imgs.shape[0]
        del model
        torch.cuda.empty_cache()

        results[seed_name] = {
            k: _agg_center(v["recs"], v["tp2"], v["fp2"], v["fn2"], v["tp8"], v["fp8"], v["fn8"])
            for k, v in stats.items()
        }
    return results


@torch.no_grad()
def _eval_causal_rung(
    name: str,
    cfg_p: str,
    ckpt_p: str,
    dl,
    samples,
    mode: str,
    n_imgs: int,
    thr: float = 0.5,
    nms: str = "normal",
    use_off: bool = True,
    use_dir: bool = True,
    width: float = 2.5,
    audit_ridge_offset: bool = False,
) -> dict:
    cfg = load_config(cfg_p, overrides=["dataset.val.params.max_samples=null", "dataset.val.params.lane_mask8=true"])
    model = build_model(cfg.model).cuda().eval()
    raw = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    model.load_state_dict(raw.get("model", raw), strict=False)

    tp2 = fp2 = fn2 = tp8 = fp8 = fn8 = 0
    recs = []
    band_errs, core_errs, ridge_errs = [], [], []
    idx_g = 0
    for b in dl:
        if idx_g >= n_imgs:
            break
        imgs = b.images.cuda()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(imgs)["lane"]
        tl = b.targets["lane"]
        gt2_b = (tl["mask"] if isinstance(tl, dict) else tl)[..., 12:-12, :].numpy() >= 0.5
        gt8_b = (tl["mask8"] if isinstance(tl, dict) else tl)[..., 12:-12, :].numpy() >= 0.5

        if mode == "seg":
            lg = out["logits"].float()
            prob = lg.softmax(1)[:, 1:2] if lg.shape[1] == 2 else torch.sigmoid(lg)
            pred2 = (prob >= thr).cpu().numpy()[..., 12:-12, :]
            pred8 = pred2.copy()
            for bi in range(imgs.shape[0]):
                if idx_g + bi >= n_imgs:
                    break
                p2 = pred2[bi, 0]
                p8 = cv2.dilate(p2.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                tp2 += int((p2 & gt2_b[bi, 0]).sum()); fp2 += int((p2 & ~gt2_b[bi, 0]).sum()); fn2 += int((~p2 & gt2_b[bi, 0]).sum())
                tp8 += int((p8 & gt8_b[bi, 0]).sum()); fp8 += int((p8 & ~gt8_b[bi, 0]).sum()); fn8 += int((~p8 & gt8_b[bi, 0]).sum())
                skel = _skeletonize(p2)
                ys, xs = np.nonzero(skel)
                pr_xy = np.stack([xs + 0.5, ys + 0.5], axis=1) if len(xs) else np.zeros((0, 2), dtype=np.float64)
                jsn_p = Path(samples[idx_g + bi][1]).with_suffix(".json")
                gt_xy = _dense_gt_pts(load_lane_polylines(jsn_p) if jsn_p.is_file() else [])
                recs.append(_centerline_metrics(pr_xy, gt_xy, tau=1.5))
        else:
            heat = out["heat_logits"].sigmoid()
            off = out["offset"] if use_off else torch.zeros_like(out["offset"])
            direc = out["direction"] if (use_dir and out["direction"] is not None) else None
            if nms == "none":
                # Dense thresholded heatmap ridge (without Normal-NMS or offset)
                h_up = F.interpolate(heat, size=(384, 640), mode="bilinear", align_corners=False)[:, 0, 12:-12, :].cpu().numpy()
                for bi in range(imgs.shape[0]):
                    if idx_g + bi >= n_imgs:
                        break
                    p2 = h_up[bi] >= thr
                    p8 = cv2.dilate(p2.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                    tp2 += int((p2 & gt2_b[bi, 0]).sum()); fp2 += int((p2 & ~gt2_b[bi, 0]).sum()); fn2 += int((~p2 & gt2_b[bi, 0]).sum())
                    tp8 += int((p8 & gt8_b[bi, 0]).sum()); fp8 += int((p8 & ~gt8_b[bi, 0]).sum()); fn8 += int((~p8 & gt8_b[bi, 0]).sum())
                    ys, xs = np.nonzero(_skeletonize(p2))
                    pr_xy = np.stack([xs + 0.5, ys + 0.5], axis=1) if len(xs) else np.zeros((0, 2), dtype=np.float64)
                    jsn_p = Path(samples[idx_g + bi][1]).with_suffix(".json")
                    gt_xy = _dense_gt_pts(load_lane_polylines(jsn_p) if jsn_p.is_file() else [])
                    recs.append(_centerline_metrics(pr_xy, gt_xy, tau=1.5))
            else:
                ren = decode_sublane(heat, off, direc, 2, (384, 640), [width, 6.0], thr=thr, nms=nms, render_shift=(0.25, 0.25))
                p2_b = ren[width][..., 12:-12, :].cpu().numpy()
                p8_b = ren[6.0][..., 12:-12, :].cpu().numpy()
                bi_p, c_p, _, _ = sublane_peaks(heat, off, direc, 2, thr=thr, nms=nms)
                c_np = (c_p + torch.tensor([0.0, -12.0], device=c_p.device)).cpu().numpy()
                bi_np = bi_p.cpu().numpy()

                if audit_ridge_offset:
                    # Also extract exact grid indices kept by Normal-NMS
                    h_f = heat.float()
                    b_sz, _, hh, ww = h_f.shape
                    ang = 0.5 * torch.atan2(direc[:, 1].float(), direc[:, 0].float())
                    nx, ny = -torch.sin(ang), torch.cos(ang)
                    ys_g, xs_g = torch.meshgrid(
                        torch.arange(hh, device=h_f.device, dtype=torch.float32) + 0.5,
                        torch.arange(ww, device=h_f.device, dtype=torch.float32) + 0.5,
                        indexing="ij",
                    )
                    base = torch.stack([xs_g.expand(b_sz, hh, ww), ys_g.expand(b_sz, hh, ww)], dim=-1)
                    nvec = torch.stack([nx, ny], dim=-1)
                    gx1 = (base[..., 0] + nvec[..., 0]) / ww * 2.0 - 1.0
                    gy1 = (base[..., 1] + nvec[..., 1]) / hh * 2.0 - 1.0
                    gx2 = (base[..., 0] - nvec[..., 0]) / ww * 2.0 - 1.0
                    gy2 = (base[..., 1] - nvec[..., 1]) / hh * 2.0 - 1.0
                    p_plus = F.grid_sample(h_f, torch.stack([gx1, gy1], -1), mode="bilinear", padding_mode="zeros", align_corners=False)[:, 0]
                    p_minus = F.grid_sample(h_f, torch.stack([gx2, gy2], -1), mode="bilinear", padding_mode="zeros", align_corners=False)[:, 0]
                    ridge_keep = ((h_f[:, 0] >= thr) & (h_f[:, 0] >= p_plus) & (h_f[:, 0] >= p_minus)).cpu().numpy()

                for bi in range(imgs.shape[0]):
                    if idx_g + bi >= n_imgs:
                        break
                    tp2 += int((p2_b[bi, 0] & gt2_b[bi, 0]).sum()); fp2 += int((p2_b[bi, 0] & ~gt2_b[bi, 0]).sum()); fn2 += int((~p2_b[bi, 0] & gt2_b[bi, 0]).sum())
                    tp8 += int((p8_b[bi, 0] & gt8_b[bi, 0]).sum()); fp8 += int((p8_b[bi, 0] & ~gt8_b[bi, 0]).sum()); fn8 += int((~p8_b[bi, 0] & gt8_b[bi, 0]).sum())
                    jsn_p = Path(samples[idx_g + bi][1]).with_suffix(".json")
                    polys = load_lane_polylines(jsn_p) if jsn_p.is_file() else []
                    gt_xy = _dense_gt_pts(polys)
                    pr_xy = c_np[bi_np == bi]
                    pr_xy = pr_xy[(pr_xy[:, 1] >= 0) & (pr_xy[:, 1] < 360)] if len(pr_xy) else pr_xy
                    recs.append(_centerline_metrics(pr_xy, gt_xy, tau=1.5))

                    if audit_ridge_offset and polys:
                        polys_net = transform_polylines(polys, 640.0 / 1280.0, 360.0 / 720.0, 0.0, 640, False)
                        polys_pad = [np.stack([p[:, 0], p[:, 1] + 12.0], axis=1) for p in polys_net]
                        tg = build_sublane_targets(polys_pad, (384, 640), stride=2, sigma_cells=1.0, reg_radius_cells=2.0)
                        o_pred = off[bi].cpu().numpy()
                        o_gt = tg["offset"]
                        err_map = np.linalg.norm(o_pred - o_gt, axis=0) * 2.0
                        rm = (tg["reg_mask"][0] > 0.5) & (heat[bi, 0].cpu().numpy() >= thr)
                        rm[:6, :] = False; rm[-6:, :] = False
                        hm = (tg["heat"][0] >= 0.999) & rm  # d <= 0.5 cells (centerline core)
                        rpk = ridge_keep[bi] & rm
                        if rm.any():
                            band_errs.extend(err_map[rm].tolist())
                        if hm.any():
                            core_errs.extend(err_map[hm].tolist())
                        if rpk.any():
                            ridge_errs.extend(err_map[rpk].tolist())
        idx_g += imgs.shape[0]
    del model
    torch.cuda.empty_cache()

    out_d = {"name": name, **_agg_center(recs, tp2, fp2, fn2, tp8, fp8, fn8)}
    if audit_ridge_offset:
        out_d["offset_audit_px"] = {
            "band_d2_rmse": round(float(np.sqrt(np.mean(np.square(band_errs)))), 3) if band_errs else None,
            "core_d05_rmse": round(float(np.sqrt(np.mean(np.square(core_errs)))), 3) if core_errs else None,
            "ridge_peak_rmse": round(float(np.sqrt(np.mean(np.square(ridge_errs)))), 3) if ridge_errs else None,
            "ridge_peak_mean": round(float(np.mean(ridge_errs)), 3) if ridge_errs else None,
            "discrete_s2_bound_rmse": 0.816,
            "n_band": len(band_errs), "n_core": len(core_errs), "n_ridge": len(ridge_errs),
        }
    return out_d


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n-imgs", type=int, default=1000)
    p.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "runs/unigeonet/q1_subpixel_causal_audit.json"))
    args = p.parse_args()

    base_cfg = load_config("configs/unigeonet.yaml", overrides=["dataset.val.params.max_samples=null", "dataset.val.params.lane_mask8=true"])
    dl = build_dataloader(base_cfg.dataset, split="val", expected_tasks=("lane",), batch_size_override=8)
    samples = dl.dataset.samples

    seeds = [
        ("seed42", "configs/unigeonet.yaml", str(Path(__file__).resolve().parents[2] / "runs/unigeonet/best.pt")),
        ("seed43", "configs/unigeonet.yaml", str(Path(__file__).resolve().parents[2] / "runs/unigeonet_seed43/best.pt")),
        ("seed44", "configs/unigeonet.yaml", str(Path(__file__).resolve().parents[2] / "runs/unigeonet_seed44/best.pt")),
    ]
    print("=== Running delta_r = (0,0) vs (0.25,0.25) across 3 seeds ===", flush=True)
    delta_res = _eval_delta_shift(dl, samples, seeds, args.n_imgs)
    print(json.dumps(delta_res, indent=2), flush=True)

    print("=== Running S1 Causal Stepwise Ablation (Trained Arms) ===", flush=True)
    s1_rungs = [
        ("1_Seg_2px (S1_seg2px)", "configs/seg2px_s2_skips.yaml", str(Path(__file__).resolve().parents[2] / "runs/seg2px_s1/best.pt"), "seg", 0.50, "none", False, False, 2.0, False),
        ("2a_H_only_max3 (S1_abl_nodir, off=0)", "configs/unigeonet_s1_nodir.yaml", str(Path(__file__).resolve().parents[2] / "runs/unigeonet_s1_nodir/best.pt"), "geo", 0.45, "max3", False, False, 2.5, False),
        ("2b_H_only_dense (S1_abl_nodir, thr+skel)", "configs/unigeonet_s1_nodir.yaml", str(Path(__file__).resolve().parents[2] / "runs/unigeonet_s1_nodir/best.pt"), "geo", 0.50, "none", False, False, 2.5, False),
        ("3_H+O_max3 (S1_abl_nodir + pred_off)", "configs/unigeonet_s1_nodir.yaml", str(Path(__file__).resolve().parents[2] / "runs/unigeonet_s1_nodir/best.pt"), "geo", 0.45, "max3", True, False, 2.5, False),
        ("4_H+D_NormalNMS (S1_abl_nooffset, off=0)", "configs/unigeonet_s1_nooff.yaml", str(Path(__file__).resolve().parents[2] / "runs/unigeonet_s1_nooff/best.pt"), "geo", 0.45, "normal", False, True, 2.5, False),
        ("5_Full_H+O+D_NormalNMS (S1_sublane)", "configs/unigeonet_s1.yaml", str(Path(__file__).resolve().parents[2] / "runs/unigeonet_s1/best.pt"), "geo", 0.45, "normal", True, True, 2.5, False),
    ]
    s1_res = []
    for args_t in s1_rungs:
        r = _eval_causal_rung(args_t[0], args_t[1], args_t[2], dl, samples, args_t[3], args.n_imgs, *args_t[4:])
        s1_res.append(r)
        print(json.dumps(r), flush=True)

    print("=== Running UniGeoNet Decode Isolation & Ridge-Peak Offset Audit ===", flush=True)
    e1_ckpt = str(Path(__file__).resolve().parents[2] / "runs/unigeonet/best.pt")
    e1_cfg = "configs/unigeonet.yaml"
    e1_rungs = [
        ("E1_H_only_max3 (off=0, dir=off)", e1_cfg, e1_ckpt, "geo", 0.55, "max3", False, False, 2.5, False),
        ("E1_H_only_dense (thr=0.55+skel)", e1_cfg, e1_ckpt, "geo", 0.55, "none", False, False, 2.5, False),
        ("E1_H+O_max3 (dir=off)", e1_cfg, e1_ckpt, "geo", 0.55, "max3", True, False, 2.5, False),
        ("E1_H+D_NormalNMS (off=0)", e1_cfg, e1_ckpt, "geo", 0.55, "normal", False, True, 2.5, False),
        ("E1_Full_H+O+D_NormalNMS", e1_cfg, e1_ckpt, "geo", 0.55, "normal", True, True, 2.5, True),
    ]
    e1_res = []
    for args_t in e1_rungs:
        r = _eval_causal_rung(args_t[0], args_t[1], args_t[2], dl, samples, args_t[3], args.n_imgs, *args_t[4:])
        e1_res.append(r)
        print(json.dumps(r), flush=True)

    out_p = Path(args.out)
    out_p.write_text(json.dumps({"delta_r_ablation": delta_res, "s1_causal": s1_res, "e1_causal": e1_res}, indent=2) + "\n")
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
