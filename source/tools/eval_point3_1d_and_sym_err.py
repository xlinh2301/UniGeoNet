"""Exact Critique #2/#3 Audit: Normal-NMS ridge 1D perpendicular normal error + bidirectional Chamfer error on full val."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

import datasets, losses, models  # noqa: F401
from core.config import load_config
from datasets import build_dataloader
from datasets.sublane_targets import densify, load_lane_polylines, transform_polylines
from models import build_model
from models.heads.sublane_head import decode_sublane, sublane_peaks


def _model_eval_batch(
    name: str,
    cfg_path: str,
    ckpt_path: str,
    mode: str,
    max_samples: int = 1000,
    thr: float = 0.5,
    width: float = 2.5,
    zero_offset: bool = False,
    zero_delta_r: bool = False,
) -> dict[str, Any]:
    cfg = load_config(
        cfg_path,
        overrides=[
            "dataset.num_workers=4",
            f"dataset.val.params.max_samples={max_samples}",
            "dataset.val.params.lane_thickness=2",
        ],
    )
    model = build_model(cfg.model).cuda()
    st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(st.get("model", st), strict=True)
    model.eval()

    dl = build_dataloader(cfg.dataset, split="val", expected_tasks=("lane",), batch_size_override=8)
    samples_meta = getattr(dl.dataset, "samples", [])
    stride = 2

    e1d_all: list[np.ndarray] = []
    e2d_all: list[np.ndarray] = []
    e1d_b2: list[np.ndarray] = []
    e2d_b2: list[np.ndarray] = []
    p2g_means: list[np.ndarray] = []
    g2p_means: list[np.ndarray] = []
    tp = fp = fn = 0
    tp_ch = np_ch = tp_gch = ng_ch = 0
    idx_tot = 0

    with torch.no_grad():
        for b in dl:
            imgs = b.images.cuda()
            bsz = imgs.shape[0]
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(imgs)["lane"]
            t_lane = b.targets["lane"]
            gt2 = (t_lane["mask"] if isinstance(t_lane, dict) else t_lane)[..., 12:-12, :].cuda() >= 0.5

            if mode == "geo":
                heat = out["heat_logits"].sigmoid()
                off = (
                    heat.new_zeros((heat.shape[0], 2, heat.shape[2], heat.shape[3]))
                    if (zero_offset or out.get("offset") is None)
                    else out["offset"]
                )
                direc = out.get("direction")
                nms_mode = "max3" if direc is None else "normal"
                rshift = (0.0, 0.0) if zero_delta_r else (0.25, 0.25)
                rendered = decode_sublane(
                    heat, off, direc, stride, (384, 640), [width], thr=thr, nms=nms_mode, render_shift=rshift
                )
                pred_m = rendered[width][..., 12:-12, :]
                pk_bidx, pk_xy, _, _ = sublane_peaks(heat, off, direc, stride, thr=thr, nms=nms_mode)
                peaks_b = [pk_xy[pk_bidx == i] for i in range(bsz)]
            else:
                logits = out["logits"].float()
                prob = logits.softmax(1)[:, 1:2] if logits.shape[1] == 2 else torch.sigmoid(logits)
                pred_m = (prob >= thr)[..., 12:-12, :]
                peaks_b = [None] * bsz

            tp += int((pred_m & gt2).sum())
            fp += int((pred_m & ~gt2).sum())
            fn += int((~pred_m & gt2).sum())

            pred_np = pred_m.cpu().numpy()
            gt_np = gt2.cpu().numpy()
            for bi in range(bsz):
                meta = b.meta[bi]
                p_sk = skeletonize(pred_np[bi, 0]) if pred_np[bi, 0].any() else pred_np[bi, 0]
                g_sk = skeletonize(gt_np[bi, 0]) if gt_np[bi, 0].any() else gt_np[bi, 0]
                n_p = int(p_sk.sum())
                n_g = int(g_sk.sum())
                if n_p > 0 and n_g > 0:
                    dt_g = cv2.distanceTransform((~g_sk).astype(np.uint8), cv2.DIST_L2, 3)
                    dt_p = cv2.distanceTransform((~p_sk).astype(np.uint8), cv2.DIST_L2, 3)
                    d_p2g = dt_g[p_sk]
                    d_g2p = dt_p[g_sk]
                    p2g_means.append(d_p2g)
                    g2p_means.append(d_g2p)
                    tp_ch += int((d_p2g <= 1.0).sum())  # 1.0px on 384x640 = 2.0px at 1280x720
                    np_ch += n_p
                    tp_gch += int((d_g2p <= 1.0).sum())
                    ng_ch += n_g
                elif n_p > 0:
                    np_ch += n_p
                elif n_g > 0:
                    ng_ch += n_g

                # Continuous 1D normal + 2D error on Normal-NMS ridge peaks vs float Bezier JSON GT.
                sample_idx = idx_tot + bi
                if peaks_b[bi] is not None and len(peaks_b[bi]) > 0 and sample_idx < len(samples_meta):
                    json_p = samples_meta[sample_idx][3]
                    polys = load_lane_polylines(json_p)
                    if polys:
                        # Map original (720x1280) float polylines -> network coords (384x640 with pad (12, 12)).
                        sx = 640.0 / 1280.0
                        sy = 360.0 / 720.0
                        polys_net = transform_polylines(polys, sx, sy, 12.0, 640, flipped=False)
                        pc, tan = densify(polys_net, step=0.25)
                        if len(pc) > 0:
                            tree = cKDTree(pc)
                            pk = peaks_b[bi].detach().cpu().numpy()  # (N, 2) in network px (x, y)
                            # Keep peaks inside unpadded active ROI [12, 372).
                            roi = (pk[:, 1] >= 12.0) & (pk[:, 1] < 372.0)
                            pk = pk[roi]
                            if len(pk) > 0:
                                dists, nn = tree.query(pk, k=1, distance_upper_bound=4.0)
                                ok = np.isfinite(dists)
                                if ok.any():
                                    diff = pk[ok] - pc[nn[ok]]
                                    t_vec = tan[nn[ok]]
                                    n_vec = np.stack([-t_vec[:, 1], t_vec[:, 0]], axis=1)
                                    e1 = np.abs((diff * n_vec).sum(axis=1))
                                    e2 = dists[ok]
                                    e1d_all.append(e1)
                                    e2d_all.append(e2)
                                    m2 = e2 <= 2.0
                                    if m2.any():
                                        e1d_b2.append(e1[m2])
                                        e2d_b2.append(e2[m2])
            idx_tot += bsz

    p_mean = float(np.concatenate(p2g_means).mean()) if p2g_means else 0.0
    g_mean = float(np.concatenate(g2p_means).mean()) if g2p_means else 0.0
    sym_mean = 0.5 * (p_mean + g_mean)
    prec_2 = tp / max(1, tp + fp)
    rec_2 = tp / max(1, tp + fn)
    iou_2 = tp / max(1, tp + fp + fn)
    ch_p = tp_ch / max(1, np_ch)
    ch_r = tp_gch / max(1, ng_ch)
    ch_f = 2.0 * ch_p * ch_r / max(1e-8, ch_p + ch_r)

    res: dict[str, Any] = {
        "model": name,
        "n": idx_tot,
        "thr": thr,
        "width": width,
        "iou_2px": round(iou_2 * 100.0, 2),
        "prec_2px": round(prec_2 * 100.0, 2),
        "rec_2px": round(rec_2 * 100.0, 2),
        "chamfer_f_2px": round(ch_f * 100.0, 2),
        "p2g_err_net_px": round(p_mean, 3),
        "g2p_err_net_px": round(g_mean, 3),
        "sym_err_net_px": round(sym_mean, 3),
        "p2g_err_1280_px": round(p_mean * 2.0, 3),
        "g2p_err_1280_px": round(g_mean * 2.0, 3),
        "sym_err_1280_px": round(sym_mean * 2.0, 3),
    }
    if e1d_all:
        a1 = np.concatenate(e1d_all)
        a2 = np.concatenate(e2d_all)
        b1 = np.concatenate(e1d_b2) if e1d_b2 else np.array([])
        b2 = np.concatenate(e2d_b2) if e2d_b2 else np.array([])
        res["ridge_peaks_n"] = int(len(a1))
        res["ridge_1d_mean_net_px"] = round(float(a1.mean()), 4)
        res["ridge_1d_rmse_net_px"] = round(float(math.sqrt(float((a1 ** 2).mean()))), 4)
        res["ridge_2d_mean_net_px"] = round(float(a2.mean()), 4)
        res["ridge_2d_rmse_net_px"] = round(float(math.sqrt(float((a2 ** 2).mean()))), 4)
        if b1.size > 0:
            res["ridge_le2px_1d_mean_net_px"] = round(float(b1.mean()), 4)
            res["ridge_le2px_1d_rmse_net_px"] = round(float(math.sqrt(float((b1 ** 2).mean()))), 4)
            res["ridge_le2px_2d_rmse_net_px"] = round(float(math.sqrt(float((b2 ** 2).mean()))), 4)

    del model, dl
    torch.cuda.empty_cache()
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-samples", type=int, default=1000)
    parser.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "runs/unigeonet/audit_point3_1d_sym.json"))
    parser.add_argument("--spec", action="append", default=[], help="name|cfg|ckpt|mode(geo/seg)|thr|width|zero_off(0/1)|zero_dr(0/1)")
    args = parser.parse_args()

    out_rows = []
    for s in args.spec:
        parts = s.split("|")
        nm, cfg_p, ck_p, md, thr, wd = parts[:6]
        z_off = parts[6] == "1" if len(parts) > 6 else False
        z_dr = parts[7] == "1" if len(parts) > 7 else False
        row = _model_eval_batch(nm, cfg_p, ck_p, md, args.max_samples, float(thr), float(wd), z_off, z_dr)
        print(json.dumps(row), flush=True)
        out_rows.append(row)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
