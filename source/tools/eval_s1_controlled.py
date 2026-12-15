"""Evaluate new S1 mechanism models (S1_seg2px_orient, S1_cont_flattop) alongside existing S1 controls
under identical val-frozen calibration (2,000 val), locked test (19,997), topology (2,000 test), and 1D MAE (1,000 test).
"""

from __future__ import annotations

import datetime as _dt
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from core.config import load_config
from datasets import build_dataloader
from datasets.sublane_targets import densify, load_lane_polylines, transform_polylines
from models.heads.sublane_head import decode_sublane, sublane_peaks
from models.meta_arch import build_model
from tools.eval_mechanism_audit import _cf2_one, _parallel_sep_bins_one

ROOT = Path(__file__).resolve().parents[2]


def _calib_geo_val(model, cfg, zero_offset: bool = False, n_calib: int = 2000) -> tuple[float, float, float, float]:
    cfg.dataset.val.params["max_samples"] = n_calib
    dl = build_dataloader(cfg.dataset, split="val", expected_tasks=("lane",), batch_size_override=8)
    thrs = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
    w2s = [2.0, 2.5, 3.0]
    w8s = [5.0, 6.0, 7.0]
    s2 = {(t, w): [0, 0, 0] for t in thrs for w in w2s}
    s8 = {(t, w): [0, 0, 0] for t in thrs for w in w8s}
    with torch.no_grad():
        for batch in dl:
            imgs = batch.images.cuda(non_blocking=True)
            t_lane = batch.targets["lane"]
            g2 = (t_lane["mask"] if isinstance(t_lane, dict) else t_lane)[..., 12:-12, :].cuda() >= 0.5
            g8 = t_lane["mask8"][..., 12:-12, :].cuda() >= 0.5
            if g2.ndim == 4: g2 = g2[:, 0]
            if g8.ndim == 4: g8 = g8[:, 0]
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lane = model(imgs)["lane"]
            h = torch.sigmoid(lane["heat_logits"].float())
            o = torch.zeros_like(lane["offset"].float()) if zero_offset else lane["offset"].float()
            d = lane["direction"].float()
            for t in thrs:
                r2 = decode_sublane(h, o, d, stride=2, image_size=(384, 640), widths=w2s, thr=t, nms="normal")
                for w in w2s:
                    p = r2[w][:, 0, 12:-12, :] > 0.5
                    s2[(t, w)][0] += int((p & g2).sum().item())
                    s2[(t, w)][1] += int((p & ~g2).sum().item())
                    s2[(t, w)][2] += int((~p & g2).sum().item())
                r8 = decode_sublane(h, o, d, stride=2, image_size=(384, 640), widths=w8s, thr=t, nms="normal")
                for w in w8s:
                    p = r8[w][:, 0, 12:-12, :] > 0.5
                    s8[(t, w)][0] += int((p & g8).sum().item())
                    s8[(t, w)][1] += int((p & ~g8).sum().item())
                    s8[(t, w)][2] += int((~p & g8).sum().item())
    best2 = max(s2.items(), key=lambda kv: kv[1][0] / max(1, sum(kv[1])))[0]
    best8 = max(s8.items(), key=lambda kv: kv[1][0] / max(1, sum(kv[1])))[0]
    return best2[0], best2[1], best8[0], best8[1]


def _eval_one_geo(name: str, cfg_rel: str, ckpt_rel: str, zero_offset: bool = False) -> dict:
    cfg = load_config(cfg_rel)
    model = build_model(cfg.model).cuda().eval()
    ck = torch.load(str(ROOT / ckpt_rel), map_location="cpu", weights_only=False)
    model.load_state_dict(ck.get("model", ck), strict=False)

    t2, w2, t8, w8 = _calib_geo_val(model, cfg, zero_offset=zero_offset, n_calib=2000)
    print(f"[{name}] val-frozen: best2=({t2}, w={w2}), best8=({t8}, w={w8})", flush=True)

    # Full locked test (19,997) + 2,000 topology sep + 1,000 1D MAE
    cfg_t = load_config(cfg_rel)
    dl = build_dataloader(cfg_t.dataset, split="test", expected_tasks=("lane",), batch_size_override=8)
    samples = dl.dataset.samples

    tp2 = fp2 = fn2 = 0
    tp8 = fp8 = fn8 = 0
    mae_sum = sq_sum = 0.0
    n_pk = 0
    sep_tasks = []
    bins = [(2.5, 10.0, "d2.5-10")]

    idx_g = 0
    with ProcessPoolExecutor(max_workers=8) as pool:
        cf_futs = []
        with torch.no_grad():
            for batch in dl:
                imgs = batch.images.cuda(non_blocking=True)
                t_lane = batch.targets["lane"]
                g2 = (t_lane["mask"] if isinstance(t_lane, dict) else t_lane)[..., 12:-12, :].numpy() >= 0.5
                g8 = t_lane["mask8"][..., 12:-12, :].numpy() >= 0.5
                gt2 = g2[:, 0] if g2.ndim == 4 else g2
                gt8 = g8[:, 0] if g8.ndim == 4 else g8
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    lane = model(imgs)["lane"]
                h = torch.sigmoid(lane["heat_logits"].float())
                o = torch.zeros_like(lane["offset"].float()) if zero_offset else lane["offset"].float()
                d = lane["direction"].float()

                r2 = decode_sublane(h, o, d, stride=2, image_size=(384, 640), widths=(w2,), thr=t2, nms="normal")[w2]
                r8 = decode_sublane(h, o, d, stride=2, image_size=(384, 640), widths=(w8,), thr=t8, nms="normal")[w8]
                p2 = r2[:, 0, 12:-12, :].cpu().numpy() > 0.5
                p8 = r8[:, 0, 12:-12, :].cpu().numpy() > 0.5

                tp2 += int(np.logical_and(p2, gt2).sum())
                fp2 += int(np.logical_and(p2, ~gt2).sum())
                fn2 += int(np.logical_and(~p2, gt2).sum())
                tp8 += int(np.logical_and(p8, gt8).sum())
                fp8 += int(np.logical_and(p8, ~gt8).sum())
                fn8 += int(np.logical_and(~p8, gt8).sum())

                # Peaks for 1D MAE on first 1,000 frames
                need_mae = idx_g < 1000
                bi_t = cen = None
                if need_mae:
                    bi_t, cen, _, _ = sublane_peaks(h, o, d, stride=2, thr=t2, nms="normal")

                for bi in range(p2.shape[0]):
                    cf_futs.append(pool.submit(_cf2_one, (p2[bi], gt2[bi])))
                    if idx_g < 2000:
                        jsn_p = Path(samples[idx_g][1]).with_suffix(".json")
                        pr_p = load_lane_polylines(jsn_p) if jsn_p.is_file() else []
                        pn = transform_polylines(pr_p, 640.0 / 1280.0, 360.0 / 720.0, 0.0, 640, False)
                        sep_tasks.append((p2[bi], pn, bins))
                        if idx_g < 1000 and bi_t is not None:
                            pts_gt, tan_gt = densify(pn, step=0.5)
                            sel = (bi_t == bi)
                            if len(pts_gt) > 0 and sel.any():
                                c_xy = cen[sel].cpu().numpy()
                                c_xy[:, 1] -= 12.0
                                in_z = (c_xy[:, 1] >= 0) & (c_xy[:, 1] < 360)
                                c_xy = c_xy[in_z]
                                if len(c_xy) > 0:
                                    tree = cKDTree(pts_gt)
                                    dists, nn = tree.query(c_xy, k=1, distance_upper_bound=4.0)
                                    ok = np.isfinite(dists)
                                    if ok.any():
                                        diff = c_xy[ok] - pts_gt[nn[ok]]
                                        tv = tan_gt[nn[ok]]
                                        nv = np.stack([-tv[:, 1], tv[:, 0]], axis=1)
                                        e1d = np.abs((diff * nv).sum(axis=1))
                                        mae_sum += float(e1d.sum())
                                        sq_sum += float((e1d ** 2).sum())
                                        n_pk += int(len(e1d))
                    idx_g += 1

        tpp = np_ = tpg = ng = 0
        for f in cf_futs:
            a, b, c, d_ = f.result()
            tpp += a; np_ += b; tpg += c; ng += d_
        sep_res = list(pool.map(_parallel_sep_bins_one, sep_tasks, chunksize=16))

    pr = tpp / max(1, np_); rc = tpg / max(1, ng)
    cf2 = 100.0 * 2 * pr * rc / (pr + rc) if (pr + rc) else 0.0
    hr = sum(r[0]["d2.5-10"][0] for r in sep_res); tr = sum(r[0]["d2.5-10"][1] for r in sep_res)
    hs = sum(r[1]["d2.5-10"][0] for r in sep_res); ts = sum(r[1]["d2.5-10"][1] for r in sep_res)

    res = {
        "model": name,
        "best2": [t2, w2],
        "best8": [t8, w8],
        "n_test": idx_g,
        "cal_iou2_pct": round(100.0 * tp2 / max(1, tp2 + fp2 + fn2), 2),
        "cal_iou8_pct": round(100.0 * tp8 / max(1, tp8 + fp8 + fn8), 2),
        "chamfer_f2_pct": round(cf2, 2),
        "sep_raw_2k_pct": round(100.0 * hr / max(1, tr), 2),
        "sep_skel2_2k_pct": round(100.0 * hs / max(1, ts), 2),
        "mae_1d_1k_px": round(mae_sum / max(1, n_pk), 3),
        "rmse_1d_1k_px": round(math.sqrt(sq_sum / max(1, n_pk)), 3),
    }
    print(f"[{name}] RESULT: {json.dumps(res)}", flush=True)
    del model
    torch.cuda.empty_cache()
    return res


def main() -> None:
    rows = [
        _eval_one_geo("S1-Seg2px+Orient (Binary+T, Normal-NMS)", "configs/rev/s1_seg2px_orient.yaml", "runs/rev_mech/S1_seg2px_orient/best.pt", zero_offset=True),
        _eval_one_geo("S1-ContFlatTop ({C,O,T}, smooth d>=0.5)", "configs/rev/s1_cont_flattop.yaml", "runs/rev_mech/S1_cont_flattop/best.pt", zero_offset=False),
        _eval_one_geo("S1-Full ({C,O,T}, clamped d<=0.5)", "configs/sublane_s1_sublane.yaml", "runs/sublane/S1_sublane/best.pt", zero_offset=False),
    ]
    out_p = ROOT / "runs/rev_eval/s1_controlled_mechanism.json"
    out_p.write_text(json.dumps({
        "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
        "results": rows,
    }, indent=2) + "\n")
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
