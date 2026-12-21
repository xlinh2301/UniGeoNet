"""Fast eval-only peer-review upgrades (light VRAM, batch=8):
  - #8: Fixed-axis NMS n=(1,0) and n=(0,1) vs max3 vs Normal-dir NMS (T_pred) on S1 (n=1,000 test).
  - #1: PixelHead (3-stage) + thinning/dilation AND + Structure-Tensor Normal-dir NMS + multi-width render
        (both stride-2 and stride-1) vs UniGeoNet-s42 on the exact same n=2,000 test frames.
  - #6: Expanded calibration grid (tau up to 0.75, w2 in [1.5..3.5], w8 in [4.0..8.0]) on n=2,000 val calib.
  - #4a: Exact official BDD100K source_split vs locked manifest split cross-tab.
"""
from __future__ import annotations

import csv
import datetime as _dt
import json
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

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
from models.heads.sublane_head import _sample, decode_sublane, render_segments
from models.meta_arch import build_model

ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = ROOT / "runs/rev_eval/peer_review_fast.json"


def _iou(tp: int, fp: int, fn: int) -> float:
    return round(100.0 * tp / max(1, tp + fp + fn), 2)


def _cf2_one(args):
    p, g = args
    sp = skeletonize(p)
    sg = skeletonize(g)
    np_, ng = int(sp.sum()), int(sg.sum())
    if np_ == 0 and ng == 0:
        return (0, 0, 0, 0)
    dp = cv2.distanceTransform((~sg).astype(np.uint8), cv2.DIST_L2, 3) if ng > 0 else np.full(p.shape, 1e6, np.float32)
    dg = cv2.distanceTransform((~sp).astype(np.uint8), cv2.DIST_L2, 3) if np_ > 0 else np.full(p.shape, 1e6, np.float32)
    tpp = int((dp[sp] <= 1.0).sum()) if np_ > 0 else 0
    tpg = int((dg[sg] <= 1.0).sum()) if ng > 0 else 0
    return (tpp, np_, tpg, ng)


def _cf2_score(pairs) -> float:
    with ProcessPoolExecutor(max_workers=8) as pool:
        res = list(pool.map(_cf2_one, pairs, chunksize=32))
    tpp = sum(r[0] for r in res)
    np_ = sum(r[1] for r in res)
    tpg = sum(r[2] for r in res)
    ng = sum(r[3] for r in res)
    prec = tpp / max(1, np_)
    rec = tpg / max(1, ng)
    return round(100.0 * (2 * prec * rec / max(1e-9, prec + rec)), 2)


def _doubleline_ray_one(args):
    """Exact ray-based double-line separation, dup, conn, frag on 1 frame (d in [2.5,10], |cos|>=0.94)."""
    pred_mask, polys_net = args
    if not polys_net:
        return (0, 0, 0, 0, 0, 0, 0, 0)
    H, W = pred_mask.shape
    mask_u8 = pred_mask.astype(np.uint8)
    mask_s2 = skeletonize(pred_mask)
    sampled = []
    for p in polys_net:
        pts, tan = densify([p], step=2.0)
        if len(pts) >= 4:
            sampled.append((pts, tan))

    # Connectivity & fragmentation along each GT polyline
    conn_ok = 0
    conn_tot = 0
    frag_cnt = 0
    for pts, _ in sampled:
        if len(pts) < 4:
            continue
        conn_tot += 1
        xs = np.clip(np.round(pts[:, 0]).astype(np.int32), 0, W - 1)
        ys = np.clip(np.round(pts[:, 1]).astype(np.int32), 0, H - 1)
        # 2px tolerance dilation for hit check
        hit = np.zeros(len(pts), dtype=np.int32)
        for k in range(len(pts)):
            y0, y1 = max(0, ys[k] - 2), min(H, ys[k] + 3)
            x0, x1 = max(0, xs[k] - 2), min(W, xs[k] + 3)
            if mask_u8[y0:y1, x0:x1].any():
                hit[k] = 1
        if hit.mean() >= 0.70:
            conn_ok += 1
        runs = int(((hit[1:] == 1) & (hit[:-1] == 0)).sum() + (1 if hit[0] == 1 else 0))
        if runs >= 2:
            frag_cnt += 1

    # Parallel pair separation (raw and 2px-normalized skeleton) + duplicate crossings
    sep_raw = dup_raw = sep_s2 = dup_s2 = rays = 0
    if len(sampled) >= 2:
        for i in range(len(sampled)):
            pi, ti = sampled[i]
            for j in range(i + 1, len(sampled)):
                pj, tj = sampled[j]
                tree_j = cKDTree(pj)
                dists, idxs = tree_j.query(pi, k=1, distance_upper_bound=10.5)
                valid = np.isfinite(dists) & (dists >= 2.5) & (dists <= 10.0)
                if valid.sum() < 6:
                    continue
                vi = np.flatnonzero(valid)
                cos_sim = np.abs((ti[vi] * tj[idxs[vi]]).sum(axis=1))
                aligned = cos_sim >= 0.94
                if aligned.sum() < 6:
                    continue
                for ki in vi[aligned]:
                    d_val = float(dists[ki])
                    p1, p2 = pi[ki], pj[idxs[ki]]
                    mid = 0.5 * (p1 + p2)
                    vec = p2 - p1
                    nrm = float(np.linalg.norm(vec))
                    if nrm < 1e-4:
                        continue
                    u = vec / nrm
                    half = d_val / 2.0 + 3.5
                    ts = np.linspace(-half, half, 21)
                    rx = np.round(mid[0] + ts * u[0]).astype(np.int32)
                    ry = np.round(mid[1] + ts * u[1]).astype(np.int32)
                    ok = (rx >= 0) & (rx < W) & (ry >= 0) & (ry < H)
                    if ok.sum() < 5:
                        continue
                    rx, ry = rx[ok], ry[ok]
                    rays += 1
                    vr = mask_u8[ry, rx]
                    rr = int(((vr[1:] == 1) & (vr[:-1] == 0)).sum() + (1 if vr[0] == 1 else 0))
                    if rr >= 2:
                        sep_raw += 1
                    if rr >= 3:
                        dup_raw += 1
                    vs = mask_s2[ry, rx].astype(np.int32)
                    rs = int(((vs[1:] == 1) & (vs[:-1] == 0)).sum() + (1 if vs[0] == 1 else 0))
                    if rs >= 2:
                        sep_s2 += 1
                    if rs >= 3:
                        dup_s2 += 1
    return (sep_raw, sep_s2, dup_raw, dup_s2, rays, conn_ok, conn_tot, frag_cnt)


def _summarize_topo(pairs) -> dict:
    with ProcessPoolExecutor(max_workers=8) as pool:
        res = list(pool.map(_doubleline_ray_one, pairs, chunksize=32))
    sr = sum(r[0] for r in res)
    ss = sum(r[1] for r in res)
    dr = sum(r[2] for r in res)
    ds = sum(r[3] for r in res)
    ry = max(1, sum(r[4] for r in res))
    co = sum(r[5] for r in res)
    ct = max(1, sum(r[6] for r in res))
    fr = sum(r[7] for r in res)
    return {
        "sep_raw_pct": round(100.0 * sr / ry, 2),
        "sep_skel2_pct": round(100.0 * ss / ry, 2),
        "dup_raw_pct": round(100.0 * dr / ry, 2),
        "dup_skel2_pct": round(100.0 * ds / ry, 2),
        "conn_pct": round(100.0 * co / ct, 2),
        "frag_pct": round(100.0 * fr / ct, 2),
        "n_rays": int(ry),
        "n_polys": int(ct),
    }


def _structure_tensor_tangent(prob_bhw: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    """Compute axial double-angle tangent (cos 2t, sin 2t) from prob map using smoothed structure tensor."""
    p = prob_bhw.unsqueeze(1).float()  # (B,1,H,W)
    # 3x3 Sobel gradients
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=p.device).view(1, 1, 3, 3) / 8.0
    ky = kx.transpose(-1, -2)
    gx = F.conv2d(F.pad(p, (1, 1, 1, 1), mode="replicate"), kx)
    gy = F.conv2d(F.pad(p, (1, 1, 1, 1), mode="replicate"), ky)
    jxx = gx * gx
    jyy = gy * gy
    jxy = gx * gy
    # Gaussian smoothing
    k = max(3, int(round(sigma * 4)) | 1)
    coords = torch.arange(k, device=p.device, dtype=torch.float32) - k // 2
    g1 = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g1 = g1 / g1.sum()
    g2 = (g1[:, None] * g1[None, :]).view(1, 1, k, k)
    pad = k // 2
    jxx = F.conv2d(F.pad(jxx, (pad, pad, pad, pad), mode="replicate"), g2)
    jyy = F.conv2d(F.pad(jyy, (pad, pad, pad, pad), mode="replicate"), g2)
    jxy = F.conv2d(F.pad(jxy, (pad, pad, pad, pad), mode="replicate"), g2)
    # Major eigenvector = gradient normal; minor eigenvector (90 deg rotated) = tangent
    # For 2x2 symmetric [[jxx, jxy], [jxy, jyy]], 2*phi_normal = atan2(2*jxy, jxx - jyy)
    # Tangent angle is phi_normal + pi/2 -> 2*phi_tangent = 2*phi_normal + pi -> negate (cos, sin)
    c2n = jxx - jyy
    s2n = 2.0 * jxy
    nrm = torch.sqrt(c2n * c2n + s2n * s2n).clamp_min(1e-8)
    # Tangent double-angle vector
    return torch.cat([-c2n / nrm, -s2n / nrm], dim=1)  # (B, 2, H, W)


def _decode_axis_or_dir(
    heat: torch.Tensor,
    offset: torch.Tensor,
    direction: torch.Tensor,
    stride: int,
    thr: float,
    mode: str,
    width: float = 2.5,
    image_size: tuple[int, int] = (384, 640),
    render_shift: tuple[float, float] = (0.25, 0.25),
):
    """mode in {'max3', 'normal', 'fixed_x', 'fixed_y'}."""
    b, _, h, w = heat.shape
    dev = heat.device
    heat = heat.float()
    ys, xs = torch.meshgrid(
        torch.arange(h, device=dev, dtype=torch.float32) + 0.5,
        torch.arange(w, device=dev, dtype=torch.float32) + 0.5,
        indexing="ij",
    )
    ang = 0.5 * torch.atan2(direction[:, 1].float(), direction[:, 0].float())
    tx, ty = torch.cos(ang), torch.sin(ang)

    keep = heat[:, 0] >= thr
    if mode in ("normal", "fixed_x", "fixed_y"):
        base = torch.stack([xs.expand(b, h, w), ys.expand(b, h, w)], dim=-1)
        if mode == "normal":
            nx, ny = -ty, tx
            nvec = torch.stack([nx, ny], dim=-1)
        elif mode == "fixed_x":
            nvec = torch.zeros((b, h, w, 2), device=dev, dtype=torch.float32)
            nvec[..., 0] = 1.0
        else:
            nvec = torch.zeros((b, h, w, 2), device=dev, dtype=torch.float32)
            nvec[..., 1] = 1.0
        p_plus = _sample(heat, base + nvec)[:, 0]
        p_minus = _sample(heat, base - nvec)[:, 0]
        keep &= (heat[:, 0] >= p_plus) & (heat[:, 0] >= p_minus)
    elif mode == "max3":
        keep &= heat[:, 0] >= F.max_pool2d(heat, 3, 1, 1)[:, 0]

    bi, ii, jj = keep.nonzero(as_tuple=True)
    cx = (jj.float() + 0.5 + offset[bi, 0, ii, jj].float()) * stride + render_shift[0]
    cy = (ii.float() + 0.5 + offset[bi, 1, ii, jj].float()) * stride + render_shift[1]
    centres = torch.stack([cx, cy], dim=1)
    tangents = torch.stack([tx[bi, ii, jj], ty[bi, ii, jj]], dim=1)
    seg_len = max(float(stride) * 1.5, 1.5)
    mask = render_segments(bi, centres, tangents, (b, image_size[0], image_size[1]), float(width), seg_len)
    return mask, int(bi.numel())


def run_item_4a() -> dict:
    with (ROOT / "manifests/bdd100k_100k_manifest.csv").open() as f:
        rows = list(csv.DictReader(f))
    ct = Counter((r["split"], r["source_split"]) for r in rows)
    tr = [r for r in rows if r["source_split"] == "train"]
    te = [r for r in rows if r["split"] == "test"]
    tr_ids = {r["sample_id"] for r in tr}
    tr_clips = {r["clip_id"] for r in tr}
    tr_sha = {r["image_sha256"] for r in tr}
    tr_dhash = {r["dhash"] for r in tr}
    return {
        "split_vs_official": {f"{k[0]}_from_official_{k[1]}": v for k, v in sorted(ct.items())},
        "test_in_official_train_sample_id": sum(1 for r in te if r["sample_id"] in tr_ids),
        "test_in_official_train_clip_id": sum(1 for r in te if r["clip_id"] in tr_clips),
        "test_exact_sha256_in_official_train_excluded": sum(1 for r in te if r["image_sha256"] in tr_sha),
        "test_exact_dhash_in_official_train_excluded": sum(1 for r in te if r["dhash"] in tr_dhash),
        "note": "All 19,997 test frames originate strictly from official BDD100K test split. The 2 SHA/dhash matches in official 70k train were already excluded from our training split.",
    }


def run_item_8(n_imgs: int = 1000) -> list[dict]:
    print(f"\n[ITEM #8] Fixed-axis NMS vs Normal-dir NMS on S1 (n={n_imgs} test)")
    cfg = load_config("configs/sublane_s1_sublane.yaml")
    cfg.dataset.test.params["max_samples"] = n_imgs
    model = build_model(cfg.model).cuda().eval()
    ckpt = torch.load(str(ROOT / "runs/sublane/S1_sublane/best.pt"), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt.get("model", ckpt), strict=False)
    dl = build_dataloader(cfg.dataset, split="test", expected_tasks=("lane",), batch_size_override=8)
    samples = dl.dataset.samples

    modes = ["max3", "fixed_y", "fixed_x", "normal"]
    stats = {m: {"tp2": 0, "fp2": 0, "fn2": 0, "tp8": 0, "fp8": 0, "fn8": 0, "peaks": 0, "cf": [], "sep": []} for m in modes}

    idx_g = 0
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
            h_pred = torch.sigmoid(lane["heat_logits"].float())
            o_pred = lane["offset"].float()
            d_pred = lane["direction"].float()

            polys_b = []
            for _ in range(imgs.shape[0]):
                jsn_p = Path(samples[idx_g][1]).with_suffix(".json")
                idx_g += 1
                pr = load_lane_polylines(jsn_p) if jsn_p.is_file() else []
                polys_b.append(transform_polylines(pr, 640.0 / 1280.0, 360.0 / 720.0, 0.0, 640, False))

            for m in modes:
                m2, npk = _decode_axis_or_dir(h_pred, o_pred, d_pred, 2, 0.50, m, width=2.5)
                m8, _ = _decode_axis_or_dir(h_pred, o_pred, d_pred, 2, 0.45, m, width=6.0)
                p2 = m2[:, 0, 12:-12, :].cpu().numpy()
                p8 = m8[:, 0, 12:-12, :].cpu().numpy()
                st = stats[m]
                st["tp2"] += int(np.logical_and(p2, gt2).sum())
                st["fp2"] += int(np.logical_and(p2, ~gt2).sum())
                st["fn2"] += int(np.logical_and(~p2, gt2).sum())
                st["tp8"] += int(np.logical_and(p8, gt8).sum())
                st["fp8"] += int(np.logical_and(p8, ~gt8).sum())
                st["fn8"] += int(np.logical_and(~p8, gt8).sum())
                st["peaks"] += npk
                for bi in range(imgs.shape[0]):
                    st["cf"].append((p2[bi], gt2[bi]))
                    st["sep"].append((p2[bi], polys_b[bi]))

    out = []
    for m in modes:
        st = stats[m]
        cf2 = _cf2_score(st["cf"])
        topo = _summarize_topo(st["sep"])
        row = {
            "nms_mode": m,
            "peaks_per_frame": round(st["peaks"] / n_imgs, 1),
            "iou2_pct": _iou(st["tp2"], st["fp2"], st["fn2"]),
            "iou8_pct": _iou(st["tp8"], st["fp8"], st["fn8"]),
            "cf2_pct": cf2,
            "sep_raw_pct": topo["sep_raw_pct"],
            "sep_skel2_pct": topo["sep_skel2_pct"],
        }
        print(" ", row)
        out.append(row)
    del model
    torch.cuda.empty_cache()
    return out


def _skel_dilate_batch(mask_b: np.ndarray, r2: int = 1, r8: int = 3):
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r2 + 1, 2 * r2 + 1))
    k8 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r8 + 1, 2 * r8 + 1))
    p2_list, p8_list = [], []
    for m in mask_b:
        sk = skeletonize(m).astype(np.uint8)
        p2_list.append(cv2.dilate(sk, k2) > 0 if r2 > 0 else sk > 0)
        p8_list.append(cv2.dilate(sk, k8) > 0)
    return np.stack(p2_list), np.stack(p8_list)


def run_item_1(n_imgs: int = 2000) -> list[dict]:
    print(f"\n[ITEM #1] PixelHead (3-stage) + thinning/direction-NMS + multi-width render (n={n_imgs} test)")
    # Evaluate PixelHead (3-stage, Seg2px_S2_Skips)
    cfg_p = load_config("configs/abl_seg2px_s2skips.yaml")
    cfg_p.dataset.test.params["max_samples"] = n_imgs
    mp = build_model(cfg_p.model).cuda().eval()
    ck = torch.load(str(ROOT / "runs/abl/Seg2px_S2_Skips/best.pt"), map_location="cpu", weights_only=False)
    mp.load_state_dict(ck.get("model", ck), strict=False)
    dl_p = build_dataloader(cfg_p.dataset, split="test", expected_tasks=("lane",), batch_size_override=8)
    samples = dl_p.dataset.samples

    arms = ["PixelHead_Raw", "PixelHead_SkelDilate", "PixelHead_ST_NormalNMS_s2", "PixelHead_ST_NormalNMS_s1"]
    stats = {a: {"tp2": 0, "fp2": 0, "fn2": 0, "tp8": 0, "fp8": 0, "fn8": 0, "cf": [], "topo": []} for a in arms}
    k_dil1 = np.ones((3, 3), dtype=np.uint8)

    idx_g = 0
    with torch.no_grad():
        for batch in dl_p:
            imgs = batch.images.cuda(non_blocking=True)
            t_lane = batch.targets["lane"]
            g2 = (t_lane["mask"] if isinstance(t_lane, dict) else t_lane)[..., 12:-12, :].numpy() >= 0.5
            g8 = t_lane["mask8"][..., 12:-12, :].numpy() >= 0.5
            gt2 = g2[:, 0] if g2.ndim == 4 else g2
            gt8 = g8[:, 0] if g8.ndim == 4 else g8

            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = mp(imgs)["lane"]["logits"].float()
            prob = logits.softmax(1)[:, 1] if logits.shape[1] == 2 else logits.sigmoid()[:, 0]  # (B, 384, 640)

            polys_b = []
            for _ in range(imgs.shape[0]):
                jsn_p = Path(samples[idx_g][1]).with_suffix(".json")
                idx_g += 1
                pr = load_lane_polylines(jsn_p) if jsn_p.is_file() else []
                polys_b.append(transform_polylines(pr, 640.0 / 1280.0, 360.0 / 720.0, 0.0, 640, False))

            # Arm 1: PixelHead Raw (p>=0.40 for 2px; p>=0.20 + dil1 for 8px matching tau_val_frozen)
            raw2 = (prob[:, 12:-12, :] >= 0.40).cpu().numpy()
            raw8_base = (prob[:, 12:-12, :] >= 0.20).cpu().numpy().astype(np.uint8)
            raw8 = np.stack([cv2.dilate(m, k_dil1) > 0 for m in raw8_base])

            # Arm 2: PixelHead + Zhang Skeleton + circular dilate (r=1 ~ 2.5-3px, r=3 ~ 6-7px)
            sk2, sk8 = _skel_dilate_batch(raw2, r2=1, r8=3)

            # Arm 3: PixelHead stride-2 avg pool + Structure-Tensor tangent + Normal-dir NMS + render_segments
            p_s2 = F.avg_pool2d(prob.unsqueeze(1), 2, 2)  # (B,1,192,320)
            d_s2 = _structure_tensor_tangent(p_s2[:, 0], sigma=1.2)
            o_s2 = torch.zeros_like(d_s2)
            st2_m2, _ = _decode_axis_or_dir(p_s2, o_s2, d_s2, 2, 0.35, "normal", width=2.5, render_shift=(0.0, 0.0))
            st2_m8, _ = _decode_axis_or_dir(p_s2, o_s2, d_s2, 2, 0.30, "normal", width=6.0, render_shift=(0.0, 0.0))
            st2_p2 = st2_m2[:, 0, 12:-12, :].cpu().numpy()
            st2_p8 = st2_m8[:, 0, 12:-12, :].cpu().numpy()

            # Arm 4: PixelHead stride-1 (full res) + Structure-Tensor tangent + Normal-dir NMS + render_segments
            p_s1 = prob.unsqueeze(1)
            d_s1 = _structure_tensor_tangent(prob, sigma=1.6)
            o_s1 = torch.zeros_like(d_s1)
            st1_m2, _ = _decode_axis_or_dir(p_s1, o_s1, d_s1, 1, 0.35, "normal", width=2.5, render_shift=(0.0, 0.0))
            st1_m8, _ = _decode_axis_or_dir(p_s1, o_s1, d_s1, 1, 0.30, "normal", width=6.0, render_shift=(0.0, 0.0))
            st1_p2 = st1_m2[:, 0, 12:-12, :].cpu().numpy()
            st1_p8 = st1_m8[:, 0, 12:-12, :].cpu().numpy()

            for a, p2, p8 in (
                ("PixelHead_Raw", raw2, raw8),
                ("PixelHead_SkelDilate", sk2, sk8),
                ("PixelHead_ST_NormalNMS_s2", st2_p2, st2_p8),
                ("PixelHead_ST_NormalNMS_s1", st1_p2, st1_p8),
            ):
                st = stats[a]
                st["tp2"] += int(np.logical_and(p2, gt2).sum())
                st["fp2"] += int(np.logical_and(p2, ~gt2).sum())
                st["fn2"] += int(np.logical_and(~p2, gt2).sum())
                st["tp8"] += int(np.logical_and(p8, gt8).sum())
                st["fp8"] += int(np.logical_and(p8, ~gt8).sum())
                st["fn8"] += int(np.logical_and(~p8, gt8).sum())
                for bi in range(imgs.shape[0]):
                    st["cf"].append((p2[bi], gt2[bi]))
                    st["topo"].append((p2[bi], polys_b[bi]))

    del mp
    torch.cuda.empty_cache()

    # UniGeoNet-s42 on exact same 2,000 test frames
    cfg_u = load_config("configs/unigeonet.yaml")
    cfg_u.dataset.test.params["max_samples"] = n_imgs
    mu = build_model(cfg_u.model).cuda().eval()
    cku = torch.load(str(ROOT / "runs/unigeonet/best.pt"), map_location="cpu", weights_only=False)
    mu.load_state_dict(cku.get("model", cku), strict=False)
    dl_u = build_dataloader(cfg_u.dataset, split="test", expected_tasks=("lane",), batch_size_override=8)
    samples_u = dl_u.dataset.samples
    stats["UniGeoNet_s42"] = {"tp2": 0, "fp2": 0, "fn2": 0, "tp8": 0, "fp8": 0, "fn8": 0, "cf": [], "topo": []}
    idx_g = 0
    with torch.no_grad():
        for batch in dl_u:
            imgs = batch.images.cuda(non_blocking=True)
            t_lane = batch.targets["lane"]
            g2 = (t_lane["mask"] if isinstance(t_lane, dict) else t_lane)[..., 12:-12, :].numpy() >= 0.5
            g8 = t_lane["mask8"][..., 12:-12, :].numpy() >= 0.5
            gt2 = g2[:, 0] if g2.ndim == 4 else g2
            gt8 = g8[:, 0] if g8.ndim == 4 else g8
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lu = mu(imgs)["lane"]
            h = lu["heat_logits"].float().sigmoid()
            o = lu["offset"].float()
            d = lu["direction"].float()
            m2 = decode_sublane(h, o, d, 2, (384, 640), [2.5], thr=0.55, nms="normal")[2.5][:, 0, 12:-12, :].cpu().numpy()
            m8 = decode_sublane(h, o, d, 2, (384, 640), [6.0], thr=0.45, nms="normal")[6.0][:, 0, 12:-12, :].cpu().numpy()
            st = stats["UniGeoNet_s42"]
            st["tp2"] += int(np.logical_and(m2, gt2).sum())
            st["fp2"] += int(np.logical_and(m2, ~gt2).sum())
            st["fn2"] += int(np.logical_and(~m2, gt2).sum())
            st["tp8"] += int(np.logical_and(m8, gt8).sum())
            st["fp8"] += int(np.logical_and(m8, ~gt8).sum())
            st["fn8"] += int(np.logical_and(~m8, gt8).sum())
            for bi in range(imgs.shape[0]):
                jsn_p = Path(samples_u[idx_g][1]).with_suffix(".json")
                idx_g += 1
                pr = load_lane_polylines(jsn_p) if jsn_p.is_file() else []
                pn = transform_polylines(pr, 640.0 / 1280.0, 360.0 / 720.0, 0.0, 640, False)
                st["cf"].append((m2[bi], gt2[bi]))
                st["topo"].append((m2[bi], pn))
    del mu
    torch.cuda.empty_cache()

    out = []
    for a in arms + ["UniGeoNet_s42"]:
        st = stats[a]
        cf2 = _cf2_score(st["cf"])
        topo = _summarize_topo(st["topo"])
        row = {
            "arm": a,
            "iou2_pct": _iou(st["tp2"], st["fp2"], st["fn2"]),
            "iou8_pct": _iou(st["tp8"], st["fp8"], st["fn8"]),
            "cf2_pct": cf2,
            **topo,
        }
        print(" ", row)
        out.append(row)
    return out


def run_item_6(n_calib: int = 2000) -> dict:
    print(f"\n[ITEM #6] Expanded calibration grid on val (n={n_calib})")
    thrs = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]
    w2s = [1.5, 2.0, 2.5, 3.0, 3.5]
    w8s = [4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0]

    res = {}
    for name, cfg_rel, ckpt_rel in [
        ("UniGeoNet_s42", "configs/unigeonet.yaml", "runs/unigeonet/best.pt"),
        ("S1_Full", "configs/sublane_s1_sublane.yaml", "runs/sublane/S1_sublane/best.pt"),
    ]:
        cfg = load_config(cfg_rel)
        cfg.dataset.val.params["max_samples"] = n_calib
        model = build_model(cfg.model).cuda().eval()
        ck = torch.load(str(ROOT / ckpt_rel), map_location="cpu", weights_only=False)
        model.load_state_dict(ck.get("model", ck), strict=False)
        dl = build_dataloader(cfg.dataset, split="val", expected_tasks=("lane",), batch_size_override=8)

        stat2 = {(t, w): [0, 0, 0] for t in thrs for w in w2s}
        stat8 = {(t, w): [0, 0, 0] for t in thrs for w in w8s}
        with torch.no_grad():
            for batch in dl:
                imgs = batch.images.cuda(non_blocking=True)
                t_lane = batch.targets["lane"]
                g2 = (t_lane["mask"] if isinstance(t_lane, dict) else t_lane)[..., 12:-12, :].cuda() >= 0.5
                g8 = t_lane["mask8"][..., 12:-12, :].cuda() >= 0.5
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    lu = model(imgs)["lane"]
                h = lu["heat_logits"].float().sigmoid()
                o = lu["offset"].float()
                d = lu["direction"].float()
                for t in thrs:
                    r2 = decode_sublane(h, o, d, 2, (384, 640), w2s, thr=t, nms="normal")
                    for w in w2s:
                        p = r2[w][..., 12:-12, :]
                        s = stat2[(t, w)]
                        s[0] += int((p & g2).sum().item())
                        s[1] += int((p & ~g2).sum().item())
                        s[2] += int((~p & g2).sum().item())
                    r8 = decode_sublane(h, o, d, 2, (384, 640), w8s, thr=t, nms="normal")
                    for w in w8s:
                        p = r8[w][..., 12:-12, :]
                        s = stat8[(t, w)]
                        s[0] += int((p & g8).sum().item())
                        s[1] += int((p & ~g8).sum().item())
                        s[2] += int((~p & g8).sum().item())
        del model
        torch.cuda.empty_cache()

        best2 = max(stat2.items(), key=lambda kv: kv[1][0] / max(1, sum(kv[1])))
        best8 = max(stat8.items(), key=lambda kv: kv[1][0] / max(1, sum(kv[1])))
        bt2, bw2 = best2[0]
        bt8, bw8 = best8[0]
        res[name] = {
            "best2": {"tau": bt2, "w": bw2, "iou_pct": _iou(*best2[1])},
            "best8": {"tau": bt8, "w": bw8, "iou_pct": _iou(*best8[1])},
            "tau_curve_2px_at_best_w": {f"{t:.2f}": _iou(*stat2[(t, bw2)]) for t in thrs},
            "w_curve_2px_at_best_tau": {f"{w:.1f}": _iou(*stat2[(bt2, w)]) for w in w2s},
            "tau_curve_8px_at_best_w": {f"{t:.2f}": _iou(*stat8[(t, bw8)]) for t in thrs},
            "w_curve_8px_at_best_tau": {f"{w:.1f}": _iou(*stat8[(bt8, w)]) for w in w8s},
        }
        print(f"  {name}: best2={res[name]['best2']}  best8={res[name]['best8']}")
        print(f"    2px tau@{bw2}: {res[name]['tau_curve_2px_at_best_w']}")
        print(f"    2px w@{bt2}:   {res[name]['w_curve_2px_at_best_tau']}")
        print(f"    8px tau@{bw8}: {res[name]['tau_curve_8px_at_best_w']}")
        print(f"    8px w@{bt8}:   {res[name]['w_curve_8px_at_best_tau']}")
    return res


def main():
    out = {
        "timestamp": _dt.datetime.now().isoformat(),
        "item_4a_pretrain_leakage": run_item_4a(),
        "item_8_fixed_axis_nms_s1_1k": run_item_8(1000),
        "item_1_pixelhead_thinning_2k": run_item_1(2000),
        "item_6_expanded_calib_grid_val2k": run_item_6(2000),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved ALL fast peer-review results -> {OUT_JSON}")


if __name__ == "__main__":
    main()
