"""Mechanism-driven novelty validation audit on BDD100K locked test:
1. Locked-test 2,000-frame subset representativeness vs full 19,997 frames.
2. Offset stride-quantization proof: O=0 vs O_pred vs O_gt on stride=2 and stride=4.
3. Directional vs isotropic NMS proof: max3 / max5 / max7 vs Normal-NMS(T_pred) vs Normal-NMS(T_gt).
4. Double-line separation vs exact lane spacing curve f(d) across d in [2,3),[3,4),[4,5),[5,6),[6,8),[8,12] px.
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
import torch.nn.functional as F
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from core.config import load_config
from datasets import build_dataloader
from datasets.sublane_targets import build_sublane_targets, densify, load_lane_polylines, transform_polylines
from models.heads.sublane_head import _sample, render_segments
from models.meta_arch import build_model
from tools.eval_topology_metrics import load_paper_checkpoint

ROOT = Path(__file__).resolve().parents[2]


def _read_attr_one(jsn_path_str: str) -> tuple[str, int, int, int]:
    p = Path(jsn_path_str)
    clip = p.stem.split("-")[0]
    if not p.is_file():
        return clip, 0, 0, 0
    try:
        d = json.loads(p.read_text())
        a = d.get("attributes", {})
        return (
            clip,
            1 if a.get("timeofday") == "daytime" else 0,
            1 if a.get("timeofday") == "night" else 0,
            1 if a.get("weather") == "rainy" else 0,
        )
    except Exception:
        return clip, 0, 0, 0


def audit_subset_representativeness(samples: list) -> dict:
    paths = [str(Path(s[1]).with_suffix(".json")) for s in samples]
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(_read_attr_one, paths, chunksize=64))

    def _summ(rs):
        n = len(rs)
        clips = {r[0] for r in rs}
        return {
            "n_frames": n,
            "n_sessions": len(clips),
            "daytime_pct": round(100.0 * sum(r[1] for r in rs) / max(1, n), 2),
            "night_pct": round(100.0 * sum(r[2] for r in rs) / max(1, n), 2),
            "rainy_pct": round(100.0 * sum(r[3] for r in rs) / max(1, n), 2),
        }

    return {"full_test": _summ(rows), "first_2000": _summ(rows[:2000])}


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


def _decode_custom(
    heat: torch.Tensor,
    offset: torch.Tensor,
    direction: torch.Tensor,
    stride: int,
    thr: float,
    nms: str,
    width: float = 2.5,
    image_size: tuple[int, int] = (384, 640),
):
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
    if nms == "normal":
        nx, ny = -ty, tx
        base = torch.stack([xs.expand(b, h, w), ys.expand(b, h, w)], dim=-1)
        nvec = torch.stack([nx, ny], dim=-1)
        p_plus = _sample(heat, base + nvec)[:, 0]
        p_minus = _sample(heat, base - nvec)[:, 0]
        keep &= (heat[:, 0] >= p_plus) & (heat[:, 0] >= p_minus)
    elif nms in ("max3", "max5", "max7"):
        k = int(nms[3:])
        keep &= heat[:, 0] >= F.max_pool2d(heat, k, 1, k // 2)[:, 0]

    bi, ii, jj = keep.nonzero(as_tuple=True)
    cx = (jj.float() + 0.5 + offset[bi, 0, ii, jj].float()) * stride
    cy = (ii.float() + 0.5 + offset[bi, 1, ii, jj].float()) * stride
    centres = torch.stack([cx, cy], dim=1)
    tangents = torch.stack([tx[bi, ii, jj], ty[bi, ii, jj]], dim=1)
    seg_len = max(float(stride) * 1.3, 1.5)
    mask = render_segments(bi, centres, tangents, (b, image_size[0], image_size[1]), width, seg_len)
    return mask, bi, centres


def _parallel_sep_bins_one(args):
    pred_mask, polys_net, bins = args
    # Normalize to skel2 (1px skeleton dilated by 3x3 cross -> ~2px) for thickness-fair comparison
    sk = skeletonize(pred_mask).astype(np.uint8)
    k3 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    mask_s2 = cv2.dilate(sk, k3, iterations=1) > 0

    out_raw = {b[2]: [0, 0] for b in bins}
    out_s2 = {b[2]: [0, 0] for b in bins}
    if len(polys_net) < 2:
        return out_raw, out_s2

    # Sample each polyline at 2px spacing
    sampled = []
    for p in polys_net:
        pts, tan = densify([p], step=2.0)
        if len(pts) >= 6:
            sampled.append((pts, tan))
    if len(sampled) < 2:
        return out_raw, out_s2

    H, W = pred_mask.shape
    for i in range(len(sampled)):
        pi, ti = sampled[i]
        for j in range(i + 1, len(sampled)):
            pj, tj = sampled[j]
            tree_j = cKDTree(pj)
            dists, idxs = tree_j.query(pi, k=1, distance_upper_bound=12.0)
            valid = np.isfinite(dists) & (dists >= 2.0) & (dists <= 12.0)
            if valid.sum() < 6:
                continue
            v_idx = np.flatnonzero(valid)
            cos_sim = np.abs((ti[v_idx] * tj[idxs[v_idx]]).sum(axis=1))
            aligned = cos_sim >= 0.94
            if aligned.sum() < 6:
                continue
            for k_i in v_idx[aligned]:
                d_val = float(dists[k_i])
                bname = None
                for lo, hi, nm in bins:
                    if lo <= d_val < hi:
                        bname = nm
                        break
                if bname is None:
                    continue
                p1 = pi[k_i]
                p2 = pj[idxs[k_i]]
                mid = 0.5 * (p1 + p2)
                vec = p2 - p1
                nrm = np.linalg.norm(vec)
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
                for m_arr, out_d in ((pred_mask, out_raw), (mask_s2, out_s2)):
                    vals = m_arr[ry, rx].astype(np.int32)
                    runs = int(((vals[1:] == 1) & (vals[:-1] == 0)).sum() + (1 if vals[0] == 1 else 0))
                    out_d[bname][1] += 1
                    if runs >= 2:
                        out_d[bname][0] += 1
    return out_raw, out_s2


def audit_offset_and_nms(n_imgs: int = 1000) -> dict:
    # 1. Offset quantization on S1 (stride=2) and S1_abl_stride4 (stride=4)
    offset_results = []
    nms_results = []

    configs = [
        ("S1-Full (stride=2)", "configs/sublane_s1_sublane.yaml", ROOT / "runs/sublane/S1_sublane/best.pt", 2, 0.50, True),
        ("S1-Stride4 (stride=4)", "configs/sublane_s1_abl_stride4.yaml", ROOT / "runs/sublane/S1_abl_stride4/best.pt", 4, 0.50, False),
    ]

    for name, cfg_rel, ckpt_p, stride, thr, do_nms in configs:
        cfg = load_config(cfg_rel)
        cfg.dataset.test.params["max_samples"] = n_imgs
        model = build_model(cfg.model).cuda().eval()
        ckpt = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt.get("model", ckpt), strict=False)
        dl = build_dataloader(cfg.dataset, split="test", expected_tasks=("lane",), batch_size_override=8)
        samples = dl.dataset.samples

        # Modes for offset study
        off_modes = ["O=0", "O=pred", "O=gt"]
        off_stats = {m: {"tp2": 0, "fp2": 0, "fn2": 0, "mae_sum": 0.0, "sq_sum": 0.0, "n_pk": 0, "cf": []} for m in off_modes}

        nms_modes = ["max3", "max5", "max7", "normal_Tpred", "normal_Tgt"] if do_nms else []
        nms_stats = {m: {"tp2": 0, "fp2": 0, "fn2": 0, "tp8": 0, "fp8": 0, "fn8": 0, "peaks": 0, "cf": [], "sep_tasks": []} for m in nms_modes}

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

                # Build GT offset & direction tensors for this batch
                o_gt_list, d_gt_list, polys_batch = [], [], []
                for bi in range(imgs.shape[0]):
                    jsn_p = Path(samples[idx_g][1]).with_suffix(".json")
                    idx_g += 1
                    pr = load_lane_polylines(jsn_p) if jsn_p.is_file() else []
                    pn = transform_polylines(pr, 640.0 / 1280.0, 360.0 / 720.0, 12.0, 640, False)
                    tg = build_sublane_targets(pn, (384, 640), stride=stride)
                    o_gt_list.append(tg["offset"])
                    d_gt_list.append(tg["direction"])
                    polys_batch.append(transform_polylines(pr, 640.0 / 1280.0, 360.0 / 720.0, 0.0, 640, False))

                o_gt = torch.from_numpy(np.stack(o_gt_list)).to(imgs.device)
                d_gt = torch.from_numpy(np.stack(d_gt_list)).to(imgs.device)
                o_zero = torch.zeros_like(o_pred)

                # Offset study (always Normal-dir NMS with predicted T)
                for mname, o_use in (("O=0", o_zero), ("O=pred", o_pred), ("O=gt", o_gt)):
                    mask, bi_t, cen = _decode_custom(h_pred, o_use, d_pred, stride, thr, "normal", width=2.5)
                    p2 = mask[:, 0, 12:-12, :].cpu().numpy()
                    st = off_stats[mname]
                    st["tp2"] += int(np.logical_and(p2, gt2).sum())
                    st["fp2"] += int(np.logical_and(p2, ~gt2).sum())
                    st["fn2"] += int(np.logical_and(~p2, gt2).sum())
                    for bi in range(imgs.shape[0]):
                        st["cf"].append((p2[bi], gt2[bi]))
                        # 1D normal error on peaks inside active zone (y in [12, 372))
                        pts_gt, tan_gt = densify(polys_batch[bi], step=0.5)
                        if len(pts_gt) == 0:
                            continue
                        sel = (bi_t == bi)
                        if not sel.any():
                            continue
                        c_xy = cen[sel].cpu().numpy()
                        c_xy[:, 1] -= 12.0
                        in_z = (c_xy[:, 1] >= 0) & (c_xy[:, 1] < 360)
                        c_xy = c_xy[in_z]
                        if len(c_xy) == 0:
                            continue
                        tree = cKDTree(pts_gt)
                        dists, nn = tree.query(c_xy, k=1, distance_upper_bound=4.0)
                        ok = np.isfinite(dists)
                        if not ok.any():
                            continue
                        diff = c_xy[ok] - pts_gt[nn[ok]]
                        t_v = tan_gt[nn[ok]]
                        n_v = np.stack([-t_v[:, 1], t_v[:, 0]], axis=1)
                        e1d = np.abs((diff * n_v).sum(axis=1))
                        st["mae_sum"] += float(e1d.sum())
                        st["sq_sum"] += float((e1d ** 2).sum())
                        st["n_pk"] += int(len(e1d))

                # NMS study on S1 (stride=2)
                if do_nms:
                    for nm_key, nms_arg, d_use in (
                        ("max3", "max3", d_pred),
                        ("max5", "max5", d_pred),
                        ("max7", "max7", d_pred),
                        ("normal_Tpred", "normal", d_pred),
                        ("normal_Tgt", "normal", d_gt),
                    ):
                        m2, bi_t, _ = _decode_custom(h_pred, o_pred, d_use, stride, thr, nms_arg, width=2.5)
                        m8, _, _ = _decode_custom(h_pred, o_pred, d_use, stride, 0.45, nms_arg, width=6.0)
                        p2 = m2[:, 0, 12:-12, :].cpu().numpy()
                        p8 = m8[:, 0, 12:-12, :].cpu().numpy()
                        st = nms_stats[nm_key]
                        st["tp2"] += int(np.logical_and(p2, gt2).sum())
                        st["fp2"] += int(np.logical_and(p2, ~gt2).sum())
                        st["fn2"] += int(np.logical_and(~p2, gt2).sum())
                        st["tp8"] += int(np.logical_and(p8, gt8).sum())
                        st["fp8"] += int(np.logical_and(p8, ~gt8).sum())
                        st["fn8"] += int(np.logical_and(~p8, gt8).sum())
                        st["peaks"] += int(bi_t.numel())
                        for bi in range(imgs.shape[0]):
                            st["cf"].append((p2[bi], gt2[bi]))
                            st["sep_tasks"].append((p2[bi], polys_batch[bi], [(2.5, 10.0, "d2.5-10")]))

        with ProcessPoolExecutor(max_workers=8) as pool:
            for mname in off_modes:
                st = off_stats[mname]
                cf_res = list(pool.map(_cf2_one, st["cf"], chunksize=16))
                tpp = sum(r[0] for r in cf_res); np_ = sum(r[1] for r in cf_res)
                tpg = sum(r[2] for r in cf_res); ng = sum(r[3] for r in cf_res)
                pr = tpp / max(1, np_); rc = tpg / max(1, ng)
                cf2 = 100.0 * 2 * pr * rc / (pr + rc) if (pr + rc) else 0.0
                offset_results.append({
                    "model": name,
                    "stride": stride,
                    "theoretical_quant_rmse_px": round(stride / math.sqrt(12.0), 3),
                    "offset_mode": mname,
                    "iou2_pct": round(100.0 * st["tp2"] / max(1, st["tp2"] + st["fp2"] + st["fn2"]), 2),
                    "cf2_pct": round(cf2, 2),
                    "mae_1d_px": round(st["mae_sum"] / max(1, st["n_pk"]), 3),
                    "rmse_1d_px": round(math.sqrt(st["sq_sum"] / max(1, st["n_pk"])), 3),
                    "n_peaks": st["n_pk"],
                })
            if do_nms:
                for nm_key in nms_modes:
                    st = nms_stats[nm_key]
                    cf_res = list(pool.map(_cf2_one, st["cf"], chunksize=16))
                    tpp = sum(r[0] for r in cf_res); np_ = sum(r[1] for r in cf_res)
                    tpg = sum(r[2] for r in cf_res); ng = sum(r[3] for r in cf_res)
                    pr = tpp / max(1, np_); rc = tpg / max(1, ng)
                    cf2 = 100.0 * 2 * pr * rc / (pr + rc) if (pr + rc) else 0.0
                    sep_res = list(pool.map(_parallel_sep_bins_one, st["sep_tasks"], chunksize=16))
                    hits = sum(r[0]["d2.5-10"][0] for r in sep_res)
                    tots = sum(r[0]["d2.5-10"][1] for r in sep_res)
                    nms_results.append({
                        "model": name,
                        "nms_mode": nm_key,
                        "peaks_per_frame": round(st["peaks"] / max(1, n_imgs), 1),
                        "iou2_pct": round(100.0 * st["tp2"] / max(1, st["tp2"] + st["fp2"] + st["fn2"]), 2),
                        "iou8_pct": round(100.0 * st["tp8"] / max(1, st["tp8"] + st["fp8"] + st["fn8"]), 2),
                        "cf2_pct": round(cf2, 2),
                        "double_line_sep_raw_pct": round(100.0 * hits / max(1, tots), 2),
                    })
        del model
        torch.cuda.empty_cache()

    return {"offset_quantization": offset_results, "nms_comparison": nms_results}


def audit_separation_vs_distance(n_imgs: int = 2000) -> list[dict]:
    bins = [
        (2.0, 3.0, "2-3px"),
        (3.0, 4.0, "3-4px"),
        (4.0, 5.0, "4-5px"),
        (5.0, 6.0, "5-6px"),
        (6.0, 8.0, "6-8px"),
        (8.0, 12.0, "8-12px"),
    ]
    specs = [
        ("TriLiteNet-Base (8 px)", "configs/trilitenet_bdd100k_base.yaml", str(ROOT / "checkpoints/trilitenet/base.pth"), "auto", "seg", 0.60),
        ("RoadGraphFormer (8 px)", "configs/roadgraphformer_bdd100k_8px.yaml", str(ROOT / "runs/roadgraphformer_8px/best.pt"), None, "seg", 0.50),
        ("PixelHead (3 ep, 2 px)", "configs/abl_seg2px_s2skips.yaml", str(ROOT / "runs/abl/Seg2px_S2_Skips/best.pt"), None, "seg", 0.45),
        ("UniGeoNet-8ep (s42, w=2.5)", "configs/sublane_s2_e1_samebudget.yaml", str(ROOT / "runs/unigeo_v2/E1_sublane_samebudget/best.pt"), None, "geo", 0.55),
    ]
    out_rows = []
    for name, cfg_rel, ckpt_p, fam, mode, thr in specs:
        cfg = load_config(cfg_rel)
        cfg.dataset.test.params["max_samples"] = n_imgs
        m = build_model(cfg.model).cuda().eval()
        if fam is not None:
            load_paper_checkpoint(m, ckpt_p, family=fam)
        else:
            ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            m.load_state_dict(ck.get("model", ck), strict=False)
        dl = build_dataloader(cfg.dataset, split="test", expected_tasks=("lane",), batch_size_override=8)
        samples = dl.dataset.samples
        tasks = []
        idx_g = 0
        with torch.no_grad():
            for batch in dl:
                imgs = batch.images.cuda(non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    lane = m(imgs)["lane"]
                if mode == "geo":
                    h = torch.sigmoid(lane["heat_logits"].float())
                    o = lane["offset"].float()
                    d = lane["direction"].float()
                    mask, _, _ = _decode_custom(h, o, d, 2, thr, "normal", width=2.5)
                    pred_b = mask[:, 0, 12:-12, :].cpu().numpy()
                else:
                    lg = lane["logits"].float()
                    pr = torch.softmax(lg, dim=1)[:, 1] if lg.shape[1] == 2 else torch.sigmoid(lg[:, 0])
                    pred_b = (pr[:, 12:-12, :] >= thr).cpu().numpy()
                for bi in range(imgs.shape[0]):
                    jsn_p = Path(samples[idx_g][1]).with_suffix(".json")
                    idx_g += 1
                    pr_p = load_lane_polylines(jsn_p) if jsn_p.is_file() else []
                    pn = transform_polylines(pr_p, 640.0 / 1280.0, 360.0 / 720.0, 0.0, 640, False)
                    tasks.append((pred_b[bi], pn, bins))
        with ProcessPoolExecutor(max_workers=8) as pool:
            res = list(pool.map(_parallel_sep_bins_one, tasks, chunksize=16))
        raw_pct, s2_pct, counts = {}, {}, {}
        for _, _, nm in bins:
            hr = sum(r[0][nm][0] for r in res); tr = sum(r[0][nm][1] for r in res)
            hs = sum(r[1][nm][0] for r in res); ts = sum(r[1][nm][1] for r in res)
            raw_pct[nm] = round(100.0 * hr / max(1, tr), 2)
            s2_pct[nm] = round(100.0 * hs / max(1, ts), 2)
            counts[nm] = tr
        out_rows.append({"model": name, "raw_sep_by_dist_pct": raw_pct, "skel2_sep_by_dist_pct": s2_pct, "ray_counts": counts})
        print(f"[Sep vs Dist] {name}: skel2={s2_pct}", flush=True)
        del m
        torch.cuda.empty_cache()
    return out_rows


def main() -> None:
    cfg = load_config("configs/trilitenet_bdd100k_base.yaml")
    dl_full = build_dataloader(cfg.dataset, split="test", expected_tasks=("lane",), batch_size_override=8)
    print("Step 1: Auditing 2,000-frame locked-test subset representativeness...", flush=True)
    rep = audit_subset_representativeness(dl_full.dataset.samples)
    print("Representativeness:", json.dumps(rep), flush=True)

    print("Step 2: Auditing offset stride quantization & NMS variants (n=1000 test)...", flush=True)
    mech = audit_offset_and_nms(n_imgs=1000)
    print("Offset quantization:", json.dumps(mech["offset_quantization"], indent=2), flush=True)
    print("NMS comparison:", json.dumps(mech["nms_comparison"], indent=2), flush=True)

    print("Step 3: Auditing Double-Line Separation = f(Lane Distance) (n=2000 test)...", flush=True)
    sep_dist = audit_separation_vs_distance(n_imgs=2000)

    out_p = ROOT / "runs/rev_eval/mechanism_audit_test_2k.json"
    out_p.write_text(json.dumps({
        "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
        "subset_representativeness": rep,
        **mech,
        "separation_vs_distance": sep_dist,
    }, indent=2) + "\n")
    print(f"Saved mechanism audit -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
