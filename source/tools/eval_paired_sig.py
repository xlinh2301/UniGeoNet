"""Paired statistical significance on BDD100K (val or locked test): session-clustered bootstrap + Holm correction.

Preserves legacy single-command behavior when called without ``--spec-a``/``--spec-b``.
With ``--spec-a`` and ``--spec-b`` (repeatable for multi-seed arms), computes per-frame
IoU@2px, IoU@8px, Chamfer-F (2/4/8 px), and double-line separation (hit/total rays),
caches per-model arrays, runs session-clustered bootstrap (cluster = 8-hex clip prefix),
session-level paired t-test & Wilcoxon, and Holm-Bonferroni correction across the comparison family.
"""

from __future__ import annotations

import argparse
import copy
import datetime as _dt
import json
import shlex
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

import datasets, losses, models  # noqa: F401
from core.config import load_config
from datasets import build_dataloader
from datasets.sublane_targets import load_lane_polylines, transform_polylines
from models import build_model
from models.heads.laneaf_head import decode_laneaf_sample, render_polylines_mask
from models.heads.sublane_head import decode_sublane
from models.paper_checkpoints import load_paper_checkpoint
from tools.eval_doubleline_fair import _sep_counts
from tools.eval_topology_metrics import _detect_topology_regions

_TAUS = (1.0, 2.0, 4.0)  # 2px, 4px, 8px at 1280x720


def _chamfer_and_dbl_worker(
    args: tuple[np.ndarray, np.ndarray, list[Any]],
) -> list[tuple[float, float, float, int, int]]:
    """Return per-frame (cf2, cf4, cf8, dbl_hit, dbl_tot) for one batch."""
    pred2_b, gt2_b, pairs_b = args
    out: list[tuple[float, float, float, int, int]] = []
    for i in range(gt2_b.shape[0]):
        g2 = gt2_b[i]
        p2 = pred2_b[i]
        if not g2.any():
            cf2 = cf4 = cf8 = float("nan")
        else:
            g_sk = skeletonize(g2)
            n_g = int(g_sk.sum())
            p_sk = skeletonize(p2) if p2.any() else p2
            n_p = int(p_sk.sum())
            if n_p == 0 or n_g == 0:
                cf2 = cf4 = cf8 = 0.0
            else:
                dt_g = cv2.distanceTransform((~g_sk).astype(np.uint8), cv2.DIST_L2, 3)
                dt_p = cv2.distanceTransform((~p_sk).astype(np.uint8), cv2.DIST_L2, 3)
                d_p2g = dt_g[p_sk]
                d_g2p = dt_p[g_sk]
                cfs = []
                for t in _TAUS:
                    pr = float((d_p2g <= t).sum()) / n_p
                    rc = float((d_g2p <= t).sum()) / n_g
                    cfs.append(2.0 * pr * rc / max(1e-8, pr + rc))
                cf2, cf4, cf8 = cfs
        pairs = pairs_b[i]
        if pairs:
            dh, dt = _sep_counts(p2.astype(bool), pairs, (2.5, 10.0))
        else:
            dh, dt = 0, 0
        out.append((cf2, cf4, cf8, dh, dt))
    return out


def _gt_pairs_for_sample(jsn_p_str: str) -> list[Any]:
    jsn_p = Path(jsn_p_str)
    if not jsn_p.is_file():
        return []
    polys_raw = load_lane_polylines(jsn_p)
    if not polys_raw:
        return []
    polys_net = transform_polylines(polys_raw, 640.0 / 1280.0, 360.0 / 720.0, 0.0, 640, False)
    _, _, _, _, pairs = _detect_topology_regions(polys_net, 360, 640)
    return pairs


def _build_gt_pairs_cache(samples: list[Any], max_imgs: int, workers: int) -> list[list[Any]]:
    n = min(len(samples), max_imgs) if max_imgs > 0 else len(samples)
    paths = [str(Path(samples[i][1]).with_suffix(".json")) for i in range(n)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_gt_pairs_for_sample, paths, chunksize=64))


@torch.no_grad()
def collect_model_metrics(
    name: str,
    cfg_p: str,
    ckpt_p: str,
    mode: str,
    thr2: float,
    param2: float,
    thr8: float,
    param8: float,
    split: str = "val",
    batch_size: int = 8,
    num_workers: int = 4,
    cpu_workers: int = 4,
    max_imgs: int = 0,
    cache_path: Path | None = None,
    gt_pairs_cache: list[list[Any]] | None = None,
) -> dict[str, np.ndarray]:
    """Collect per-image metrics for one model (reading/writing ``cache_path`` if set)."""
    if cache_path is not None and cache_path.is_file():
        z = np.load(cache_path, allow_pickle=False)
        return {k: z[k] for k in z.files}

    cfg = load_config(
        cfg_p,
        overrides=[
            f"dataset.num_workers={num_workers}",
            "dataset.val.params.max_samples=null",
            "dataset.val.params.lane_mask8=true",
            "dataset.val.params.lane_thickness=2",
        ],
    )
    if split == "test":
        cfg.dataset.test = copy.deepcopy(cfg.dataset.val)
        cfg.dataset.test.params["split"] = "test"
        cfg.dataset.test.params["max_samples"] = max_imgs if max_imgs > 0 else None
    elif max_imgs > 0:
        cfg.dataset.val.params["max_samples"] = max_imgs

    model = build_model(cfg.model).cuda().eval()
    if mode == "auto":
        load_paper_checkpoint(model, ckpt_p, family="auto", strict=True)
    else:
        raw = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        model.load_state_dict(raw.get("model", raw), strict=True)
    is_geo = mode == "geo"
    if is_geo and hasattr(model, "heads") and "lane" in model.heads and hasattr(model.heads["lane"], "decode_on_eval"):
        model.heads["lane"].decode_on_eval = False

    dl = build_dataloader(cfg.dataset, split=split, expected_tasks=("lane",), batch_size_override=batch_size)
    samples = dl.dataset.samples
    if gt_pairs_cache is None:
        gt_pairs_cache = _build_gt_pairs_cache(samples, max_imgs, cpu_workers)

    sids: list[str] = []
    ious2: list[float] = []
    ious8: list[float] = []
    futures = []
    idx_tot = 0

    with ProcessPoolExecutor(max_workers=cpu_workers) as pool:
        for b in dl:
            imgs = b.images.cuda()
            bsz = imgs.shape[0]
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(imgs)["lane"]
            tl = b.targets["lane"]
            gt2 = (tl["mask"] if isinstance(tl, dict) else tl)[..., 12:-12, :].cuda() >= 0.5
            gt8 = tl["mask8"][..., 12:-12, :].cuda() >= 0.5

            if is_geo and "haf" in out:
                probs_np = out["mask_logits"].sigmoid().float().cpu().numpy()
                hafs_np = out["haf"].float().cpu().numpy()
                vafs_np = out["vaf"].float().cpu().numpy()
                def _laf(t_v: float, w_v: float) -> torch.Tensor:
                    ms = [render_polylines_mask(decode_laneaf_sample(probs_np[bi, 0], hafs_np[bi, 0], vafs_np[bi], stride=2, thr=t_v), (384, 640), [w_v], imgs.device)[w_v][..., 12:-12, :] for bi in range(bsz)]
                    return torch.cat(ms, dim=0)
                p2 = _laf(float(thr2), float(param2))
                p8 = _laf(float(thr8), float(param8))
            elif is_geo:
                heat, off, direc = out["heat_logits"].sigmoid(), out["offset"], out["direction"]
                if float(thr2) == float(thr8):
                    ren = decode_sublane(heat, off, direc, 2, (384, 640), list({float(param2), float(param8)}), thr=float(thr2), nms="normal")
                    p2, p8 = ren[float(param2)][..., 12:-12, :], ren[float(param8)][..., 12:-12, :]
                else:
                    p2 = decode_sublane(heat, off, direc, 2, (384, 640), [float(param2)], thr=float(thr2), nms="normal")[float(param2)][..., 12:-12, :]
                    p8 = decode_sublane(heat, off, direc, 2, (384, 640), [float(param8)], thr=float(thr8), nms="normal")[float(param8)][..., 12:-12, :]
            else:
                lg = out["logits"].float()
                prob = lg.softmax(1)[:, 1:2] if lg.shape[1] == 2 else torch.sigmoid(lg)
                def _mk(t: float, d: float) -> torch.Tensor:
                    pb = (prob >= float(t)).float()
                    if int(d) > 0:
                        pb = F.max_pool2d(pb, 2 * int(d) + 1, 1, int(d))
                    return pb.bool()[..., 12:-12, :]
                p2, p8 = _mk(thr2, param2), _mk(thr8, param8)

            valid_gt = gt2.flatten(1).any(dim=1)
            tp2 = (p2 & gt2).flatten(1).sum(dim=1).float()
            un2 = (p2 | gt2).flatten(1).sum(dim=1).float().clamp(min=1.0)
            tp8 = (p8 & gt8).flatten(1).sum(dim=1).float()
            un8 = (p8 | gt8).flatten(1).sum(dim=1).float().clamp(min=1.0)
            v2 = torch.where(valid_gt, tp2 / un2, torch.nan).cpu().numpy()
            v8 = torch.where(valid_gt, tp8 / un8, torch.nan).cpu().numpy()

            p2_np = p2[:, 0].cpu().numpy()
            gt2_np = gt2[:, 0].cpu().numpy()
            pairs_slice = gt_pairs_cache[idx_tot: idx_tot + bsz]
            futures.append(pool.submit(_chamfer_and_dbl_worker, (p2_np, gt2_np, pairs_slice)))

            for bi in range(bsz):
                sids.append(str(samples[idx_tot + bi][0]))
                ious2.append(float(v2[bi]))
                ious8.append(float(v8[bi]))
            idx_tot += bsz
            if max_imgs > 0 and idx_tot >= max_imgs:
                break

        rows = []
        for fut in futures:
            rows.extend(fut.result())

    cf2 = np.asarray([r[0] for r in rows], dtype=np.float64)
    cf4 = np.asarray([r[1] for r in rows], dtype=np.float64)
    cf8 = np.asarray([r[2] for r in rows], dtype=np.float64)
    dbl_hit = np.asarray([r[3] for r in rows], dtype=np.int64)
    dbl_tot = np.asarray([r[4] for r in rows], dtype=np.int64)
    sessions = np.asarray([s.split("-")[0] for s in sids])

    data = {
        "sids": np.asarray(sids),
        "sessions": sessions,
        "iou2": np.asarray(ious2[: len(rows)], dtype=np.float64),
        "iou8": np.asarray(ious8[: len(rows)], dtype=np.float64),
        "chamfer2": cf2,
        "chamfer4": cf4,
        "chamfer8": cf8,
        "dbl_hit": dbl_hit,
        "dbl_tot": dbl_tot,
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **data)

    del model
    torch.cuda.empty_cache()
    print(f"[sig] collected {name} ({split}, n={len(rows)})", flush=True)
    return data


def _collect_per_image_iou(
    cfg_p: str,
    ckpt_p: str,
    mode: str,
    thr2: float,
    param2: float,
    thr8: float,
    param8: float,
    batch_size: int = 16,
    max_imgs: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Legacy entrypoint wrapper kept for backwards compatibility."""
    d = collect_model_metrics("legacy", cfg_p, ckpt_p, mode, thr2, param2, thr8, param8, split="val", batch_size=batch_size, max_imgs=max_imgs)
    return d["iou2"], d["iou8"]


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values."""
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        prev = max(prev, val)
        adj[idx] = prev
    return adj


def session_cluster_compare(
    sessions: np.ndarray,
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
    weight_den: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compare per-image metric ``a_vals`` vs ``b_vals`` clustered by ``sessions`` (8-hex clip prefix).

    If ``weight_den`` is None, averages valid frames (ignoring NaNs). If ``weight_den`` is provided
    (e.g. ``dbl_tot`` rays per frame where ``a_vals``/``b_vals`` are hit counts), computes ratio
    ``sum(hits) / sum(weight_den)`` per cluster resample.
    """
    if weight_den is None:
        valid = ~np.isnan(a_vals) & ~np.isnan(b_vals)
        sess_v = sessions[valid]
        va, vb = a_vals[valid], b_vals[valid]
        uniq_sess, inv = np.unique(sess_v, return_inverse=True)
        n_s = len(uniq_sess)
        sum_a = np.bincount(inv, weights=va, minlength=n_s)
        sum_b = np.bincount(inv, weights=vb, minlength=n_s)
        cnt_s = np.bincount(inv, minlength=n_s).astype(np.float64)
        mean_a = float(va.mean())
        mean_b = float(vb.mean())
        sess_a = sum_a / np.maximum(1.0, cnt_s)
        sess_b = sum_b / np.maximum(1.0, cnt_s)
    else:
        pos = weight_den > 0
        sess_v = sessions[pos]
        ha, hb, den = a_vals[pos].astype(np.float64), b_vals[pos].astype(np.float64), weight_den[pos].astype(np.float64)
        uniq_sess, inv = np.unique(sess_v, return_inverse=True)
        n_s = len(uniq_sess)
        sum_a = np.bincount(inv, weights=ha, minlength=n_s)
        sum_b = np.bincount(inv, weights=hb, minlength=n_s)
        cnt_s = np.bincount(inv, weights=den, minlength=n_s)
        mean_a = float(ha.sum() / max(1.0, den.sum()))
        mean_b = float(hb.sum() / max(1.0, den.sum()))
        sess_a = sum_a / np.maximum(1.0, cnt_s)
        sess_b = sum_b / np.maximum(1.0, cnt_s)

    diff_s = sess_a - sess_b
    delta = mean_a - mean_b
    t_res = stats.ttest_rel(sess_a, sess_b)
    nz_s = diff_s[diff_s != 0.0]
    w_res = stats.wilcoxon(nz_s, alternative="two-sided") if len(nz_s) > 0 else None

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_s, size=(n_boot, n_s))
    b_a = sum_a[idx].sum(axis=1) / np.maximum(1.0, cnt_s[idx].sum(axis=1))
    b_b = sum_b[idx].sum(axis=1) / np.maximum(1.0, cnt_s[idx].sum(axis=1))
    boot_delta = b_a - b_b
    ci_lo, ci_hi = np.percentile(boot_delta, [2.5, 97.5])
    p_boot = float(2.0 * min((boot_delta <= 0.0).mean(), (boot_delta >= 0.0).mean()))
    p_boot = max(p_boot, 1.0 / float(n_boot + 1))

    return {
        "n_frames": int(len(sess_v)),
        "n_sessions": int(n_s),
        "mean_a_pct": round(100.0 * mean_a, 3),
        "mean_b_pct": round(100.0 * mean_b, 3),
        "delta_pp": round(100.0 * delta, 3),
        "ci95_pp": [round(100.0 * float(ci_lo), 3), round(100.0 * float(ci_hi), 3)],
        "session_win_rate_pct": round(float((diff_s > 0).mean() * 100.0), 2),
        "p_boot": p_boot,
        "p_session_ttest": float(t_res.pvalue),
        "p_session_wilcoxon": float(w_res.pvalue) if w_res is not None else 1.0,
    }


def _compare(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict:
    """Legacy frame-level helper kept for backwards compatibility."""
    valid = ~np.isnan(a) & ~np.isnan(b)
    va, vb = a[valid], b[valid]
    diff = va - vb
    t_res = stats.ttest_rel(va, vb)
    w_res = stats.wilcoxon(diff, alternative="greater")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    sd_diff = float(diff.std(ddof=1))
    cohen_dz = float(diff.mean()) / max(1e-12, sd_diff)
    nz = diff[diff != 0.0]
    rank_biserial = float((nz > 0).sum() - (nz < 0).sum()) / max(1.0, float(len(nz)))
    return {
        "n_valid_frames": int(len(diff)),
        "mean_a": round(float(va.mean()), 5),
        "mean_b": round(float(vb.mean()), 5),
        "mean_diff": round(float(diff.mean()), 5),
        "sd_diff": round(sd_diff, 5),
        "cohen_dz": round(cohen_dz, 3),
        "rank_biserial_r": round(rank_biserial, 3),
        "ci95_diff": [round(float(ci_lo), 5), round(float(ci_hi), 5)],
        "win_rate_pct": round(float((diff > 0).mean() * 100.0), 2),
        "ttest_p": float(t_res.pvalue),
        "wilcoxon_p": float(w_res.pvalue),
    }


def _aggregate_seed_group(models_data: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Average per-frame scores across seeds (identical frame ordering assumed)."""
    ref = models_data[0]
    for m in models_data[1:]:
        if not np.array_equal(ref["sids"], m["sids"]):
            raise ValueError("Mismatched sample ordering across models in seed group")
    out: dict[str, np.ndarray] = {"sids": ref["sids"], "sessions": ref["sessions"], "dbl_tot": ref["dbl_tot"]}
    for k in ("iou2", "iou8", "chamfer2", "chamfer4", "chamfer8"):
        stack = np.stack([m[k] for m in models_data], axis=0)
        out[k] = np.nanmean(stack, axis=0)
    out["dbl_hit"] = np.mean(np.stack([m["dbl_hit"].astype(np.float64) for m in models_data], axis=0), axis=0)
    return out


def _resolve_tau(spec_name: str, tau_tbl: dict[str, Any] | None, tau_map: dict[str, str], is_geo: bool) -> tuple[float, float, float, float]:
    if tau_tbl is None:
        return (0.55, 2.5, 0.55, 6.0) if is_geo else (0.50, 0, 0.50, 0)
    k = tau_map.get(spec_name, spec_name)
    if k not in tau_tbl:
        raise KeyError(f"Missing '{spec_name}' (key '{k}') in --tau-from")
    r = tau_tbl[k]
    return float(r["best2"][0]), float(r["best2"][1]), float(r["best8"][0]), float(r["best8"][1])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "runs/unigeonet/q1_paired_sig.json"))
    p.add_argument("--max-imgs", type=int, default=0)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--tau-from", default=None, help="JSON list with val-calibrated best2/best8 thresholds")
    p.add_argument("--tau-map", action="append", default=[], help="SpecName=NameInTauJson")
    p.add_argument("--spec-a", action="append", default=[], help="Arm A spec(s): Name|cfg|ckpt|mode(geo/seg/auto)")
    p.add_argument("--spec-b", action="append", default=[], help="Arm B group spec(s), grouped as label::Name|cfg|ckpt|mode or just Name|cfg|ckpt|mode")
    p.add_argument("--arm-a-name", default="UniGeoNet")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--cpu-workers", type=int, default=4)
    p.add_argument("--cache-dir", default=None, help="Optional directory to cache per-model .npz arrays")
    args = p.parse_args()

    if not args.spec_a and not args.spec_b:
        s42_2, s42_8 = _collect_per_image_iou(
            "configs/unigeonet.yaml",
            str(Path(__file__).resolve().parents[2] / "runs/unigeonet/best.pt"),
            "geo", 0.55, 2.5, 0.55, 6.0, max_imgs=args.max_imgs,
        )
        base_2, base_8 = _collect_per_image_iou(
            "configs/trilitenet_bdd100k_base.yaml",
            str(Path(__file__).resolve().parents[2] / "checkpoints/trilitenet/base.pth"),
            "auto", 0.50, 0, 0.50, 0, max_imgs=args.max_imgs,
        )
        seg2_2, seg2_8 = _collect_per_image_iou(
            "configs/trilitenet_2px.yaml",
            str(Path(__file__).resolve().parents[2] / "runs/trilitenet_2px/best.pt"),
            "seg", 0.50, 0, 0.50, 3, max_imgs=args.max_imgs,
        )
        report = {
            "iou2_vs_TriLiteNet_Base": _compare(s42_2, base_2),
            "iou8_vs_TriLiteNet_Base": _compare(s42_8, base_8),
            "iou2_vs_TriLiteNet_S2_2px": _compare(s42_2, seg2_2),
            "iou8_vs_TriLiteNet_S2_2px": _compare(s42_8, seg2_8),
        }
        print(json.dumps(report, indent=2), flush=True)
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n")
        return

    tau_tbl = None
    if args.tau_from:
        tau_tbl = {r["model"]: r for r in json.loads(Path(args.tau_from).read_text())}
    tau_map = dict(m.split("=", 1) for m in args.tau_map)
    cache_dir = Path(args.cache_dir) if args.cache_dir else None

    # Parse spec-b groups: optional "GroupName::Name|cfg|ckpt|mode"
    groups_b: dict[str, list[str]] = {}
    for sb in args.spec_b:
        if "::" in sb:
            gname, sp = sb.split("::", 1)
        else:
            gname, sp = sb.split("|", 1)[0], sb
        groups_b.setdefault(gname, []).append(sp)

    # Precompute GT parallel pairs once across all models
    first_cfg_p = args.spec_a[0].split("|")[1]
    base_cfg = load_config(first_cfg_p, overrides=["dataset.val.params.max_samples=null", "dataset.val.params.lane_mask8=true"])
    if args.split == "test":
        base_cfg.dataset.test = copy.deepcopy(base_cfg.dataset.val)
        base_cfg.dataset.test.params["split"] = "test"
        base_cfg.dataset.test.params["max_samples"] = args.max_imgs if args.max_imgs > 0 else None
    elif args.max_imgs > 0:
        base_cfg.dataset.val.params["max_samples"] = args.max_imgs
    dl_ref = build_dataloader(base_cfg.dataset, split=args.split, expected_tasks=("lane",), batch_size_override=args.batch_size)
    gt_pairs_cache = _build_gt_pairs_cache(dl_ref.dataset.samples, args.max_imgs, args.cpu_workers)
    del dl_ref

    def _run_spec(sp: str) -> dict[str, np.ndarray]:
        nm, cfg_p, ck_p, md = sp.split("|")
        t2, p2, t8, p8 = _resolve_tau(nm, tau_tbl, tau_map, md == "geo")
        c_p = (cache_dir / f"{args.split}_{nm}.npz") if cache_dir else None
        return collect_model_metrics(
            nm, cfg_p, ck_p, md, t2, p2, t8, p8,
            split=args.split, batch_size=args.batch_size, num_workers=args.num_workers,
            cpu_workers=args.cpu_workers, max_imgs=args.max_imgs, cache_path=c_p, gt_pairs_cache=gt_pairs_cache,
        )

    arm_a_models = [_run_spec(sp) for sp in args.spec_a]
    arm_a = _aggregate_seed_group(arm_a_models)

    comparisons: list[tuple[str, str, dict[str, Any]]] = []
    for gname, specs in groups_b.items():
        arm_b = _aggregate_seed_group([_run_spec(sp) for sp in specs])
        if not np.array_equal(arm_a["sids"], arm_b["sids"]):
            raise ValueError(f"Sample mismatch between {args.arm_a_name} and {gname}")
        for mkey in ("iou2", "iou8", "chamfer2", "chamfer4", "chamfer8"):
            comparisons.append((gname, mkey, session_cluster_compare(
                arm_a["sessions"], arm_a[mkey], arm_b[mkey], n_boot=args.n_boot, seed=args.seed
            )))
        comparisons.append((gname, "doubleline_sep", session_cluster_compare(
            arm_a["sessions"], arm_a["dbl_hit"], arm_b["dbl_hit"], n_boot=args.n_boot, seed=args.seed, weight_den=arm_a["dbl_tot"]
        )))

    p_boot_holm = holm_bonferroni([c[2]["p_boot"] for c in comparisons])
    p_t_holm = holm_bonferroni([c[2]["p_session_ttest"] for c in comparisons])
    p_w_holm = holm_bonferroni([c[2]["p_session_wilcoxon"] for c in comparisons])
    results: dict[str, dict[str, Any]] = {}
    for i, (gname, mkey, stat_d) in enumerate(comparisons):
        stat_d["p_holm_boot"] = p_boot_holm[i]
        stat_d["p_holm_ttest"] = p_t_holm[i]
        stat_d["p_holm_wilcoxon"] = p_w_holm[i]
        results.setdefault(f"{args.arm_a_name}_vs_{gname}", {})[mkey] = stat_d

    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).resolve().parent).stdout.strip()
    except Exception:
        head = None

    payload = {
        "provenance": {
            "git_head": head,
            "cmd": " ".join(shlex.quote(x) for x in sys.argv),
            "timestamp": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "split": args.split,
            "n_boot": args.n_boot,
            "cluster_unit": "8-hex session clip_id",
            "holm_family_size": len(comparisons),
            "arm_a": args.spec_a,
            "arms_b": groups_b,
        },
        "comparisons": results,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved session-clustered paired significance -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
