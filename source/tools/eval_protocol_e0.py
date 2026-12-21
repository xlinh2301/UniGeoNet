"""E0 Unified Protocol Evaluation: Full 9,996 BDD100K val, Val-Calibrated Thresholds, and Chamfer-F (fast multi-core)."""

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
from skimage.morphology import skeletonize

import datasets, losses, models  # noqa: F401
from core.config import load_config
from datasets import build_dataloader
from models import build_model
from models.heads.sublane_head import decode_sublane
from models.heads.laneaf_head import decode_laneaf_sample, render_polylines_mask
from models.paper_checkpoints import load_paper_checkpoint

_TAUS = (1.0, 2.0, 4.0)  # 2px, 4px, 8px at 1280x720


def _chamfer_batch_worker(args: tuple[np.ndarray, np.ndarray, np.ndarray]) -> list[dict[float, list[int]]]:
    p_def_b, p_cal_b, gt2_b = args
    res: list[dict[float, list[int]]] = []
    for i in range(gt2_b.shape[0]):
        g_sk = skeletonize(gt2_b[i]) if gt2_b[i].any() else gt2_b[i]
        n_g = int(g_sk.sum())
        dt_g = cv2.distanceTransform((~g_sk).astype(np.uint8), cv2.DIST_L2, 3) if n_g > 0 else None

        row: dict[float, list[int]] = {}
        for tag, pred in (("def", p_def_b[i]), ("cal", p_cal_b[i])):
            p_sk = skeletonize(pred) if pred.any() else pred
            n_p = int(p_sk.sum())
            if n_p == 0 or n_g == 0 or dt_g is None:
                for t in _TAUS:
                    row[f"{tag}_{t}"] = [0, n_p, 0, n_g]
            else:
                dt_p = cv2.distanceTransform((~p_sk).astype(np.uint8), cv2.DIST_L2, 3)
                d_p2g = dt_g[p_sk]
                d_g2p = dt_p[g_sk]
                for t in _TAUS:
                    row[f"{tag}_{t}"] = [int((d_p2g <= t).sum()), n_p, int((d_g2p <= t).sum()), n_g]
        res.append(row)
    return res


def _eval_model(
    name: str,
    cfg_path: str,
    ckpt_path: str,
    paper_family: str | None,
    is_geo: bool,
    n_calib: int = 2000,
    max_val: int | None = None,
    pool: ProcessPoolExecutor | None = None,
    batch_size: int = 12,
    split: str = "val",
    frozen: dict[str, Any] | None = None,
    num_workers: int = 4,
    n_imgs: int | None = None,
    min_seg_thr: float = 0.20,
) -> dict[str, Any]:
    """``split="test"`` / ``frozen`` (best2/best8 taken from a val calibration JSON) are revision-protocol
    additions; with defaults (split="val", frozen=None) behaviour is unchanged."""
    overrides = [
        f"dataset.num_workers={num_workers}",
        "dataset.val.params.lane_mask8=true",
        "dataset.val.params.lane_thickness=2",
    ]
    if max_val is not None:
        overrides.append(f"dataset.val.params.max_samples={max_val}")
    else:
        overrides.append("dataset.val.params.max_samples=null")

    cfg = load_config(cfg_path, overrides=overrides)
    model = build_model(cfg.model).cuda()
    if paper_family:
        load_paper_checkpoint(model, ckpt_path, family=paper_family, strict=True)
    else:
        st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st.get("model", st), strict=True)
    model.eval()
    if is_geo and hasattr(model, "heads") and "lane" in model.heads and hasattr(model.heads["lane"], "decode_on_eval"):
        model.heads["lane"].decode_on_eval = False

    if split == "test":
        # Re-use the exact val dataset params (lane_mask8, thickness, sublane, tasks) on the locked test split.
        cfg.dataset.test = copy.deepcopy(cfg.dataset.val)
        cfg.dataset.test.params["split"] = "test"
        cfg.dataset.test.params["max_samples"] = n_imgs
    elif n_imgs is not None:
        cfg.dataset.val.params["max_samples"] = n_imgs
    dl = build_dataloader(cfg.dataset, split=split, expected_tasks=("lane",), batch_size_override=batch_size)
    # Calibration frames are the first n_calib *val* frames; on test every frame is unseen.
    n_calib_eff = n_calib if split == "val" else 0

    if is_geo:
        thrs = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55]
        w2_cands = [2.0, 2.5, 3.0]
        w8_cands = [6.0, 7.0, 8.0]
        cands_2 = [(t, w) for t in thrs for w in w2_cands]
        cands_8 = [(t, w) for t in thrs for w in w8_cands]
        def2, def8 = (0.50, 2.5), (0.50, 6.0)
    else:
        thrs = [t for t in [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70] if t >= min_seg_thr - 1e-9]
        cands_2 = [(t, d) for t in thrs for d in [0, 1]]
        cands_8 = [(t, d) for t in thrs for d in [0, 1, 2, 3]]
        def2, def8 = (0.50, 0), (0.50, 0)

    acc2_cal = {k: [0, 0, 0] for k in cands_2}
    acc8_cal = {k: [0, 0, 0] for k in cands_8}

    seen = 0
    with torch.no_grad():
        for b in (dl if frozen is None else []):
            imgs = b.images.cuda()
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(imgs)["lane"]
            t_lane = b.targets["lane"]
            gt2 = (t_lane["mask"] if isinstance(t_lane, dict) else t_lane)[..., 12:-12, :].cuda() >= 0.5
            gt8 = t_lane["mask8"][..., 12:-12, :].cuda() >= 0.5

            if is_geo and "haf" in out:
                probs_np = out["mask_logits"].sigmoid().float().cpu().numpy()
                hafs_np = out["haf"].float().cpu().numpy()
                vafs_np = out["vaf"].float().cpu().numpy()
                for thr in thrs:
                    rendered: dict[float, list[torch.Tensor]] = {w: [] for w in w2_cands + w8_cands}
                    for bi in range(imgs.shape[0]):
                        polys_b = decode_laneaf_sample(probs_np[bi, 0], hafs_np[bi, 0], vafs_np[bi], stride=2, thr=thr)
                        m_b = render_polylines_mask(polys_b, (384, 640), w2_cands + w8_cands, imgs.device)
                        for w in w2_cands + w8_cands:
                            rendered[w].append(m_b[w])
                    r_cat = {w: torch.cat(rendered[w], dim=0) for w in w2_cands + w8_cands}
                    for w in w2_cands:
                        pb = r_cat[w][..., 12:-12, :]
                        a = acc2_cal[(thr, w)]
                        a[0] += int((pb & gt2).sum()); a[1] += int((pb & ~gt2).sum()); a[2] += int((~pb & gt2).sum())
                    for w in w8_cands:
                        pb = r_cat[w][..., 12:-12, :]
                        a = acc8_cal[(thr, w)]
                        a[0] += int((pb & gt8).sum()); a[1] += int((pb & ~gt8).sum()); a[2] += int((~pb & gt8).sum())
            elif is_geo:
                heat, off, direc = out["heat_logits"].sigmoid(), out["offset"], out["direction"]
                for thr in thrs:
                    rendered = decode_sublane(heat, off, direc, 2, (384, 640), w2_cands + w8_cands, thr=thr, nms="normal")
                    for w in w2_cands:
                        pb = rendered[w][..., 12:-12, :]
                        a = acc2_cal[(thr, w)]
                        a[0] += int((pb & gt2).sum()); a[1] += int((pb & ~gt2).sum()); a[2] += int((~pb & gt2).sum())
                    for w in w8_cands:
                        pb = rendered[w][..., 12:-12, :]
                        a = acc8_cal[(thr, w)]
                        a[0] += int((pb & gt8).sum()); a[1] += int((pb & ~gt8).sum()); a[2] += int((~pb & gt8).sum())
            else:
                logits = out["logits"].float()
                prob = logits.softmax(1)[:, 1:2] if logits.shape[1] == 2 else torch.sigmoid(logits)
                prob_c = prob[..., 12:-12, :]  # crop letterbox pad BEFORE dilation to prevent border bleed
                for thr, d in set(cands_2) | set(cands_8):
                    pb = (prob_c >= thr).float()
                    if d > 0:
                        pb = F.max_pool2d(pb, 2 * d + 1, 1, d)
                    pb = pb.bool()
                    if (thr, d) in acc2_cal:
                        a = acc2_cal[(thr, d)]
                        a[0] += int((pb & gt2).sum()); a[1] += int((pb & ~gt2).sum()); a[2] += int((~pb & gt2).sum())
                    if (thr, d) in acc8_cal:
                        a = acc8_cal[(thr, d)]
                        a[0] += int((pb & gt8).sum()); a[1] += int((pb & ~gt8).sum()); a[2] += int((~pb & gt8).sum())

            seen += imgs.shape[0]
            if seen >= n_calib:
                break

    if frozen is not None:
        best2 = (float(frozen["best2"][0]), type(cands_2[0][1])(frozen["best2"][1]))
        best8 = (float(frozen["best8"][0]), type(cands_8[0][1])(frozen["best8"][1]))
    else:
        best2 = max(acc2_cal, key=lambda k: acc2_cal[k][0] / max(1, sum(acc2_cal[k])))
        best8 = max(acc8_cal, key=lambda k: acc8_cal[k][0] / max(1, sum(acc8_cal[k])))

    metrics_split = {}
    for split_name in ("unseen", "full", "night", "rainy"):
        metrics_split[split_name] = {
            "def2": [0, 0, 0], "cal2": [0, 0, 0],
            "def8": [0, 0, 0], "cal8": [0, 0, 0],
            "chamfer_def": {t: [0, 0, 0, 0] for t in _TAUS},
            "chamfer_cal": {t: [0, 0, 0, 0] for t in _TAUS},
            "n": 0, "npix": 0,
        }

    samples_meta = getattr(dl.dataset, "samples", [])
    futures = []
    idx_tot = 0
    with torch.no_grad():
        for b in dl:
            imgs = b.images.cuda()
            bsz = imgs.shape[0]
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(imgs)["lane"]
            t_lane = b.targets["lane"]
            gt2 = (t_lane["mask"] if isinstance(t_lane, dict) else t_lane)[..., 12:-12, :].cuda() >= 0.5
            gt8 = t_lane["mask8"][..., 12:-12, :].cuda() >= 0.5

            if is_geo and "haf" in out:
                probs_np = out["mask_logits"].sigmoid().float().cpu().numpy()
                hafs_np = out["haf"].float().cpu().numpy()
                vafs_np = out["vaf"].float().cpu().numpy()
                def _laf_render(thr_v: float, ws: list[float]) -> dict[float, torch.Tensor]:
                    acc_m: dict[float, list[torch.Tensor]] = {w: [] for w in ws}
                    for bi in range(imgs.shape[0]):
                        polys_b = decode_laneaf_sample(probs_np[bi, 0], hafs_np[bi, 0], vafs_np[bi], stride=2, thr=thr_v)
                        m_b = render_polylines_mask(polys_b, (384, 640), ws, imgs.device)
                        for w in ws:
                            acc_m[w].append(m_b[w][..., 12:-12, :])
                    return {w: torch.cat(acc_m[w], dim=0) for w in ws}
                r_def = _laf_render(def2[0], [def2[1], def8[1]])
                p_def2, p_def8 = r_def[def2[1]], r_def[def8[1]]
                if best2[0] == best8[0]:
                    r_cal = _laf_render(best2[0], list({best2[1], best8[1]}))
                    p_cal2, p_cal8 = r_cal[best2[1]], r_cal[best8[1]]
                else:
                    p_cal2 = _laf_render(best2[0], [best2[1]])[best2[1]]
                    p_cal8 = _laf_render(best8[0], [best8[1]])[best8[1]]
            elif is_geo:
                heat, off, direc = out["heat_logits"].sigmoid(), out["offset"], out["direction"]
                r_def = decode_sublane(heat, off, direc, 2, (384, 640), [def2[1], def8[1]], thr=def2[0], nms="normal")
                p_def2, p_def8 = r_def[def2[1]][..., 12:-12, :], r_def[def8[1]][..., 12:-12, :]
                if best2[0] == best8[0]:
                    r_cal = decode_sublane(heat, off, direc, 2, (384, 640), list({best2[1], best8[1]}), thr=best2[0], nms="normal")
                    p_cal2, p_cal8 = r_cal[best2[1]][..., 12:-12, :], r_cal[best8[1]][..., 12:-12, :]
                else:
                    p_cal2 = decode_sublane(heat, off, direc, 2, (384, 640), [best2[1]], thr=best2[0], nms="normal")[best2[1]][..., 12:-12, :]
                    p_cal8 = decode_sublane(heat, off, direc, 2, (384, 640), [best8[1]], thr=best8[0], nms="normal")[best8[1]][..., 12:-12, :]
            else:
                logits = out["logits"].float()
                prob = logits.softmax(1)[:, 1:2] if logits.shape[1] == 2 else torch.sigmoid(logits)
                prob_c = prob[..., 12:-12, :]  # crop letterbox pad BEFORE dilation to prevent border bleed
                def _mk(cfg_td):
                    pb = (prob_c >= cfg_td[0]).float()
                    if cfg_td[1] > 0:
                        pb = F.max_pool2d(pb, 2 * cfg_td[1] + 1, 1, cfg_td[1])
                    return pb.bool()
                p_def2, p_def8, p_cal2, p_cal8 = _mk(def2), _mk(def8), _mk(best2), _mk(best8)

            # GPU vectorized IoU split accumulation
            unseen_mask = torch.arange(idx_tot, idx_tot + bsz, device=imgs.device) >= n_calib_eff
            night_flags = [idx_tot + i < len(samples_meta) and samples_meta[idx_tot + i][5] == "night" for i in range(bsz)]
            rainy_flags = [idx_tot + i < len(samples_meta) and samples_meta[idx_tot + i][4] == "rainy" for i in range(bsz)]
            night_mask = torch.tensor(night_flags, dtype=torch.bool, device=imgs.device)
            rainy_mask = torch.tensor(rainy_flags, dtype=torch.bool, device=imgs.device)
            for sp, sp_mask in (
                ("full", torch.ones(bsz, dtype=torch.bool, device=imgs.device)),
                ("unseen", unseen_mask),
                ("night", night_mask),
                ("rainy", rainy_mask),
            ):
                if not sp_mask.any():
                    continue
                ms = metrics_split[sp]
                ms["n"] += int(sp_mask.sum())
                ms["npix"] += int(sp_mask.sum()) * int(gt2[0].numel())
                for k_n, pred_t, gt_t in [
                    ("def2", p_def2[sp_mask], gt2[sp_mask]),
                    ("cal2", p_cal2[sp_mask], gt2[sp_mask]),
                    ("def8", p_def8[sp_mask], gt8[sp_mask]),
                    ("cal8", p_cal8[sp_mask], gt8[sp_mask]),
                ]:
                    ms[k_n][0] += int((pred_t & gt_t).sum())
                    ms[k_n][1] += int((pred_t & ~gt_t).sum())
                    ms[k_n][2] += int((~pred_t & gt_t).sum())

            p_d_np = p_def2[:, 0].cpu().numpy()
            p_c_np = p_cal2[:, 0].cpu().numpy()
            g_np = gt2[:, 0].cpu().numpy()
            if pool is not None:
                futures.append((idx_tot, pool.submit(_chamfer_batch_worker, (p_d_np, p_c_np, g_np))))
            else:
                futures.append((idx_tot, _chamfer_batch_worker((p_d_np, p_c_np, g_np))))
            idx_tot += bsz

    for start_idx, fut in futures:
        rows = fut.result() if hasattr(fut, "result") else fut
        for i, row in enumerate(rows):
            gi = start_idx + i
            targets_sp = ["full"] + (["unseen"] if gi >= n_calib_eff else [])
            if gi < len(samples_meta):
                if samples_meta[gi][5] == "night":
                    targets_sp.append("night")
                if samples_meta[gi][4] == "rainy":
                    targets_sp.append("rainy")
            for sp in targets_sp:
                ms = metrics_split[sp]
                for t in _TAUS:
                    for j in range(4):
                        ms["chamfer_def"][t][j] += row[f"def_{t}"][j]
                        ms["chamfer_cal"][t][j] += row[f"cal_{t}"][j]

    def _summarize(ms):
        res = {"n": ms["n"]}
        for k_n in ("def2", "cal2", "def8", "cal8"):
            tp, fp, fn = ms[k_n]
            res[k_n] = round(tp / max(1, tp + fp + fn), 4)
            # YOLOP/TriLiteNet-style lane accuracy: balanced accuracy = 0.5 * (TPR + TNR), plus plain recall
            tn = ms["npix"] - tp - fp - fn
            res["accbal_" + k_n] = round(0.5 * (tp / max(1, tp + fn) + tn / max(1, tn + fp)), 4)
            res["recall_" + k_n] = round(tp / max(1, tp + fn), 4)
        for ch_k in ("chamfer_def", "chamfer_cal"):
            res[ch_k] = {}
            for t in _TAUS:
                tp_p, n_p, tp_g, n_g = ms[ch_k][t]
                p = tp_p / max(1, n_p)
                r = tp_g / max(1, n_g)
                res[ch_k][f"{int(t*2)}px"] = round(2 * p * r / max(1e-8, p + r), 4)
        return res

    out_res = {
        "model": name,
        "best2": list(best2),
        "best8": list(best8),
        **({"split": split, "tau_source": frozen.get("_src"), "n_frames": metrics_split["full"]["n"],
            "config": cfg_path, "checkpoint": ckpt_path} if (split != "val" or frozen is not None) else {}),
        "unseen": _summarize(metrics_split["unseen"]),
        "full": _summarize(metrics_split["full"]),
        "night": _summarize(metrics_split["night"]),
        "rainy": _summarize(metrics_split["rainy"]),
    }
    print(json.dumps(out_res), flush=True)
    del model, dl, futures
    torch.cuda.empty_cache()
    return out_res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "runs/unigeonet/e0_protocol.json"))
    parser.add_argument("--n-calib", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--tau-from", default=None, help="JSON list from a val run; freeze best2/best8 from it (no calibration pass)")
    parser.add_argument("--tau-map", action="append", default=[], help="SpecName=NameInTauJson (when names differ)")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--n-imgs", type=int, default=None, help="limit frames (default: full split)")
    parser.add_argument("--min-seg-thr", type=float, default=0.20, help="lower bound for seg threshold sweep")
    parser.add_argument("--spec", action="append", default=[], help="Custom spec: Name|cfg_path|ckpt_path|family_or_none|is_geo(0/1)")
    args = parser.parse_args()

    if args.spec:
        models_spec = []
        for s in args.spec:
            nm, cfg_p, ck_p, fam, geo = s.split("|")
            models_spec.append((nm, cfg_p, ck_p, None if fam.lower() == "none" else fam, geo == "1"))
    else:
        models_spec = [
            ("TriLiteNet-base (8px-trained)", "configs/trilitenet_bdd100k_base.yaml", str(Path(__file__).resolve().parents[2] / "checkpoints/trilitenet/base.pth"), "auto", False),
            ("TriLiteNet-2px", "configs/trilitenet_2px.yaml", str(Path(__file__).resolve().parents[2] / "runs/trilitenet_2px/best.pt"), None, False),
            ("TwinLiteNet+-Large (2-task)", "configs/twinlitenet_plus_bdd100k_large.yaml", str(Path(__file__).resolve().parents[2] / "checkpoints/twinlitenet_plus/large.pth"), "auto", False),
            ("TwinMixing-Large (2-task)", "configs/twinmixing_bdd100k_large.yaml", str(Path(__file__).resolve().parents[2] / "checkpoints/twinmixing/large.pth"), "auto", False),
            ("UniGeoNet (3 ep)", "configs/unigeonet_3ep.yaml", str(Path(__file__).resolve().parents[2] / "runs/unigeonet_3ep/best.pt"), None, True),
            ("UniGeoNet + Mixer", "configs/unigeonet_mixer.yaml", str(Path(__file__).resolve().parents[2] / "runs/unigeonet_mixer/best.pt"), None, True),
        ]
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tau_tbl = None
    tau_map = dict(m.split("=", 1) for m in args.tau_map)
    if args.tau_from:
        tau_tbl = {}
        for r in json.loads(Path(args.tau_from).read_text()):
            tau_tbl[r["model"]] = {"best2": r["best2"], "best8": r["best8"], "_src": f"{args.tau_from}::{r['model']}"}
    results = json.loads(out_p.read_text()) if (args.resume and out_p.is_file()) else []
    done_names = {r["model"] for r in results}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for spec in models_spec:
            if spec[0] in done_names:
                print(f"Skipping already completed: {spec[0]}", flush=True)
                continue
            frozen = None
            if tau_tbl is not None:
                key = tau_map.get(spec[0], spec[0])
                if key not in tau_tbl:
                    raise KeyError(f"no frozen tau for '{spec[0]}' (key '{key}') in {args.tau_from}")
                frozen = tau_tbl[key]
            r = _eval_model(*spec, n_calib=args.n_calib, pool=pool, batch_size=args.batch_size,
                            split=args.split, frozen=frozen, num_workers=args.num_workers, n_imgs=args.n_imgs,
                            min_seg_thr=args.min_seg_thr)
            if args.split != "val" or frozen is not None:
                try:
                    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                          cwd=Path(__file__).resolve().parent).stdout.strip()
                except Exception:
                    head = None
                r["provenance"] = {"git_head": head, "cmd": " ".join(shlex.quote(a) for a in sys.argv),
                                   "timestamp": _dt.datetime.now().astimezone().isoformat(timespec="seconds")}
            results.append(r)
            out_p.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved E0 protocol suite -> {out_p}")


if __name__ == "__main__":
    main()
