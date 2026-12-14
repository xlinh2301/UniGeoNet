"""Sustained 1,000-frame GPU latency stability (mean/std/P50/P95/P99 + drift) and CULane video-clip temporal consistency."""
from __future__ import annotations

import copy
import datetime as _dt
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from skimage.morphology import skeletonize

import datasets, losses, models  # noqa: F401
from core.config import load_config
from models import build_model
from models.heads.sublane_head import decode_sublane
from models.paper_checkpoints import load_paper_checkpoint

ROOT = Path(__file__).resolve().parents[2]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _cuda_sustained(fn, warmup: int = 50, iters: int = 1000) -> dict[str, Any]:
    dev = torch.device("cuda")
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize(dev)
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        times = np.empty(iters, dtype=np.float64)
        for i in range(iters):
            ev_s.record()
            fn()
            ev_e.record()
            torch.cuda.synchronize(dev)
            times[i] = float(ev_s.elapsed_time(ev_e))
    mean = float(times.mean())
    return {
        "iters": iters,
        "warmup": warmup,
        "mean_ms": round(mean, 3),
        "std_ms": round(float(times.std(ddof=1)), 3),
        "p50_ms": round(float(np.percentile(times, 50)), 3),
        "p95_ms": round(float(np.percentile(times, 95)), 3),
        "p99_ms": round(float(np.percentile(times, 99)), 3),
        "fps": round(1000.0 / mean, 1),
        "first_200_mean_ms": round(float(times[:200].mean()), 3),
        "last_200_mean_ms": round(float(times[-200:].mean()), 3),
    }


def _bench_sustained_preprocess(iters: int = 1000) -> dict[str, Any]:
    frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
    times = np.empty(iters, dtype=np.float64)
    for i in range(iters + 50):
        t0 = time.perf_counter()
        rsz = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_LINEAR)
        pad = cv2.copyMakeBorder(rsz, 12, 12, 0, 0, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        norm = (pad.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        chw = np.ascontiguousarray(norm.transpose(2, 0, 1))[None]
        ten = torch.from_numpy(chw).cuda(non_blocking=False)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0
        del ten
        if i >= 50:
            times[i - 50] = dt
    return {
        "iters": iters,
        "mean_ms": round(float(times.mean()), 3),
        "p50_ms": round(float(np.percentile(times, 50)), 3),
        "p95_ms": round(float(np.percentile(times, 95)), 3),
        "p99_ms": round(float(np.percentile(times, 99)), 3),
    }


def _chamfer_f(m1: np.ndarray, m2: np.ndarray, tau: float = 1.0) -> float:
    if not m1.any() and not m2.any():
        return 1.0
    if not m1.any() or not m2.any():
        return 0.0
    s1 = skeletonize(m1)
    s2 = skeletonize(m2)
    n1, n2 = int(s1.sum()), int(s2.sum())
    if n1 == 0 or n2 == 0:
        return 0.0
    dt2 = cv2.distanceTransform((~s2).astype(np.uint8), cv2.DIST_L2, 3)
    dt1 = cv2.distanceTransform((~s1).astype(np.uint8), cv2.DIST_L2, 3)
    p = float((dt2[s1] <= tau).sum()) / n1
    r = float((dt1[s2] <= tau).sum()) / n2
    return (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0


def _load_culane_pairs(max_pairs: int = 400) -> list[tuple[Path, Path]]:
    lst = ROOT / "data/culane/list/test_split/test0_normal.txt"
    lines = [l.strip().lstrip("/") for l in lst.read_text().splitlines() if l.strip()]
    pairs: list[tuple[Path, Path]] = []
    for a, b in zip(lines[:-1], lines[1:]):
        pa, pb = Path(a), Path(b)
        if pa.parent != pb.parent:
            continue
        try:
            fa, fb = int(pa.stem), int(pb.stem)
        except ValueError:
            continue
        if fb - fa != 30:
            continue
        full_a, full_b = ROOT / "data/culane" / a, ROOT / "data/culane" / b
        if full_a.is_file() and full_b.is_file():
            pairs.append((full_a, full_b))
            if len(pairs) >= max_pairs:
                break
    return pairs


def _prep_culane_img(p: Path) -> torch.Tensor:
    img = cv2.imread(str(p))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img[130:, :, :]  # crop_top=130 matching CULane protocol
    rsz = cv2.resize(img, (640, 360), interpolation=cv2.INTER_LINEAR)
    pad = cv2.copyMakeBorder(rsz, 12, 12, 0, 0, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    norm = (pad.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(norm.transpose(2, 0, 1)))


def _eval_temporal(name: str, cfg_p: str, ckpt_p: str, mode: str, thr: float, pairs: list[tuple[Path, Path]]) -> dict[str, Any]:
    dev = torch.device("cuda")
    cfg = load_config(cfg_p)
    m = build_model(cfg.model).to(dev).eval()
    raw = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    m.load_state_dict(raw.get("model", raw), strict=False)

    # Unique images cached for fast single-pass inference
    uniq = sorted({p for ab in pairs for p in ab})
    masks: dict[Path, np.ndarray] = {}
    bs = 16
    with torch.no_grad():
        for i in range(0, len(uniq), bs):
            batch_ps = uniq[i : i + bs]
            x = torch.stack([_prep_culane_img(p) for p in batch_ps], dim=0).to(dev)
            out = m(x)
            lane = out["lane"]
            if mode == "geo":
                heat = lane.get("heat_ego_logits", lane.get("heat_logits"))
                ren = decode_sublane(
                    torch.sigmoid(heat), lane["offset"], lane.get("direction"),
                    stride=2, image_size=(384, 640), widths=(2.5,), thr=thr, nms="normal",
                )[2.5]
                bm = ren[:, 0, 12:-12, :].cpu().numpy().astype(bool)
            else:
                lg = lane.get("seg_ego_logits", lane.get("logits"))
                pr = torch.softmax(lg, dim=1)[:, 1] if lg.shape[1] == 2 else torch.sigmoid(lg[:, 0])
                bm = (pr[:, 12:-12, :] >= thr).cpu().numpy().astype(bool)
            for p, arr in zip(batch_ps, bm):
                masks[p] = arr

    ious, cfs, covs = [], [], []
    for pa, pb in pairs:
        ma, mb = masks[pa], masks[pb]
        inter = int((ma & mb).sum())
        union = int((ma | mb).sum())
        ious.append((inter / union) if union > 0 else 1.0)
        cfs.append(_chamfer_f(ma, mb, tau=2.0))  # 4px tolerance for 1s vehicle motion
        covs.append(float(ma.mean()))
    del m
    torch.cuda.empty_cache()
    return {
        "model": name,
        "n_pairs": len(pairs),
        "thr": thr,
        "temporal_iou_mean_pct": round(100.0 * float(np.mean(ious)), 2),
        "temporal_iou_p50_pct": round(100.0 * float(np.median(ious)), 2),
        "temporal_cf4px_mean_pct": round(100.0 * float(np.mean(cfs)), 2),
        "mean_fg_pct": round(100.0 * float(np.mean(covs)), 2),
    }


def main() -> None:
    dev = torch.device("cuda")
    out_p = ROOT / "runs/rev_eval/sustained_and_temporal.json"
    print("1) Running sustained 1,000-iter preprocess + GPU latency...", flush=True)
    pre = _bench_sustained_preprocess(iters=1000)

    sustained_rows = []
    for name, cfg_p, ckpt_p in [
        ("TriLiteNet-Base (2.35M)", "configs/trilitenet_bdd100k_base.yaml", None),
        ("UniGeoNet (2.37M)", "configs/unigeonet.yaml", str(ROOT / "runs/unigeo_v2/E1_sublane_samebudget/best.pt")),
    ]:
        cfg = load_config(cfg_p)
        m = build_model(cfg.model).to(dev).eval()
        if ckpt_p:
            raw = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            m.load_state_dict(raw.get("model", raw), strict=False)
        x32 = torch.randn(1, 3, 384, 640, device=dev, dtype=torch.float32)
        e32 = _cuda_sustained(lambda: m(x32), warmup=50, iters=1000)

        m16 = copy.deepcopy(m).half().eval()
        x16 = x32.half()
        c16 = torch.compile(m16, mode="reduce-overhead", fullgraph=False)
        with torch.no_grad():
            for _ in range(5):
                _ = c16(x16)
        ind16 = _cuda_sustained(lambda: c16(x16), warmup=50, iters=1000)

        e2e_mean = round(pre["mean_ms"] + ind16["mean_ms"], 3)
        e2e_p95 = round(pre["p95_ms"] + ind16["p95_ms"], 3)
        sustained_rows.append({
            "model": name,
            "eager_fp32": e32,
            "inductor_fp16": ind16,
            "e2e_720p_inductor_fp16": {
                "mean_ms": e2e_mean,
                "p95_sum_bound_ms": e2e_p95,
                "fps": round(1000.0 / e2e_mean, 1),
            },
        })
        print("  ", name, "ind16:", ind16, flush=True)
        del m, m16, c16
        torch.cuda.empty_cache()

    print("2) Running CULane consecutive video-clip temporal consistency (n=400 pairs)...", flush=True)
    pairs = _load_culane_pairs(max_pairs=400)
    temporal_rows = [
        _eval_temporal("UniGeoNet-Dual (s42)", "configs/sublane_mtl_dual.yaml",
                       str(ROOT / "runs/unigeo_v2/SubLane_MTL_Dual/best.pt"), "geo", 0.35, pairs),
        _eval_temporal("PixelHead-Dual (CoTrain)", "configs/abl_seg2px_dual_cotrain.yaml",
                       str(ROOT / "runs/abl/Seg2px_Dual_CoTrain/best.pt"), "seg", 0.25, pairs),
        _eval_temporal("TriLiteNet-2px-CoTrain", "configs/trilitenet_s2_cotrain.yaml",
                       str(ROOT / "runs/unigeo_v2/TriLiteNet_S2_CoTrain/best.pt"), "seg", 0.25, pairs),
    ]
    for r in temporal_rows:
        print("  ", r, flush=True)

    payload = {
        "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
        "gpu": torch.cuda.get_device_name(0),
        "preprocess_1000": pre,
        "sustained_1000": sustained_rows,
        "culane_temporal_consistency": temporal_rows,
    }
    out_p.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
