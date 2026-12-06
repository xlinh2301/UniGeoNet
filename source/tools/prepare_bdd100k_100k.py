"""Render BDD100K 100K cubic-Bezier lane + drivable masks, lock clean splits, and run EDA."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import statistics
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageFile

from datasets.manifest_lock import compute_file_sha256 as sha256_file

ImageFile.LOAD_TRUNCATED_IMAGES = False

# Map BDD100K 2018 JSON box categories -> canonical BDD10K 8-class indices (0..7) + extra 2 classes
BDD100K_2018_TO_BDD8 = {
    "person": 0,
    "pedestrian": 0,
    "rider": 1,
    "car": 2,
    "truck": 3,
    "bus": 4,
    "train": 5,
    "motor": 6,
    "motorcycle": 6,
    "bike": 7,
    "bicycle": 7,
}
VEHICLE_CATS = {"car", "truck", "bus", "train"}

_WORKER_CFG: dict[str, Any] = {}


def _init_worker(cfg: dict[str, Any]) -> None:
    global _WORKER_CFG
    _WORKER_CFG = cfg


def _compute_dhash_cv2(img_bgr: np.ndarray) -> str:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_LINEAR)
    diff = small[:, 1:] > small[:, :-1]
    bits = 0
    for b in diff.reshape(-1):
        bits = (bits << 1) | int(b)
    return f"{bits:016x}"


def _sample_cubic_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
) -> np.ndarray:
    """Adaptive Bernstein sampling of cubic Bezier curve excluding p0, including p3."""
    chord = (
        math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        + math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        + math.hypot(p3[0] - p2[0], p3[1] - p2[1])
    )
    steps = max(8, min(64, int(chord / 4.0) + 2))
    t = np.linspace(0.0, 1.0, steps, dtype=np.float32)[1:]  # skip t=0 (already curr)
    u = 1.0 - t
    pts = (
        (u ** 3)[:, None] * np.array(p0, dtype=np.float32)
        + (3.0 * (u ** 2) * t)[:, None] * np.array(p1, dtype=np.float32)
        + (3.0 * u * (t ** 2))[:, None] * np.array(p2, dtype=np.float32)
        + (t ** 3)[:, None] * np.array(p3, dtype=np.float32)
    )
    return pts


def _flatten_area_poly(pts: list[list[Any]]) -> tuple[np.ndarray, int]:
    """Flatten closed area/* polygon using incoming-segment L/C encoding."""
    if len(pts) < 3:
        return np.zeros((0, 2), dtype=np.int32), 0
    out: list[tuple[float, float]] = [(float(pts[0][0]), float(pts[0][1]))]
    fallback = 0
    i = 1
    n = len(pts)
    while i < n:
        typ = str(pts[i][2]) if len(pts[i]) >= 3 else "L"
        if typ == "C":
            if i + 2 < n:
                p0 = out[-1]
                p1 = (float(pts[i][0]), float(pts[i][1]))
                p2 = (float(pts[i + 1][0]), float(pts[i + 1][1]))
                p3 = (float(pts[i + 2][0]), float(pts[i + 2][1]))
                out.extend(_sample_cubic_bezier(p0, p1, p2, p3).tolist())
                i += 3
            else:
                fallback += 1
                out.append((float(pts[i][0]), float(pts[i][1])))
                i += 1
        else:
            out.append((float(pts[i][0]), float(pts[i][1])))
            i += 1
    return np.round(np.asarray(out, dtype=np.float32)).astype(np.int32), fallback


def _flatten_lane_poly(pts: list[list[Any]]) -> tuple[np.ndarray, int]:
    """Flatten open lane/* polyline using outgoing-segment L/C encoding."""
    if len(pts) < 2:
        return np.zeros((0, 2), dtype=np.int32), 0
    out: list[tuple[float, float]] = [(float(pts[0][0]), float(pts[0][1]))]
    fallback = 0
    i = 0
    n = len(pts)
    while i < n - 1:
        typ = str(pts[i][2]) if len(pts[i]) >= 3 else "L"
        if typ == "C":
            if i + 3 < n:
                p0 = (float(pts[i][0]), float(pts[i][1]))
                p1 = (float(pts[i + 1][0]), float(pts[i + 1][1]))
                p2 = (float(pts[i + 2][0]), float(pts[i + 2][1]))
                p3 = (float(pts[i + 3][0]), float(pts[i + 3][1]))
                out.extend(_sample_cubic_bezier(p0, p1, p2, p3).tolist())
                i += 3
            else:
                fallback += 1
                out.append((float(pts[i + 1][0]), float(pts[i + 1][1])))
                i += 1
        else:
            out.append((float(pts[i + 1][0]), float(pts[i + 1][1])))
            i += 1
    return np.round(np.asarray(out, dtype=np.float32)).astype(np.int32), fallback


def _bucket_area(area: float) -> str:
    if area < 32.0 * 32.0:
        return "small"
    if area < 96.0 * 96.0:
        return "medium"
    return "large"


def _process_one(task: tuple[str, str, str, str]) -> dict[str, Any]:
    src_split, stem, img_str, json_str = task
    img_p = Path(img_str)
    json_p = Path(json_str)
    data_root = Path(_WORKER_CFG["data_root"])
    out_mask_p = Path(_WORKER_CFG["mask_root"]) / src_split / f"{stem}.png"
    lane_thickness = int(_WORKER_CFG["lane_thickness"])
    skip_existing = bool(_WORKER_CFG["skip_existing"])

    try:
        # Read JPEG bytes once in RAM for SHA256 + fast imdecode (halves HDD I/O)
        img_bytes = img_p.read_bytes()
        img_sha = hashlib.sha256(img_bytes).hexdigest()
        img_bgr = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
        if img_bgr is None or img_bgr.size == 0:
            raise ValueError("cv2.imdecode returned empty image")
        h, w = img_bgr.shape[:2]
        dhash = _compute_dhash_cv2(img_bgr)

        data = json.loads(json_p.read_text(encoding="utf-8"))
        attrs = data.get("attributes") or {}
        weather = str(attrs.get("weather", "undefined"))
        scene = str(attrs.get("scene", "undefined"))
        timeofday = str(attrs.get("timeofday", "undefined"))

        frames = data.get("frames") or []
        objs = frames[0].get("objects", []) if frames else []

        alt_polys: list[np.ndarray] = []
        drv_polys: list[np.ndarray] = []
        lane_polys: list[np.ndarray] = []
        det_counts: Counter[str] = Counter()
        det_buckets: Counter[str] = Counter()
        vehicle_count = 0
        bdd8_count = 0
        fallback_area = 0
        fallback_lane = 0

        for obj in objs:
            cat = str(obj.get("category", ""))
            if "box2d" in obj:
                b = obj["box2d"]
                bw = float(b.get("x2", 0.0)) - float(b.get("x1", 0.0))
                bh = float(b.get("y2", 0.0)) - float(b.get("y1", 0.0))
                if bw >= 1.0 and bh >= 1.0:
                    det_counts[cat] += 1
                    det_buckets[_bucket_area(bw * bh)] += 1
                    if cat in BDD100K_2018_TO_BDD8:
                        bdd8_count += 1
                    if cat in VEHICLE_CATS:
                        vehicle_count += 1
            if "poly2d" in obj and obj["poly2d"]:
                pts = obj["poly2d"]
                if cat == "area/alternative":
                    arr, fb = _flatten_area_poly(pts)
                    fallback_area += fb
                    if len(arr) >= 3:
                        alt_polys.append(arr)
                elif cat == "area/drivable":
                    arr, fb = _flatten_area_poly(pts)
                    fallback_area += fb
                    if len(arr) >= 3:
                        drv_polys.append(arr)
                elif cat.startswith("lane/"):
                    arr, fb = _flatten_lane_poly(pts)
                    fallback_lane += fb
                    if len(arr) >= 2:
                        lane_polys.append(arr)

        if not (skip_existing and out_mask_p.is_file()):
            driv_mask = np.zeros((h, w), dtype=np.uint8)
            if alt_polys:
                cv2.fillPoly(driv_mask, alt_polys, color=2)
            if drv_polys:
                cv2.fillPoly(driv_mask, drv_polys, color=1)

            lane_mask = np.zeros((h, w), dtype=np.uint8)
            if lane_polys:
                cv2.polylines(
                    lane_mask,
                    lane_polys,
                    isClosed=False,
                    color=1,
                    thickness=lane_thickness,
                    lineType=cv2.LINE_8,
                )

            packed = (driv_mask | (lane_mask << 2)).astype(np.uint8)
            ok_enc, png_buf = cv2.imencode(".png", packed, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not ok_enc:
                raise RuntimeError(f"Failed encoding PNG for {out_mask_p}")
            png_bytes = png_buf.tobytes()
            msk_sha = hashlib.sha256(png_bytes).hexdigest()
            tmp_png = out_mask_p.with_name(f".{stem}.tmp.png")
            tmp_png.write_bytes(png_bytes)
            tmp_png.replace(out_mask_p)
        else:
            png_bytes = out_mask_p.read_bytes()
            msk_sha = hashlib.sha256(png_bytes).hexdigest()
            packed = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
            if packed is None or packed.shape != (h, w):
                raise RuntimeError(f"Cached mask invalid: {out_mask_p}")
            driv_mask = packed & 0b11
            lane_mask = (packed >> 2) & 0b1
        total_px = float(h * w)
        direct_px = int((driv_mask == 1).sum())
        alt_px = int((driv_mask == 2).sum())
        lane_px = int((lane_mask > 0).sum())

        return {
            "ok": True,
            "row": {
                "sample_id": stem,
                "clip_id": stem.split("-")[0],
                "dataset": "bdd100k_100k",
                "source_split": src_split,
                "split": "",
                "image_relpath": os.path.relpath(img_p, data_root),
                "json_relpath": os.path.relpath(json_p, data_root),
                "mask_relpath": os.path.relpath(out_mask_p, data_root),
                "image_sha256": img_sha,
                "mask_sha256": msk_sha,
                "dhash": dhash,
                "width": w,
                "height": h,
                "weather": weather,
                "scene": scene,
                "timeofday": timeofday,
                "num_boxes_bdd8": bdd8_count,
                "num_boxes_vehicle": vehicle_count,
                "num_drivable_polys": len(drv_polys) + len(alt_polys),
                "num_lane_polys": len(lane_polys),
                "drivable_direct_frac": f"{direct_px / total_px:.5f}",
                "drivable_alt_frac": f"{alt_px / total_px:.5f}",
                "lane_frac": f"{lane_px / total_px:.5f}",
                "overlaps_10k_eval": "0",
                "is_duplicate": "0",
                "duplicate_of": "",
                "clip_leak": "0",
                "excluded_reason": "",
            },
            "stats": {
                "det_counts": dict(det_counts),
                "det_buckets": dict(det_buckets),
                "fallback_area": fallback_area,
                "fallback_lane": fallback_lane,
                "has_drivable": (direct_px + alt_px) > 0,
                "has_lane": lane_px > 0,
                "direct_pct": 100.0 * direct_px / total_px,
                "alt_pct": 100.0 * alt_px / total_px,
                "lane_pct": 100.0 * lane_px / total_px,
            },
        }
    except Exception as exc:  # pragma: no cover
        return {"ok": False, "error": f"{src_split}/{stem}: {exc}"}


def _hamming_hex(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def run_prepare(
    data_root: Path,
    manifests_dir: Path,
    workers: int = 6,
    lane_thickness: int = 2,
    near_dup_hamming: int = 2,
    skip_existing: bool = True,
    max_per_split: int | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    src_root = data_root / "bdd100k/100k"
    mask_root = data_root / "bdd100k/labels/driving_100k"

    # Load 10K val & test clip IDs so partial-label 4-task training can strictly avoid clip overlap.
    tenk_eval_clips: set[str] = set()
    tenk_manifest = manifests_dir / "bdd100k_10k_ins_seg_manifest.csv"
    if tenk_manifest.is_file():
        with tenk_manifest.open("r", newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r.get("split") in ("val", "test"):
                    tenk_eval_clips.add(r["clip_id"])

    tasks: list[tuple[str, str, str, str]] = []
    missing_pairs: list[str] = []
    for sp in ("val", "test", "train"):
        sp_dir = src_root / sp
        imgs = {p.stem: p for p in sorted(sp_dir.glob("*.jpg"))}
        jsons = {p.stem: p for p in sorted(sp_dir.glob("*.json"))}
        for stem in sorted(set(imgs) ^ set(jsons)):
            missing_pairs.append(f"{sp}/{stem}")
        paired = sorted(set(imgs) & set(jsons))
        if max_per_split is not None:
            paired = paired[: int(max_per_split)]
        for stem in paired:
            tasks.append((sp, stem, str(imgs[stem]), str(jsons[stem])))

    print(
        f"[BDD100K 100K] Starting mask render + SHA256/dHash/EDA on {len(tasks)} paired images with {workers} workers...",
        flush=True,
    )

    records: list[dict[str, Any]] = []
    corrupt_files: list[str] = []
    resolutions: Counter[str] = Counter()
    weather_cnt: Counter[str] = Counter()
    scene_cnt: Counter[str] = Counter()
    time_cnt: Counter[str] = Counter()
    det_class_totals: Counter[str] = Counter()
    det_bucket_totals: Counter[str] = Counter()
    fallback_area_total = 0
    fallback_lane_total = 0
    drivable_pcts: list[float] = []
    lane_pcts: list[float] = []
    empty_drivable = 0
    empty_lane = 0

    for sp in ("val", "test", "train"):
        (mask_root / sp).mkdir(parents=True, exist_ok=True)
    worker_cfg = {
        "data_root": str(data_root),
        "mask_root": str(mask_root),
        "lane_thickness": int(lane_thickness),
        "skip_existing": bool(skip_existing),
    }
    ctx = mp.get_context("spawn") if hasattr(mp, "get_context") else mp
    done = 0
    with ctx.Pool(processes=workers, initializer=_init_worker, initargs=(worker_cfg,)) as pool:
        for res in pool.imap_unordered(_process_one, tasks, chunksize=64):
            done += 1
            if not res["ok"]:
                corrupt_files.append(res["error"])
            else:
                r = res["row"]
                st = res["stats"]
                if r["source_split"] == "train" and r["clip_id"] in tenk_eval_clips:
                    r["overlaps_10k_eval"] = "1"
                records.append(r)
                resolutions[f"{r['width']}x{r['height']}"] += 1
                weather_cnt[r["weather"]] += 1
                scene_cnt[r["scene"]] += 1
                time_cnt[r["timeofday"]] += 1
                for k, v in st["det_counts"].items():
                    det_class_totals[k] += v
                for k, v in st["det_buckets"].items():
                    det_bucket_totals[k] += v
                fallback_area_total += st["fallback_area"]
                fallback_lane_total += st["fallback_lane"]
                if not st["has_drivable"]:
                    empty_drivable += 1
                if not st["has_lane"]:
                    empty_lane += 1
                drivable_pcts.append(st["direct_pct"] + st["alt_pct"])
                lane_pcts.append(st["lane_pct"])

            if done % 10000 == 0 or done == len(tasks):
                elapsed = time.time() - t0
                rate = done / max(0.1, elapsed)
                print(
                    f"[BDD100K 100K] {done}/{len(tasks)} ({rate:.1f} img/s, elapsed {elapsed:.1f}s)",
                    flush=True,
                )

    # Sort Priority: official val (0) -> official test (1) -> train (2) so held-out eval wins any overlap
    prio = {"val": 0, "test": 1, "train": 2}
    records.sort(key=lambda r: (prio.get(r["source_split"], 3), r["sample_id"]))

    seen_sha: dict[str, str] = {}
    dhash_buckets: dict[tuple[int, int], list[tuple[str, str]]] = defaultdict(list)
    protected_clips: dict[str, set[str]] = {"val": set(), "test": set()}

    exact_dups = 0
    near_dups = 0
    clip_leaks = 0

    for r in records:
        sha = r["image_sha256"]
        dh = r["dhash"]
        if sha in seen_sha:
            r["is_duplicate"] = "1"
            r["duplicate_of"] = seen_sha[sha]
            r["split"] = "excluded"
            r["excluded_reason"] = "exact_sha256_duplicate"
            exact_dups += 1
            continue
        seen_sha[sha] = r["sample_id"]

        dh_int = int(dh, 16)
        matched_near: tuple[str, int] | None = None
        for shift in (0, 16, 32, 48):
            key = (shift, (dh_int >> shift) & 0xFFFF)
            for cand_id, cand_dh in dhash_buckets[key]:
                dist = _hamming_hex(dh, cand_dh)
                if dist <= near_dup_hamming:
                    matched_near = (cand_id, dist)
                    break
            if matched_near is not None:
                break

        if matched_near is not None:
            r["is_duplicate"] = "1"
            r["duplicate_of"] = matched_near[0]
            r["split"] = "excluded"
            r["excluded_reason"] = f"near_duplicate_dhash_dist_{matched_near[1]}"
            near_dups += 1
            continue

        for shift in (0, 16, 32, 48):
            dhash_buckets[(shift, (dh_int >> shift) & 0xFFFF)].append((r["sample_id"], dh))

        sp_src = r["source_split"]
        cid = r["clip_id"]
        if sp_src == "val":
            r["split"] = "val"
            protected_clips["val"].add(cid)
        elif sp_src == "test":
            if cid in protected_clips["val"]:
                r["clip_leak"] = "1"
                r["split"] = "excluded"
                r["excluded_reason"] = "clip_overlap_with_val"
                clip_leaks += 1
            else:
                r["split"] = "test"
                protected_clips["test"].add(cid)
        else:
            if cid in protected_clips["val"] or cid in protected_clips["test"]:
                r["clip_leak"] = "1"
                r["split"] = "excluded"
                r["excluded_reason"] = "clip_overlap_with_eval"
                clip_leaks += 1
            else:
                r["split"] = "train"

    records.sort(key=lambda r: (r["split"], r["sample_id"]))

    split_shas: dict[str, set[str]] = defaultdict(set)
    split_clips: dict[str, set[str]] = defaultdict(set)
    split_ids: dict[str, set[str]] = defaultdict(set)
    for r in records:
        sp = r["split"]
        if sp == "excluded":
            continue
        assert r["image_sha256"] not in split_shas[sp], f"Intra-split SHA dup in {sp}"
        assert r["sample_id"] not in split_ids[sp], f"Intra-split id dup in {sp}"
        split_shas[sp].add(r["image_sha256"])
        split_clips[sp].add(r["clip_id"])
        split_ids[sp].add(r["sample_id"])

    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not (split_shas[a] & split_shas[b]), f"Cross-split SHA overlap {a}/{b}"
        assert not (split_clips[a] & split_clips[b]), f"Cross-split clip overlap {a}/{b}"
        assert not (split_ids[a] & split_ids[b]), f"Cross-split id overlap {a}/{b}"

    manifests_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifests_dir / "bdd100k_100k_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    split_counts = Counter(r["split"] for r in records)
    overlaps_10k_train_cnt = sum(
        1 for r in records if r["split"] == "train" and r["overlaps_10k_eval"] == "1"
    )
    split_hashes: dict[str, str] = {}
    for sp in ("train", "val", "test", "excluded"):
        h = hashlib.sha256()
        for r in records:
            if r["split"] == sp:
                h.update(f"{r['sample_id']}:{r['image_sha256']}:{r['mask_sha256']}\n".encode())
        split_hashes[sp] = h.hexdigest()

    lock_obj = {
        "dataset": "bdd100k_100k",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "lane_thickness_px": lane_thickness,
        "near_dup_hamming": near_dup_hamming,
        "manifest_file": manifest_path.name,
        "manifest_sha256": sha256_file(manifest_path),
        "counts": dict(split_counts),
        "train_overlaps_10k_eval_clips": overlaps_10k_train_cnt,
        "unique_clips_per_split": {k: len(v) for k, v in split_clips.items()},
        "split_hashes": split_hashes,
        "anti_leakage_verified": True,
    }
    lock_path = manifests_dir / "bdd100k_100k.lock.json"
    lock_path.write_text(json.dumps(lock_obj, indent=2), encoding="utf-8")

    # Update summary JSON + append EDA section
    summary_path = manifests_dir / "eda_summary.json"
    eda_all: dict[str, Any] = {}
    if summary_path.is_file():
        eda_all = json.loads(summary_path.read_text(encoding="utf-8"))

    summary_100k = {
        "total_paired_scanned": len(records),
        "missing_pairs": len(missing_pairs),
        "corrupt_files": len(corrupt_files),
        "resolutions": dict(resolutions),
        "counts": dict(split_counts),
        "exact_duplicates_removed": exact_dups,
        "near_duplicates_removed": near_dups,
        "clip_overlaps_removed": clip_leaks,
        "train_overlaps_10k_eval_clips": overlaps_10k_train_cnt,
        "fallback_bezier_area": fallback_area_total,
        "fallback_bezier_lane": fallback_lane_total,
        "empty_drivable_images": empty_drivable,
        "empty_lane_images": empty_lane,
        "mean_drivable_pct": round(statistics.mean(drivable_pcts), 3) if drivable_pcts else 0.0,
        "mean_lane_pct": round(statistics.mean(lane_pcts), 3) if lane_pcts else 0.0,
        "weather_counts": dict(weather_cnt),
        "scene_counts": dict(scene_cnt),
        "timeofday_counts": dict(time_cnt),
        "det_class_counts": dict(det_class_totals),
        "det_scale_buckets": dict(det_bucket_totals),
    }
    eda_all["bdd100k_100k"] = summary_100k
    summary_path.write_text(json.dumps(eda_all, indent=2), encoding="utf-8")

    # Update dataset_inventory_manifest.csv
    inv_path = manifests_dir / "dataset_inventory_manifest.csv"
    if inv_path.is_file():
        with inv_path.open("r", newline="", encoding="utf-8") as fh:
            inv_rows = list(csv.DictReader(fh))
        updated = False
        new_inv = {
            "dataset": "bdd100k_100k",
            "tasks": "det,lane,drivable",
            "status": "READY_LOCKED",
            "train_files": str(split_counts["train"]),
            "val_or_test_files": str(split_counts["val"] + split_counts["test"]),
            "labels_ready": f"YES (packed drivable_012+lane_2px PNG + 100K JSON; 10k_eval_overlap_train={overlaps_10k_train_cnt})",
        }
        for i, row in enumerate(inv_rows):
            if row.get("dataset") == "bdd100k_100k":
                inv_rows[i] = {k: new_inv.get(k, row.get(k, "")) for k in row.keys()}
                updated = True
        if not updated and inv_rows:
            inv_rows.append({k: new_inv.get(k, "") for k in inv_rows[0].keys()})
        if inv_rows:
            with inv_path.open("w", newline="", encoding="utf-8") as fh:
                w_inv = csv.DictWriter(fh, fieldnames=list(inv_rows[0].keys()))
                w_inv.writeheader()
                w_inv.writerows(inv_rows)

    # Append/replace BDD100K 100K section in eda_report.md
    eda_md = manifests_dir / "eda_report.md"
    sec_marker = "## 5. BDD100K 100K Driving (Det + Drivable + Lane 2px)"
    section = "\n".join(
        [
            sec_marker,
            "",
            f"- **Paired scanned**: `{len(records)}` (missing `{len(missing_pairs)}`, corrupt `{len(corrupt_files)}`, Bezier fallbacks area=`{fallback_area_total}` lane=`{fallback_lane_total}`)",
            f"- **Locked splits**: `train={split_counts['train']}` / `val={split_counts['val']}` / `test={split_counts['test']}` / `excluded={split_counts['excluded']}` (`exact_dup={exact_dups}`, `near_dup_dhash<=2={near_dups}`, `clip_leak={clip_leaks}`)",
            f"- **Cross-dataset 10K guard**: `{overlaps_10k_train_cnt}` `100k/train` samples share `clip_id` with `10k val|test` and are flagged (`overlaps_10k_eval=1`) so 4-task `UniPercepNet-L` skips them.",
            f"- **Mask density**: mean drivable `{summary_100k['mean_drivable_pct']}%` (`empty={empty_drivable}`), mean lane-2px `{summary_100k['mean_lane_pct']}%` (`empty={empty_lane}`)",
            f"- **Timeofday**: `{dict(time_cnt)}`",
            f"- **Weather**: `{dict(weather_cnt)}`",
            f"- **Det classes (all 100K JSONs)**: `{dict(det_class_totals.most_common())}`",
            f"- **Det scale buckets (raw 1280x720)**: `{dict(det_bucket_totals)}`",
            "",
        ]
    )
    if eda_md.is_file():
        old_txt = eda_md.read_text(encoding="utf-8")
        if sec_marker in old_txt:
            old_txt = old_txt[: old_txt.index(sec_marker)].rstrip() + "\n\n"
        eda_md.write_text(old_txt.rstrip() + "\n\n" + section, encoding="utf-8")
    else:
        eda_md.write_text(section, encoding="utf-8")

    print(
        f"[BDD100K 100K] DONE! Lock={lock_path} | counts={dict(split_counts)} | fallbacks={fallback_area_total}/{fallback_lane_total}",
        flush=True,
    )
    return summary_100k


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        default=str(repo_root / "data"),
    )
    parser.add_argument(
        "--manifests-dir",
        default=str(repo_root / "manifests"),
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--lane-thickness", type=int, default=2)
    parser.add_argument("--no-skip-existing", action="store_true")
    parser.add_argument("--max-per-split", type=int, default=None)
    args = parser.parse_args()

    run_prepare(
        data_root=Path(args.data_root),
        manifests_dir=Path(args.manifests_dir),
        workers=args.workers,
        lane_thickness=args.lane_thickness,
        skip_existing=not args.no_skip_existing,
        max_per_split=args.max_per_split,
    )


if __name__ == "__main__":
    main()
