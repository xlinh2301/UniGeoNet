"""Build locked train/val/test manifests, check duplicates/leakage, and run pre-training EDA."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFile
from scipy.ndimage import find_objects

from datasets.manifest_lock import compute_file_sha256 as sha256_file
from datasets.manifest_lock import verify_and_load_manifest

ImageFile.LOAD_TRUNCATED_IMAGES = False

# Official BDD100K 2021 instance segmentation bitmask R-channel mapping (1..8)
# Will be empirically cross-checked in EDA via aspect ratios & box areas.
BDD10K_CAT_NAMES = {
    1: "pedestrian",
    2: "rider",
    3: "car",
    4: "truck",
    5: "bus",
    6: "train",
    7: "motorcycle",
    8: "bicycle",
}


def default_data_root() -> Path:
    return Path(__file__).resolve().parents[2] / "data"


def default_manifests_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "manifests"


def compute_dhash(img_rgb: Image.Image) -> str:
    """64-bit difference hash for fast near-duplicate detection."""
    gray = img_rgb.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.reshape(-1):
        bits = (bits << 1) | int(b)
    return f"{bits:016x}"


def hamming_hex(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def _bucket_area(area: float) -> str:
    if area < 32.0 * 32.0:
        return "small"
    if area < 96.0 * 96.0:
        return "medium"
    return "large"


def _resolve_bdd_10k_paths(data_root: Path) -> tuple[Path, Path]:
    img_candidates = [
        data_root / "bdd100k/10k_hf",
        data_root / "bdd100k/bdd100k/images/10k_hf",
    ]
    msk_candidates = [
        data_root / "bdd100k/labels/ins_seg/bitmasks",
        data_root / "bdd100k/bdd100k/labels/ins_seg/bitmasks",
    ]
    img_root = next((p for p in img_candidates if (p / "train").is_dir()), img_candidates[0])
    msk_root = next((p for p in msk_candidates if (p / "train").is_dir()), msk_candidates[0])
    return img_root, msk_root


def process_bdd100k_10k(
    data_root: Path,
    manifests_dir: Path,
    val_ratio: float = 0.10,
    seed: int = 42,
    near_dup_hamming: int = 2,
) -> dict[str, Any]:
    """Scan BDD100K 10K ins_seg, deduplicate, prevent clip leakage, lock train/val/test."""
    img_root, msk_root = _resolve_bdd_10k_paths(data_root)

    # Fast relpath rebind when all image/mask SHA256 hashes already match existing manifest + EDA.
    old_manifest = manifests_dir / "bdd100k_10k_ins_seg_manifest.csv"
    old_summary_p = manifests_dir / "eda_summary.json"
    if old_manifest.is_file() and old_summary_p.is_file():
        old_summary = json.loads(old_summary_p.read_text(encoding="utf-8"))
        if "bdd100k_10k" in old_summary:
            with old_manifest.open("r", newline="", encoding="utf-8") as fh:
                old_rows = list(csv.DictReader(fh))
            rebound = True
            new_rows: list[dict[str, str]] = []
            for r in old_rows:
                sp_src = r["source_split"]
                sid = r["sample_id"]
                new_img = img_root / sp_src / f"{sid}.jpg"
                new_msk = msk_root / sp_src / f"{sid}.png"
                if not new_img.is_file() or not new_msk.is_file():
                    rebound = False
                    break
                if sha256_file(new_img) != r["image_sha256"] or sha256_file(new_msk) != r["mask_sha256"]:
                    rebound = False
                    break
                nr = dict(r)
                nr["image_relpath"] = os.path.relpath(new_img, data_root)
                nr["mask_relpath"] = os.path.relpath(new_msk, data_root)
                new_rows.append(nr)
            if rebound and new_rows:
                with old_manifest.open("w", newline="", encoding="utf-8") as fh:
                    writer = csv.DictWriter(fh, fieldnames=list(new_rows[0].keys()))
                    writer.writeheader()
                    writer.writerows(new_rows)
                lock_path = manifests_dir / "bdd100k_10k_ins_seg.lock.json"
                lock_obj = json.loads(lock_path.read_text(encoding="utf-8"))
                lock_obj["manifest_sha256"] = sha256_file(old_manifest)
                lock_obj["created_at_utc"] = datetime.now(timezone.utc).isoformat()
                lock_path.write_text(json.dumps(lock_obj, indent=2), encoding="utf-8")
                print(f"[BDD10K] Rebound {len(new_rows)} locked records to flattened paths with 100% SHA256 match!", flush=True)
                return old_summary["bdd100k_10k"]

    records: list[dict[str, Any]] = []
    missing_pairs: list[str] = []
    corrupt_files: list[str] = []

    raw_class_stats: dict[int, dict[str, Any]] = {
        cid: {"count": 0, "areas": [], "aspect_hw": [], "buckets": Counter()}
        for cid in range(1, 9)
    }
    resolutions = Counter()
    all_areas_raw: list[float] = []
    all_areas_scaled_480_800: list[float] = []
    inst_counts_per_img: list[int] = []
    unexpected_cat_ids: set[int] = set()

    for src_split in ("train", "val"):
        img_dir = img_root / src_split
        msk_dir = msk_root / src_split
        imgs = {p.stem: p for p in sorted(img_dir.glob("*.jpg"))}
        msks = {p.stem: p for p in sorted(msk_dir.glob("*.png"))}

        for stem in sorted(set(imgs) ^ set(msks)):
            missing_pairs.append(f"{src_split}/{stem}")

        paired_stems = sorted(set(imgs) & set(msks))
        for idx, stem in enumerate(paired_stems):
            img_p = imgs[stem]
            msk_p = msks[stem]
            try:
                with Image.open(img_p) as im:
                    im.load()
                    w, h = im.size
                    dhash = compute_dhash(im)
                with Image.open(msk_p) as mk:
                    mk.load()
                    rgba = np.asarray(mk.convert("RGBA"))
            except Exception as exc:  # pragma: no cover - defensive
                corrupt_files.append(f"{src_split}/{stem}: {exc}")
                continue

            if rgba.shape[0] != h or rgba.shape[1] != w:
                corrupt_files.append(
                    f"{src_split}/{stem}: size mismatch img={(w, h)} mask={rgba.shape[:2]}"
                )
                continue

            resolutions[(w, h)] += 1
            img_sha = sha256_file(img_p)
            msk_sha = sha256_file(msk_p)

            cat_map = rgba[..., 0]
            inst_map = rgba[..., 3].astype(np.int32)
            slices = find_objects(inst_map)

            cls_counter: Counter[int] = Counter()
            valid_inst = 0
            scale_480 = min(480.0 / h, 800.0 / w)

            for iid, slc in enumerate(slices, start=1):
                if slc is None:
                    continue
                sy, sx = slc
                sub_inst = inst_map[sy, sx]
                m = sub_inst == iid
                cls_nz = cat_map[sy, sx][m]
                cls_nz = cls_nz[cls_nz > 0]
                if cls_nz.size == 0:
                    continue
                cid = int(np.bincount(cls_nz).argmax())
                if cid not in raw_class_stats:
                    unexpected_cat_ids.add(cid)
                    continue
                bw = float(sx.stop - sx.start)
                bh = float(sy.stop - sy.start)
                if bw < 1.0 or bh < 1.0:
                    continue
                valid_inst += 1
                cls_counter[cid] += 1
                area = bw * bh
                all_areas_raw.append(area)
                all_areas_scaled_480_800.append(area * (scale_480 ** 2))
                raw_class_stats[cid]["count"] += 1
                raw_class_stats[cid]["areas"].append(area)
                raw_class_stats[cid]["aspect_hw"].append(bh / max(1.0, bw))
                raw_class_stats[cid]["buckets"][_bucket_area(area)] += 1

            inst_counts_per_img.append(valid_inst)
            records.append(
                {
                    "sample_id": stem,
                    "clip_id": stem.split("-")[0],
                    "dataset": "bdd100k_10k_ins_seg",
                    "source_split": src_split,
                    "split": "",
                    "image_relpath": os.path.relpath(img_p, data_root),
                    "mask_relpath": os.path.relpath(msk_p, data_root),
                    "image_sha256": img_sha,
                    "mask_sha256": msk_sha,
                    "dhash": dhash,
                    "width": w,
                    "height": h,
                    "num_instances": valid_inst,
                    "class_counts_json": json.dumps(
                        {str(k): int(v) for k, v in sorted(cls_counter.items())}
                    ),
                    "is_duplicate": "0",
                    "duplicate_of": "",
                    "clip_leak_with_test": "0",
                    "excluded_reason": "",
                }
            )
            if (idx + 1) % 1000 == 0:
                print(f"[BDD10K EDA] {src_split}: scanned {idx + 1}/{len(paired_stems)}", flush=True)

    # 1) Put official source_split == "val" first as canonical held-out `test` split
    #    so any duplicate/clip overlap against `test` removes the `source=train` twin!
    records.sort(key=lambda r: (0 if r["source_split"] == "val" else 1, r["sample_id"]))

    seen_sha: dict[str, str] = {}
    dhash_buckets: dict[int, list[tuple[str, str, str]]] = defaultdict(list)  # upper 16 bits -> entries
    test_clips = {r["clip_id"] for r in records if r["source_split"] == "val"}

    exact_dups: list[tuple[str, str]] = []
    near_dups: list[tuple[str, str, int]] = []
    clip_leaks: list[str] = []

    for r in records:
        sha = r["image_sha256"]
        dh = r["dhash"]
        if sha in seen_sha:
            r["is_duplicate"] = "1"
            r["duplicate_of"] = seen_sha[sha]
            r["split"] = "excluded"
            r["excluded_reason"] = "exact_sha256_duplicate"
            exact_dups.append((r["sample_id"], seen_sha[sha]))
            continue
        seen_sha[sha] = r["sample_id"]

        # Near-duplicate check across dhash Hamming <= near_dup_hamming using 4-chunk pigeonhole buckets
        dh_int = int(dh, 16)
        matched_near: tuple[str, int] | None = None
        for shift in (0, 16, 32, 48):
            key = (shift, (dh_int >> shift) & 0xFFFF)
            for cand_id, cand_dh, _ in dhash_buckets[key]:
                dist = hamming_hex(dh, cand_dh)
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
            near_dups.append((r["sample_id"], matched_near[0], matched_near[1]))
            continue

        for shift in (0, 16, 32, 48):
            key = (shift, (dh_int >> shift) & 0xFFFF)
            dhash_buckets[key].append((r["sample_id"], dh, r["source_split"]))

        if r["source_split"] == "val":
            r["split"] = "test"
        elif r["clip_id"] in test_clips:
            r["clip_leak_with_test"] = "1"
            r["split"] = "excluded"
            r["excluded_reason"] = "clip_id_overlap_with_test"
            clip_leaks.append(r["sample_id"])

    # 2) Deterministically split remaining clean `train` clips into `train` and `val` (zero clip overlap!)
    remaining_clips = sorted(
        {r["clip_id"] for r in records if r["source_split"] == "train" and r["split"] == ""}
    )
    rng = random.Random(seed)
    rng.shuffle(remaining_clips)
    n_val_clips = max(1, int(round(len(remaining_clips) * val_ratio)))
    val_clips = set(remaining_clips[:n_val_clips])

    for r in records:
        if r["split"] == "":
            r["split"] = "val" if r["clip_id"] in val_clips else "train"

    # Re-sort cleanly by (split, sample_id)
    records.sort(key=lambda r: (r["split"], r["sample_id"]))

    # Strict anti-leakage assertions
    split_shas: dict[str, set[str]] = defaultdict(set)
    split_clips: dict[str, set[str]] = defaultdict(set)
    split_ids: dict[str, set[str]] = defaultdict(set)
    for r in records:
        sp = r["split"]
        if sp == "excluded":
            continue
        assert r["image_sha256"] not in split_shas[sp], f"Intra-split dup in {sp}"
        assert r["sample_id"] not in split_ids[sp], f"Dup sample_id in {sp}"
        split_shas[sp].add(r["image_sha256"])
        split_clips[sp].add(r["clip_id"])
        split_ids[sp].add(r["sample_id"])

    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not (split_shas[a] & split_shas[b]), f"SHA overlap {a} vs {b}"
        assert not (split_clips[a] & split_clips[b]), f"Clip overlap {a} vs {b}"
        assert not (split_ids[a] & split_ids[b]), f"Sample ID overlap {a} vs {b}"

    manifest_path = manifests_dir / "bdd100k_10k_ins_seg_manifest.csv"
    fieldnames = list(records[0].keys())
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    split_counts = Counter(r["split"] for r in records)
    split_hashes: dict[str, str] = {}
    for sp in ("train", "val", "test", "excluded"):
        h = hashlib.sha256()
        for r in records:
            if r["split"] == sp:
                h.update(f"{r['sample_id']}:{r['image_sha256']}:{r['mask_sha256']}\n".encode())
        split_hashes[sp] = h.hexdigest()

    lock_obj = {
        "dataset": "bdd100k_10k_ins_seg",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "val_ratio": val_ratio,
        "near_dup_hamming": near_dup_hamming,
        "manifest_file": manifest_path.name,
        "manifest_sha256": sha256_file(manifest_path),
        "counts": dict(split_counts),
        "unique_clips_per_split": {k: len(v) for k, v in split_clips.items()},
        "split_hashes": split_hashes,
        "anti_leakage_verified": True,
    }
    lock_path = manifests_dir / "bdd100k_10k_ins_seg.lock.json"
    lock_path.write_text(json.dumps(lock_obj, indent=2), encoding="utf-8")

    # Class CSV + summary
    class_rows = []
    for cid in range(1, 9):
        st = raw_class_stats[cid]
        cnt = st["count"]
        areas = st["areas"]
        hws = st["aspect_hw"]
        class_rows.append(
            {
                "cat_id": cid,
                "label_idx": cid - 1,
                "name": BDD10K_CAT_NAMES[cid],
                "instances": cnt,
                "pct_instances": round(100.0 * cnt / max(1, sum(s["count"] for s in raw_class_stats.values())), 2),
                "small_pct": round(100.0 * st["buckets"]["small"] / max(1, cnt), 1),
                "medium_pct": round(100.0 * st["buckets"]["medium"] / max(1, cnt), 1),
                "large_pct": round(100.0 * st["buckets"]["large"] / max(1, cnt), 1),
                "median_area_px2": round(statistics.median(areas), 1) if areas else 0.0,
                "median_aspect_h_over_w": round(statistics.median(hws), 3) if hws else 0.0,
            }
        )
    class_csv = manifests_dir / "eda_bdd100k_10k_classes.csv"
    with class_csv.open("w", newline="", encoding="utf-8") as fh:
        w_csv = csv.DictWriter(fh, fieldnames=list(class_rows[0].keys()))
        w_csv.writeheader()
        w_csv.writerows(class_rows)

    raw_buckets = Counter(_bucket_area(a) for a in all_areas_raw)
    scaled_buckets = Counter(_bucket_area(a) for a in all_areas_scaled_480_800)

    return {
        "total_paired_scanned": len(records),
        "missing_pairs": missing_pairs,
        "corrupt_files": corrupt_files,
        "unexpected_cat_ids": sorted(unexpected_cat_ids),
        "resolutions": {f"{k[0]}x{k[1]}": v for k, v in resolutions.items()},
        "empty_instance_images": sum(1 for c in inst_counts_per_img if c == 0),
        "instances_per_image": {
            "total": sum(inst_counts_per_img),
            "min": min(inst_counts_per_img) if inst_counts_per_img else 0,
            "median": statistics.median(inst_counts_per_img) if inst_counts_per_img else 0,
            "mean": round(statistics.mean(inst_counts_per_img), 2) if inst_counts_per_img else 0,
            "p95": int(np.percentile(inst_counts_per_img, 95)) if inst_counts_per_img else 0,
            "max": max(inst_counts_per_img) if inst_counts_per_img else 0,
        },
        "box_scale_raw_1280x720": dict(raw_buckets),
        "box_scale_resized_480x800": dict(scaled_buckets),
        "exact_sha256_duplicates": exact_dups,
        "near_duplicates_dhash": near_dups,
        "clip_overlap_with_test_count": len(clip_leaks),
        "locked_splits": dict(split_counts),
        "class_table": class_rows,
        "manifest_path": str(manifest_path),
        "lock_path": str(lock_path),
    }


def process_coco_val2017(data_root: Path, manifests_dir: Path) -> dict[str, Any]:
    """Scan COCO val2017 images & JSON, verify SHA256 uniqueness, write manifest & lock."""
    coco_img_dir = data_root / "coco/val2017"
    coco_ann = data_root / "coco/annotations/instances_val2017.json"
    coco_data = json.loads(coco_ann.read_text(encoding="utf-8"))

    cat_names = {c["id"]: c["name"] for c in coco_data["categories"]}
    anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in coco_data["annotations"]:
        if not ann.get("iscrowd", 0):
            anns_by_img[ann["image_id"]].append(ann)

    records: list[dict[str, Any]] = []
    missing_files: list[str] = []
    corrupt_files: list[str] = []
    sha_seen: dict[str, str] = {}
    dups: list[tuple[str, str]] = []
    cat_counts: Counter[int] = Counter()
    scale_buckets: Counter[str] = Counter()
    inst_counts: list[int] = []
    res_counter: Counter[tuple[int, int]] = Counter()

    for idx, im_info in enumerate(sorted(coco_data["images"], key=lambda x: x["id"])):
        fname = im_info["file_name"]
        img_p = coco_img_dir / fname
        if not img_p.is_file():
            missing_files.append(fname)
            continue
        try:
            with Image.open(img_p) as im:
                im.load()
                w, h = im.size
                dhash = compute_dhash(im)
        except Exception as exc:  # pragma: no cover
            corrupt_files.append(f"{fname}: {exc}")
            continue

        sha = sha256_file(img_p)
        is_dup = sha in sha_seen
        dup_of = sha_seen.get(sha, "")
        if not is_dup:
            sha_seen[sha] = str(im_info["id"])
        else:
            dups.append((str(im_info["id"]), dup_of))

        anns = anns_by_img.get(im_info["id"], [])
        valid_anns = [a for a in anns if a["bbox"][2] >= 1.0 and a["bbox"][3] >= 1.0]
        inst_counts.append(len(valid_anns))
        res_counter[(w, h)] += 1
        for a in valid_anns:
            cat_counts[a["category_id"]] += 1
            scale_buckets[_bucket_area(float(a["bbox"][2] * a["bbox"][3]))] += 1

        records.append(
            {
                "sample_id": str(im_info["id"]),
                "dataset": "coco_val2017",
                "source_split": "val2017",
                "split": "excluded" if is_dup else "test",
                "file_name": fname,
                "image_relpath": os.path.relpath(img_p, data_root),
                "image_sha256": sha,
                "dhash": dhash,
                "width": w,
                "height": h,
                "num_instances": len(valid_anns),
                "is_duplicate": "1" if is_dup else "0",
                "duplicate_of": dup_of,
                "excluded_reason": "exact_sha256_duplicate" if is_dup else "",
            }
        )
        if (idx + 1) % 2500 == 0:
            print(f"[COCO val2017 EDA] scanned {idx + 1}/{len(coco_data['images'])}", flush=True)

    manifest_path = manifests_dir / "coco_val2017_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        w_csv = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
        w_csv.writeheader()
        w_csv.writerows(records)

    h = hashlib.sha256()
    for r in records:
        if r["split"] == "test":
            h.update(f"{r['sample_id']}:{r['image_sha256']}\n".encode())
    lock_obj = {
        "dataset": "coco_val2017",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_file": manifest_path.name,
        "manifest_sha256": sha256_file(manifest_path),
        "counts": dict(Counter(r["split"] for r in records)),
        "split_hashes": {"test": h.hexdigest()},
    }
    lock_path = manifests_dir / "coco_val2017.lock.json"
    lock_path.write_text(json.dumps(lock_obj, indent=2), encoding="utf-8")

    cls_csv = manifests_dir / "eda_coco_val2017_classes.csv"
    sorted_cats = sorted(cat_counts.items(), key=lambda x: -x[1])
    with cls_csv.open("w", newline="", encoding="utf-8") as fh:
        w_csv = csv.DictWriter(fh, fieldnames=["cat_id", "name", "instances"])
        w_csv.writeheader()
        for cid, cnt in sorted_cats:
            w_csv.writerow({"cat_id": cid, "name": cat_names.get(cid, str(cid)), "instances": cnt})

    return {
        "total_images_in_json": len(coco_data["images"]),
        "total_scanned": len(records),
        "missing_files": missing_files,
        "corrupt_files": corrupt_files,
        "exact_sha256_duplicates": dups,
        "empty_instance_images": sum(1 for c in inst_counts if c == 0),
        "instances_per_image": {
            "total": sum(inst_counts),
            "median": statistics.median(inst_counts) if inst_counts else 0,
            "mean": round(statistics.mean(inst_counts), 2) if inst_counts else 0,
            "max": max(inst_counts) if inst_counts else 0,
        },
        "box_scale_raw": dict(scale_buckets),
        "top_5_classes": [(cat_names.get(cid, str(cid)), cnt) for cid, cnt in sorted_cats[:5]],
        "manifest_path": str(manifest_path),
        "lock_path": str(lock_path),
    }


def write_inventory(data_root: Path, manifests_dir: Path) -> list[dict[str, Any]]:
    def _cnt_flat(rel: str) -> int:
        p = data_root / rel
        if not p.is_dir():
            return 0
        with os.scandir(p) as it:
            return sum(1 for entry in it if entry.is_file())

    rows = [
        {
            "dataset": "bdd100k_10k_ins_seg",
            "tasks": "det,ins_seg",
            "status": "READY",
            "train_files": _cnt_flat("bdd100k/10k_hf/train") or _cnt_flat("bdd100k/bdd100k/images/10k_hf/train"),
            "val_or_test_files": _cnt_flat("bdd100k/10k_hf/val") or _cnt_flat("bdd100k/bdd100k/images/10k_hf/val"),
            "labels_ready": "YES (bitmasks train=7000, val=1000)",
        },
        {
            "dataset": "coco_val2017",
            "tasks": "det,ins_seg",
            "status": "READY_EVAL_ONLY",
            "train_files": 0,
            "val_or_test_files": _cnt_flat("coco/val2017"),
            "labels_ready": "YES (instances_val2017.json)",
        },
        {
            "dataset": "tusimple",
            "tasks": "lane",
            "status": "PARTIAL_500_OF_6408_TORRENT_ACTIVE",
            "train_files": 200,
            "val_or_test_files": 300,
            "labels_ready": "PARTIAL (500/6408 paired; 5908 missing while TuSimple.zip torrent downloads)",
        },
        {
            "dataset": "coco_train2017",
            "tasks": "det,ins_seg",
            "status": "DOWNLOADING" if not (data_root / "coco/train2017").is_dir() else "READY",
            "train_files": _cnt_flat("coco/train2017"),
            "val_or_test_files": 0,
            "labels_ready": "JSON ready; train2017 images pending",
        },
        {
            "dataset": "bdd100k_100k",
            "tasks": "det,lane,drivable",
            "status": "IMAGES_READY_LABELS_PENDING",
            "train_files": _cnt_flat("bdd100k/100k/train"),
            "val_or_test_files": _cnt_flat("bdd100k/100k/val"),
            "labels_ready": "DOWNLOADING (bdd100k_labels.zip)",
        },
        {
            "dataset": "culane",
            "tasks": "lane",
            "status": "DOWNLOADING",
            "train_files": 0,
            "val_or_test_files": 0,
            "labels_ready": "NO (list only; image tars downloading)",
        },
        {
            "dataset": "curvelanes",
            "tasks": "lane",
            "status": "DOWNLOADING",
            "train_files": 0,
            "val_or_test_files": 0,
            "labels_ready": "NO (downloading)",
        },
    ]
    inv_path = manifests_dir / "dataset_inventory_manifest.csv"
    with inv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def process_tusimple(
    data_root: Path,
    manifests_dir: Path,
    val_ratio: float = 0.10,
    seed: int = 42,
    near_dup_hamming: int = 2,
) -> dict[str, Any]:
    """Scan TuSimple seg_label (train_val + test), deduplicate, lock train/val/test, and EDA."""
    tu_root = data_root / "tusimple"
    list_dir = tu_root / "seg_label/list"
    missing_files: list[str] = []
    corrupt_files: list[str] = []
    records: list[dict[str, Any]] = []
    fg_ratios: list[float] = []
    lane_counts: list[int] = []
    resolutions: Counter[tuple[int, int]] = Counter()
    batch_counts: Counter[str] = Counter()

    for src_split, list_name in [("test", "test_gt.txt"), ("train_val", "train_val_gt.txt")]:
        lines = (list_dir / list_name).read_text(encoding="utf-8").strip().splitlines()
        for idx, line in enumerate(lines):
            parts = line.split()
            if len(parts) < 2:
                continue
            img_p = tu_root / parts[0].lstrip("/")
            msk_p = tu_root / parts[1].lstrip("/")
            rel_img_in_tu = parts[0].lstrip("/")
            clip_batch = rel_img_in_tu.split("/")[1] if "/" in rel_img_in_tu else src_split
            clip_id = "/".join(rel_img_in_tu.split("/")[1:3])
            sample_id = f"{clip_id.replace('/', '_')}_{Path(rel_img_in_tu).stem}"

            if not img_p.is_file() or not msk_p.is_file():
                missing_files.append(f"{src_split}:{rel_img_in_tu}")
                continue
            try:
                with Image.open(img_p) as im:
                    im.load()
                    w, h = im.size
                    dh = compute_dhash(im)
                with Image.open(msk_p) as mk:
                    mk.load()
                    mk_arr = np.asarray(mk)
            except Exception as exc:  # pragma: no cover
                corrupt_files.append(f"{src_split}:{rel_img_in_tu}: {exc}")
                continue

            if mk_arr.ndim == 3:
                mk_gray = mk_arr[..., 0]
            else:
                mk_gray = mk_arr
            if mk_gray.shape[0] != h or mk_gray.shape[1] != w:
                corrupt_files.append(f"{src_split}:{rel_img_in_tu}: shape mismatch")
                continue

            resolutions[(w, h)] += 1
            batch_counts[f"{src_split}:{clip_batch}"] += 1
            nz = mk_gray > 0
            fg_ratios.append(float(nz.mean()))
            n_lanes = int(np.unique(mk_gray[nz]).size) if nz.any() else 0
            lane_counts.append(n_lanes)

            records.append(
                {
                    "sample_id": sample_id,
                    "clip_id": clip_id,
                    "dataset": "tusimple_lane",
                    "source_split": src_split,
                    "split": "",
                    "image_relpath": os.path.relpath(img_p, data_root),
                    "mask_relpath": os.path.relpath(msk_p, data_root),
                    "image_sha256": sha256_file(img_p),
                    "mask_sha256": sha256_file(msk_p),
                    "dhash": dh,
                    "width": w,
                    "height": h,
                    "fg_ratio": f"{nz.mean():.6f}",
                    "num_lanes": n_lanes,
                    "is_duplicate": "0",
                    "duplicate_of": "",
                    "excluded_reason": "",
                }
            )
            if (idx + 1) % 1500 == 0:
                print(f"[TuSimple EDA] {src_split}: scanned {idx + 1}/{len(lines)}", flush=True)

    # Deduplicate (test first so test frames are canonical)
    records.sort(key=lambda r: (0 if r["source_split"] == "test" else 1, r["sample_id"]))
    seen_sha: dict[str, str] = {}
    dhash_buckets: dict[tuple[int, int], list[tuple[str, str]]] = defaultdict(list)
    test_clips = {r["clip_id"] for r in records if r["source_split"] == "test"}
    exact_dups: list[tuple[str, str]] = []
    near_dups: list[tuple[str, str, int]] = []
    clip_leaks = 0

    for r in records:
        sha = r["image_sha256"]
        dh = r["dhash"]
        if sha in seen_sha:
            r["is_duplicate"] = "1"
            r["duplicate_of"] = seen_sha[sha]
            r["split"] = "excluded"
            r["excluded_reason"] = "exact_sha256_duplicate"
            exact_dups.append((r["sample_id"], seen_sha[sha]))
            continue
        seen_sha[sha] = r["sample_id"]

        dh_int = int(dh, 16)
        matched_near: tuple[str, int] | None = None
        for shift in (0, 16, 32, 48):
            key = (shift, (dh_int >> shift) & 0xFFFF)
            for cand_id, cand_dh in dhash_buckets[key]:
                dist = hamming_hex(dh, cand_dh)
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
            near_dups.append((r["sample_id"], matched_near[0], matched_near[1]))
            continue

        for shift in (0, 16, 32, 48):
            key = (shift, (dh_int >> shift) & 0xFFFF)
            dhash_buckets[key].append((r["sample_id"], dh))

        if r["source_split"] == "test":
            r["split"] = "test"
        elif r["clip_id"] in test_clips:
            r["split"] = "excluded"
            r["excluded_reason"] = "clip_id_overlap_with_test"
            clip_leaks += 1

    # Split remaining train_val by clip_id into train / val (official TuSimple uses 0531+part or stratified clip split)
    rem_clips = sorted({r["clip_id"] for r in records if r["source_split"] == "train_val" and r["split"] == ""})
    rng = random.Random(seed)
    rng.shuffle(rem_clips)
    val_clips = set(rem_clips[: max(1, int(round(len(rem_clips) * val_ratio)))])
    for r in records:
        if r["split"] == "":
            r["split"] = "val" if r["clip_id"] in val_clips else "train"

    records.sort(key=lambda r: (r["split"], r["sample_id"]))
    split_shas: dict[str, set[str]] = defaultdict(set)
    split_clips: dict[str, set[str]] = defaultdict(set)
    for r in records:
        if r["split"] == "excluded":
            continue
        assert r["image_sha256"] not in split_shas[r["split"]]
        split_shas[r["split"]].add(r["image_sha256"])
        split_clips[r["split"]].add(r["clip_id"])
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not (split_shas[a] & split_shas[b]), f"TuSimple SHA overlap {a}/{b}"
        assert not (split_clips[a] & split_clips[b]), f"TuSimple clip overlap {a}/{b}"

    manifest_path = manifests_dir / "tusimple_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        w_csv = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
        w_csv.writeheader()
        w_csv.writerows(records)

    split_counts = Counter(r["split"] for r in records)
    split_hashes: dict[str, str] = {}
    for sp in ("train", "val", "test", "excluded"):
        h = hashlib.sha256()
        for r in records:
            if r["split"] == sp:
                h.update(f"{r['sample_id']}:{r['image_sha256']}:{r['mask_sha256']}\n".encode())
        split_hashes[sp] = h.hexdigest()

    lock_obj = {
        "dataset": "tusimple_lane",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "val_ratio": val_ratio,
        "manifest_file": manifest_path.name,
        "manifest_sha256": sha256_file(manifest_path),
        "counts": dict(split_counts),
        "split_hashes": split_hashes,
        "anti_leakage_verified": True,
    }
    lock_path = manifests_dir / "tusimple.lock.json"
    lock_path.write_text(json.dumps(lock_obj, indent=2), encoding="utf-8")

    return {
        "total_scanned": len(records),
        "missing_files": missing_files,
        "corrupt_files": corrupt_files,
        "resolutions": {f"{k[0]}x{k[1]}": v for k, v in resolutions.items()},
        "batches": dict(batch_counts),
        "empty_mask_images": sum(1 for c in lane_counts if c == 0),
        "mean_fg_lane_pct": round(100.0 * statistics.mean(fg_ratios), 3) if fg_ratios else 0.0,
        "lanes_per_image": {
            "min": min(lane_counts) if lane_counts else 0,
            "median": statistics.median(lane_counts) if lane_counts else 0,
            "max": max(lane_counts) if lane_counts else 0,
        },
        "exact_sha256_duplicates": exact_dups,
        "near_duplicates_dhash_count": len(near_dups),
        "clip_overlap_with_test_count": clip_leaks,
        "locked_splits": dict(split_counts),
        "manifest_path": str(manifest_path),
        "lock_path": str(lock_path),
    }


def write_eda_markdown(
    manifests_dir: Path,
    bdd_eda: dict[str, Any],
    coco_eda: dict[str, Any],
    inv_rows: list[dict[str, Any]],
    tu_eda: dict[str, Any] | None = None,
) -> None:
    lines = [
        "# Pre-Training Data Manifest, Split Lock & EDA Report",
        "",
        f"Generated: `{datetime.now(timezone.utc).isoformat()}`",
        "",
        "## 1. Dataset Readiness Inventory",
        "| Dataset | Tasks | Status | Train | Val/Test | Labels |",
        "|---|---|---|---:|---:|---|",
    ]
    for r in inv_rows:
        lines.append(
            f"| {r['dataset']} | {r['tasks']} | {r['status']} | {r['train_files']} | {r['val_or_test_files']} | {r['labels_ready']} |"
        )

    lines.extend(
        [
            "",
            "## 2. BDD100K 10K Instance Segmentation EDA & Anti-Leakage Lock",
            f"- Total pairs scanned: **{bdd_eda['total_paired_scanned']}** (missing pairs: {len(bdd_eda['missing_pairs'])}, corrupt: {len(bdd_eda['corrupt_files'])})",
            f"- Resolutions: `{bdd_eda['resolutions']}`",
            f"- Empty instance images (0 valid boxes): **{bdd_eda['empty_instance_images']}**",
            f"- Instances per image: `{bdd_eda['instances_per_image']}`",
            f"- Exact SHA256 duplicates removed: **{len(bdd_eda['exact_sha256_duplicates'])}** -> `{bdd_eda['exact_sha256_duplicates']}`",
            f"- Near-duplicates removed (dHash <= 2): **{len(bdd_eda['near_duplicates_dhash'])}**",
            f"- Clip-ID overlap between source=train and held-out test removed from train: **{bdd_eda['clip_overlap_with_test_count']}** images",
            f"- Locked active split counts: `{bdd_eda['locked_splits']}`",
            f"- Box scale @ raw 1280x720: `{bdd_eda['box_scale_raw_1280x720']}`",
            f"- Box scale @ resized 480x800: `{bdd_eda['box_scale_resized_480x800']}`",
            "",
            "### BDD100K 10K Class Distribution & Geometry Verification",
            "| cat_id | label_idx | name | instances | % | small% | medium% | large% | median_area | median_h/w |",
            "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in bdd_eda["class_table"]:
        lines.append(
            f"| {row['cat_id']} | {row['label_idx']} | {row['name']} | {row['instances']} | {row['pct_instances']} | {row['small_pct']} | {row['medium_pct']} | {row['large_pct']} | {row['median_area_px2']} | {row['median_aspect_h_over_w']} |"
        )

    lines.extend(
        [
            "",
            "## 3. COCO val2017 EDA & Lock",
            f"- Total images in JSON: **{coco_eda['total_images_in_json']}**, scanned: **{coco_eda['total_scanned']}** (missing: {len(coco_eda['missing_files'])}, corrupt: {len(coco_eda['corrupt_files'])})",
            f"- Exact SHA256 duplicates: **{len(coco_eda['exact_sha256_duplicates'])}** -> `{coco_eda['exact_sha256_duplicates']}`",
            f"- Empty images: **{coco_eda['empty_instance_images']}**",
            f"- Instances summary: `{coco_eda['instances_per_image']}`",
            f"- Box scale (raw): `{coco_eda['box_scale_raw']}`",
            f"- Top 5 classes: `{coco_eda['top_5_classes']}`",
            "",
        ]
    )
    if tu_eda is not None:
        lines.extend(
            [
                "## 4. TuSimple Lane Segmentation EDA & Lock",
                f"- Total scanned: **{tu_eda['total_scanned']}** (missing: {len(tu_eda['missing_files'])}, corrupt: {len(tu_eda['corrupt_files'])})",
                f"- Resolutions: `{tu_eda['resolutions']}`",
                f"- Sub-batches: `{tu_eda['batches']}`",
                f"- Empty mask images: **{tu_eda['empty_mask_images']}** | Mean foreground lane pixels: **{tu_eda['mean_fg_lane_pct']}%** | Lanes/img: `{tu_eda['lanes_per_image']}`",
                f"- Exact SHA256 duplicates: **{len(tu_eda['exact_sha256_duplicates'])}**, Near-dups (`dHash <= 2`): **{tu_eda['near_duplicates_dhash_count']}**, Clip overlap: **{tu_eda['clip_overlap_with_test_count']}**",
                f"- Locked active split counts: `{tu_eda['locked_splits']}`",
                "",
            ]
        )
    (manifests_dir / "eda_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create locked manifests and run pre-training EDA")
    parser.add_argument("--data-root", type=Path, default=default_data_root())
    parser.add_argument("--manifests-dir", type=Path, default=default_manifests_dir())
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--near-dup-hamming", type=int, default=2)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    args.manifests_dir.mkdir(parents=True, exist_ok=True)
    if args.verify_only:
        for lock_file in sorted(args.manifests_dir.glob("*.lock.json")):
            lock_data = json.loads(lock_file.read_text(encoding="utf-8"))
            m_file = args.manifests_dir / lock_data["manifest_file"]
            first_split = next(s for s in lock_data["counts"] if s != "excluded")
            verify_and_load_manifest(m_file, split=first_split, lock_path=lock_file)
            print(json.dumps({"lock": str(lock_file), "verified": True, "counts": lock_data["counts"]}))
        return

    inv_rows = write_inventory(args.data_root, args.manifests_dir)
    bdd_eda = process_bdd100k_10k(
        args.data_root,
        args.manifests_dir,
        val_ratio=args.val_ratio,
        seed=args.seed,
        near_dup_hamming=args.near_dup_hamming,
    )
    coco_summary_p = args.manifests_dir / "eda_summary.json"
    if (args.manifests_dir / "coco_val2017.lock.json").is_file() and coco_summary_p.is_file():
        old_sum = json.loads(coco_summary_p.read_text(encoding="utf-8"))
        coco_eda = old_sum.get("coco_val2017") or process_coco_val2017(args.data_root, args.manifests_dir)
    else:
        coco_eda = process_coco_val2017(args.data_root, args.manifests_dir)

    tu_eda = None
    if (args.data_root / "tusimple/seg_label/list/test_gt.txt").is_file():
        tu_eda = process_tusimple(
            args.data_root,
            args.manifests_dir,
            val_ratio=args.val_ratio,
            seed=args.seed,
            near_dup_hamming=args.near_dup_hamming,
        )

    summary = {"inventory": inv_rows, "bdd100k_10k": bdd_eda, "coco_val2017": coco_eda, "tusimple": tu_eda}
    (args.manifests_dir / "eda_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    write_eda_markdown(args.manifests_dir, bdd_eda, coco_eda, inv_rows, tu_eda=tu_eda)

    for lock_file in sorted(args.manifests_dir.glob("*.lock.json")):
        lock_data = json.loads(lock_file.read_text(encoding="utf-8"))
        m_file = args.manifests_dir / lock_data["manifest_file"]
        first_split = next(iter(lock_data["counts"]))
        rows = verify_and_load_manifest(m_file, split=first_split, lock_path=lock_file)
        print("LOCK VERIFIED:", lock_file.name, "counts=", lock_data["counts"], "loaded=", len(rows))
    print("EDA report saved to:", args.manifests_dir / "eda_report.md")


if __name__ == "__main__":
    main()
