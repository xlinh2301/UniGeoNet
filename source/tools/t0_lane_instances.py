"""T0: measure whether stride-4 per-lane targets reconstruct BDD100K lane masks.

Run with tools/run_in_mlr.sh python tools/t0_lane_instances.py [--n 2000].
Only aggregated metrics are written; targets are generated and decoded in each worker.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import statistics
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from tools.prepare_bdd100k_100k import _flatten_lane_poly


ROOT = Path(__file__).resolve().parents[2]
SIZES = ((384, 640), (736, 1280))
THRESHOLDS = (3, 4, 6)
KERNEL = np.ones((7, 7), np.uint8)


def dense(poly: np.ndarray, spacing: float = 1.0) -> np.ndarray:
    delta = np.diff(poly.astype(np.float32), axis=0)
    length = np.linalg.norm(delta, axis=1)
    pieces = [poly[0:1].astype(np.float32)]
    for p, d, dist in zip(poly[:-1], delta, length):
        if dist > 0:
            t = np.linspace(0, 1, max(2, int(np.ceil(dist / spacing)) + 1), dtype=np.float32)[1:]
            pieces.append(p[None, :] + t[:, None] * d[None, :])
    return np.concatenate(pieces)


def arc_length(points: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def pair_midline(a: np.ndarray, b: np.ndarray, threshold: int) -> np.ndarray | None:
    """Match overlapping arclengths; require reciprocal proximity and aligned tangents."""
    if len(a) < 12 or len(b) < 12:
        return None
    ta, tb = cKDTree(a), cKDTree(b)
    da, ib = tb.query(a)
    db, ia = ta.query(b)
    good_a, good_b = da < threshold, db < threshold
    if min(good_a.mean(), good_b.mean()) < 0.8:
        return None
    if (float(da[good_a].mean()) + float(db[good_b].mean())) / 2 >= threshold:
        return None
    va = a[min(len(a) - 1, len(a) // 2 + 5)] - a[max(0, len(a) // 2 - 5)]
    vb = b[min(len(b) - 1, len(b) // 2 + 5)] - b[max(0, len(b) // 2 - 5)]
    cosine = float(np.dot(va, vb) / max(1e-6, np.linalg.norm(va) * np.linalg.norm(vb)))
    if abs(cosine) < 0.9:
        return None
    return (a + b[ib]) / 2 if len(a) >= len(b) else (b + a[ia]) / 2


def merge_lanes(lanes: list[np.ndarray], threshold: int) -> tuple[list[np.ndarray], int]:
    candidates = []
    for i, a in enumerate(lanes):
        for j in range(i + 1, len(lanes)):
            b = lanes[j]
            if (np.max(a, axis=0) + threshold < np.min(b, axis=0)).any() or (
                np.max(b, axis=0) + threshold < np.min(a, axis=0)
            ).any():
                continue
            mid = pair_midline(a, b, threshold)
            if mid is not None:
                dist = np.linalg.norm(a - b[cKDTree(b).query(a)[1]], axis=1).mean()
                candidates.append((dist, i, j, mid))
    used = set()
    mids = []
    for _, i, j, mid in sorted(candidates, key=lambda item: item[0]):
        if i not in used and j not in used:
            used.update((i, j))
            mids.append(mid)
    return [lane for i, lane in enumerate(lanes) if i not in used] + mids, len(mids)


def encode(points: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Heat, double-angle orientation, offset in cell units, all cropped to radius 2."""
    h, w = size[0] // 4, size[1] // 4
    sx, sy = 1280 / size[1] * 4, 720 / size[0] * 4
    xy = points / np.array([sx, sy], dtype=np.float32)
    heat = np.zeros((h, w), np.float32)
    orientation = np.zeros((h, w, 2), np.float32)
    offset = np.zeros((h, w, 2), np.float32)
    x0, y0 = np.maximum(0, np.floor(xy.min(axis=0) - 2).astype(int))
    x1, y1 = np.minimum([w, h], np.ceil(xy.max(axis=0) + 3).astype(int))
    if x0 >= x1 or y0 >= y1:
        return heat, orientation, offset
    yy, xx = np.mgrid[y0:y1, x0:x1]
    cells = np.column_stack((xx.ravel(), yy.ravel())).astype(np.float32)
    d, idx = cKDTree(xy).query(cells)
    valid = d <= 2
    if not valid.any():
        return heat, orientation, offset
    selected = cells[valid].astype(int)
    ids = idx[valid]
    gy, gx = selected[:, 1], selected[:, 0]
    heat[gy, gx] = np.exp(-0.5 * d[valid] ** 2)
    offset[gy, gx] = xy[ids] - cells[valid]
    prev = xy[np.maximum(ids - 2, 0)]
    nxt = xy[np.minimum(ids + 2, len(xy) - 1)]
    angle = np.arctan2(nxt[:, 1] - prev[:, 1], nxt[:, 0] - prev[:, 0])
    orientation[gy, gx, 0] = np.cos(2 * angle)
    orientation[gy, gx, 1] = np.sin(2 * angle)
    return heat, orientation, offset


def decode(heat: np.ndarray, orientation: np.ndarray, offset: np.ndarray,
           size: tuple[int, int]) -> np.ndarray:
    """Chain unique subpixel centres guided by the unoriented local tangent."""
    cy, cx = np.nonzero(heat > 0.5)
    if len(cx) < 2:
        return np.zeros((0, 2), np.int32)
    grid = np.column_stack((cx, cy)).astype(np.float32)
    points = grid + offset[cy, cx]
    angles = np.arctan2(orientation[cy, cx, 1], orientation[cy, cx, 0]) / 2
    tangent = np.column_stack((np.cos(angles), np.sin(angles)))
    # Several neighbouring cells can encode the same nearest sampled point.
    _, unique = np.unique(np.round(points * 4).astype(np.int32), axis=0, return_index=True)
    points, tangent = points[unique], tangent[unique]
    if len(points) < 2:
        return np.zeros((0, 2), np.int32)
    axis = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)[2][0]
    start = int(np.argmin(points @ axis))
    unused = set(range(len(points)))
    unused.remove(start)
    chain = [start]
    direction = axis.copy()
    while unused:
        current = chain[-1]
        cand = np.fromiter(sorted(unused), dtype=np.int32)
        vec = points[cand] - points[current]
        dist = np.linalg.norm(vec, axis=1)
        align = (vec @ direction) / np.maximum(dist, 1e-6)
        local = np.where((align > 0.15) & (dist < 5))[0]
        if not len(local):
            break
        choice = int(cand[local[np.argmin(dist[local] * (1.2 - 0.2 * align[local]))]])
        step = points[choice] - points[current]
        direction = step / max(1e-6, np.linalg.norm(step))
        if np.dot(direction, tangent[choice]) < 0:
            tangent[choice] *= -1
        direction = (direction + tangent[choice]) / max(1e-6, np.linalg.norm(direction + tangent[choice]))
        chain.append(choice)
        unused.remove(choice)
    full = points[chain] * np.array([1280 / size[1] * 4, 720 / size[0] * 4])
    return np.round(full).astype(np.int32)


def render(polys: list[np.ndarray], thickness: int = 2) -> np.ndarray:
    mask = np.zeros((720, 1280), np.uint8)
    lines = [p.astype(np.int32) for p in polys if len(p) >= 2]
    if lines:
        cv2.polylines(mask, lines, False, 1, thickness, cv2.LINE_8)
    return mask


def counts(pred: np.ndarray, gt: np.ndarray) -> list[int]:
    return [int(np.count_nonzero(pred & gt)), int(np.count_nonzero(pred | gt))]


def evaluate(row: dict) -> dict:
    root = Path(row["data_root"])
    data = json.loads((root / row["json_relpath"]).read_text())
    objects = (data.get("frames") or [{}])[0].get("objects", [])
    raw, attrs = [], {"direction": Counter(), "style": Counter(), "double_category": Counter()}
    for obj in objects:
        cat = str(obj.get("category", ""))
        if not cat.startswith("lane/") or not obj.get("poly2d"):
            continue
        poly, _ = _flatten_lane_poly(obj["poly2d"])
        if len(poly) < 2:
            continue
        raw.append(poly)
        a = obj.get("attributes") or {}
        attrs["direction"][str(a.get("laneDirection", a.get("direction", "missing")))] += 1
        attrs["style"][str(a.get("laneStyle", a.get("style", "missing")))] += 1
        if "double" in cat.lower():
            attrs["double_category"][cat] += 1
    packed = cv2.imread(str(root / row["mask_relpath"]), cv2.IMREAD_UNCHANGED)
    if packed is None or packed.shape != (720, 1280):
        raise ValueError(f"Invalid packed mask: {row['sample_id']}")
    official = ((packed >> 2) & 1).astype(np.uint8)
    ceiling = render(raw)
    official8 = cv2.dilate(official, KERNEL)
    ceiling8 = cv2.dilate(ceiling, KERNEL)
    metrics = {"ceiling/2": counts(ceiling, official), "ceiling/8": counts(ceiling8, official8)}
    lanes = [dense(p) for p in raw]
    merged_counts, inst_counts, lengths, dropped = {}, {}, {}, {}
    for threshold in THRESHOLDS:
        instances, pairs = merge_lanes(lanes, threshold)
        merged_counts[str(threshold)] = pairs
        kept = [p for p in instances if arc_length(p) >= 12]
        dropped[str(threshold)] = len(instances) - len(kept)
        inst_counts[str(threshold)] = len(kept)
        lengths[str(threshold)] = [round(arc_length(p), 2) for p in kept]
        for size in SIZES:
            decoded = []
            for points in kept:
                heat, orientation, offset = encode(points, size)
                chain = decode(heat, orientation, offset, size)
                if len(chain) >= 2:
                    decoded.append(chain)
            pred = render(decoded)
            key = f"{threshold}/{size[0]}x{size[1]}"
            metrics[key + "/2"] = counts(pred, official)
            metrics[key + "/8"] = counts(cv2.dilate(pred, KERNEL), official8)
    return {"metrics": metrics, "pairs": merged_counts, "instances": inst_counts,
            "lengths": lengths, "dropped": dropped, "attributes": {k: dict(v) for k, v in attrs.items()}}


def summary(values: list[float]) -> dict:
    return {"mean": round(statistics.mean(values), 3), "median": round(statistics.median(values), 3),
            "max": round(max(values), 3), "count": len(values)} if values else {"count": 0}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/topokernel/T0")
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error("--workers must be between 1 and 8")
    manifest = ROOT / "manifests/bdd100k_100k_manifest.csv"
    lock = json.loads((ROOT / "manifests/bdd100k_100k.lock.json").read_text())
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if digest != lock["manifest_sha256"] or lock["lane_thickness_px"] != 2:
        raise ValueError("Manifest hash or lane thickness differs from locked 2px dataset")
    with manifest.open(newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["split"] == "val"]
    if args.n > len(rows) or args.n < 1:
        parser.error(f"--n must be between 1 and {len(rows)}")
    rng = np.random.default_rng(0)
    selected = [rows[int(i)] | {"data_root": str(ROOT / "data")}
                for i in rng.choice(len(rows), args.n, replace=False)]
    totals = Counter()
    instance_counts = {str(t): [] for t in THRESHOLDS}
    lengths = {str(t): [] for t in THRESHOLDS}
    pairs, dropped = Counter(), Counter()
    attrs = {"direction": Counter(), "style": Counter(), "double_category": Counter()}
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, result in enumerate(pool.imap(evaluate, selected, chunksize=2), 1):
            for key, (inter, union) in result["metrics"].items():
                totals[key + "/intersection"] += inter
                totals[key + "/union"] += union
            for t in instance_counts:
                instance_counts[t].append(result["instances"][t])
                lengths[t].extend(result["lengths"][t])
                pairs[t] += result["pairs"][t]
                dropped[t] += result["dropped"][t]
            for name, values in result["attributes"].items():
                attrs[name].update(values)
            if i % 100 == 0 or i == len(selected):
                print(f"T0 {i}/{len(selected)}", flush=True)
    def iou(key: str) -> float:
        union = totals[key + "/union"]
        return totals[key + "/intersection"] / union if union else 1.0

    results = {"seed": 0, "sample_count": len(selected), "val_count": len(rows),
               "manifest_sha256": digest, "selection": "numpy.default_rng(0).choice(val rows, replace=False)",
               "thresholds_px": list(THRESHOLDS), "metrics": {}, "attributes": {k: dict(v) for k, v in attrs.items()},
               "pairs_merged": dict(pairs), "short_instances_dropped": dict(dropped),
               "instances_per_image": {t: summary(v) | {"over_16_fraction": round(sum(x > 16 for x in v) / len(v), 4)}
                                       for t, v in instance_counts.items()},
               "lane_length_px": {t: summary(v) | {"p10": round(float(np.percentile(v, 10)), 2),
                                                     "p90": round(float(np.percentile(v, 90)), 2)}
                                  for t, v in lengths.items()}}
    table = []
    for t in THRESHOLDS:
        for size in SIZES:
            key = f"{t}/{size[0]}x{size[1]}"
            row = {"threshold_px": t, "input": f"{size[0]}x{size[1]}"}
            for width in (2, 8):
                base = iou(f"ceiling/{width}")
                oracle = iou(f"{key}/{width}")
                row[f"oracle_{width}px"] = round(oracle, 5)
                row[f"ceiling_{width}px"] = round(base, 5)
                row[f"ratio_{width}px"] = round(oracle / base, 5) if base else None
            row["gate_pass"] = row["ratio_2px"] is not None and row["ratio_2px"] >= 0.95
            table.append(row)
    results["metrics"] = table
    results["pixel_counts"] = dict(totals)
    text = ["# TopoKernel T0: BDD100K lane instances", "",
            f"Locked manifest SHA256: `{digest}`; {len(selected)} random `split==val` images (seed 0).",
            "Official target: packed PNG `(packed >> 2) & 1` at 1280x720. Raw ceiling: imported BDD L/C flattening and OpenCV 2px LINE_8 rendering. 8px proxy: 7x7 dilation of each 2px mask. IoUs are pooled pixel intersections/unions across images; empty images contribute zero pixels.", "",
            "Each flattened polyline is sampled at <=1px intervals; disjoint reciprocal near-parallel pairs (>=80% mutual coverage, |cos tangent|>=0.9) are greedily paired by mean distance and replaced by their midpoint. Short (<12px) merged instances are omitted from targets but retained in raw ceiling and official pixel IoU. Per-instance stride-4 targets contain `exp(-d^2/2)`, `(cos 2theta, sin 2theta)` and nearest-point `(dx,dy)` in cells, within 2 cells. Decode uses only heat>0.5 cells, offsets and orientation-guided nearest-forward chaining, then OpenCV 2px rendering. No top-16 truncation in oracle; >16 is reported separately.", "",
            "| Merge thr | Input | Oracle 2px | Ceiling 2px | Ratio | Oracle 8px | Ceiling 8px | Ratio | Gate 2px |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in table:
        text.append(f"| {r['threshold_px']} | {r['input']} | {r['oracle_2px']:.5f} | {r['ceiling_2px']:.5f} | {r['ratio_2px']:.5f} | {r['oracle_8px']:.5f} | {r['ceiling_8px']:.5f} | {r['ratio_8px']:.5f} | {'PASS' if r['gate_pass'] else 'FAIL'} |")
    text += ["", "Gate: oracle 2px IoU >= 95% of polyline ceiling 2px IoU for each grid/threshold.", "",
             "| Merge thr | Pairs merged | Short dropped | Instances/image mean | Median | Max | >16 fraction | Length px mean | Median | P10 | P90 | Max |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for t in instance_counts:
        a, b = results["instances_per_image"][t], results["lane_length_px"][t]
        text.append(f"| {t} | {pairs[t]} | {dropped[t]} | {a['mean']:.2f} | {a['median']:.1f} | {a['max']:.0f} | {a['over_16_fraction']:.4f} | {b['mean']:.1f} | {b['median']:.1f} | {b['p10']:.1f} | {b['p90']:.1f} | {b['max']:.1f} |")
    for name, values in attrs.items():
        text += ["", f"{name} counts: " + ", ".join(f"`{k}`={v}" for k, v in sorted(values.items()))]
    report = "\n".join(text) + "\n"
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (args.out / "report.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
