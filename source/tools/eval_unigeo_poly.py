"""Evaluate UniGeoNet / UniGeoNet + Dual on CULane (val/test + 9 splits) and TuSimple without test leakage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader, Dataset

from core.config import load_config
from models.heads.sublane_head import sublane_peaks
from models.meta_arch import build_model
from tools.seg_strong_decode import seg_prob_to_polys_strong


def _read_culane_lines(txt_path: Path) -> list[np.ndarray]:
    if not txt_path.is_file():
        return []
    polys = []
    for line in txt_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 4:
            continue
        coords = np.array([float(v) for v in parts], dtype=np.float64).reshape(-1, 2)
        if len(coords) >= 2:
            polys.append(coords)
    return polys


def _draw_lane_mask(poly: np.ndarray, h: int, w: int, width: int = 30) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = np.round(poly).astype(np.int32).reshape(-1, 1, 2)
    if len(pts) >= 2:
        cv2.polylines(mask, [pts], isClosed=False, color=1, thickness=width)
    return mask > 0


def _poly_bbox_mask(poly: np.ndarray, h: int, w: int, width: int = 30) -> tuple[int, int, int, int, np.ndarray, int]:
    """Rasterise polyline strictly inside its padded bounding box -> (y0, y1, x0, x1, uint8_crop, area)."""
    pts = np.round(poly).astype(np.int32)
    if len(pts) < 2:
        return 0, 0, 0, 0, np.zeros((0, 0), dtype=np.uint8), 0
    pad = width // 2 + 2
    x0 = max(0, int(pts[:, 0].min()) - pad)
    x1 = min(w, int(pts[:, 0].max()) + pad + 1)
    y0 = max(0, int(pts[:, 1].min()) - pad)
    y1 = min(h, int(pts[:, 1].max()) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return 0, 0, 0, 0, np.zeros((0, 0), dtype=np.uint8), 0
    crop = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    shifted = (pts - np.array([x0, y0], dtype=np.int32)).reshape(-1, 1, 2)
    cv2.polylines(crop, [shifted], isClosed=False, color=1, thickness=width)
    area = int(cv2.countNonZero(crop))
    return y0, y1, x0, x1, crop, area


def _match_culane(
    pred_polys: list[np.ndarray],
    gt_polys: list[np.ndarray],
    h: int,
    w: int,
    iou_thr: float = 0.5,
) -> tuple[int, int, int]:
    if not gt_polys and not pred_polys:
        return 0, 0, 0
    if not gt_polys:
        return 0, len(pred_polys), 0
    if not pred_polys:
        return 0, 0, len(gt_polys)

    p_boxes = [_poly_bbox_mask(p, h, w) for p in pred_polys]
    g_boxes = [_poly_bbox_mask(g, h, w) for g in gt_polys]
    iou_mat = np.zeros((len(p_boxes), len(g_boxes)), dtype=np.float64)
    for i, (py0, py1, px0, px1, pm, pa) in enumerate(p_boxes):
        if pa == 0:
            continue
        for j, (gy0, gy1, gx0, gx1, gm, ga) in enumerate(g_boxes):
            if ga == 0:
                continue
            iy0, iy1 = max(py0, gy0), min(py1, gy1)
            ix0, ix1 = max(px0, gx0), min(px1, gx1)
            if iy1 <= iy0 or ix1 <= ix0:
                continue
            sub_p = pm[iy0 - py0 : iy1 - py0, ix0 - px0 : ix1 - px0]
            sub_g = gm[iy0 - gy0 : iy1 - gy0, ix0 - gx0 : ix1 - gx0]
            inter = int(cv2.countNonZero(cv2.bitwise_and(sub_p, sub_g)))
            if inter > 0:
                iou_mat[i, j] = inter / float(pa + ga - inter)

    r_ind, c_ind = linear_sum_assignment(-iou_mat)
    tp = int(sum(1 for r, c in zip(r_ind, c_ind) if iou_mat[r, c] >= iou_thr))
    fp = len(pred_polys) - tp
    fn = len(gt_polys) - tp
    return tp, fp, fn


def _fit_quadratic_spline(tr: np.ndarray) -> np.ndarray:
    """Smooth polyline x(y) with weighted quadratic fit while preserving y span."""
    if len(tr) < 6 or float(tr[:, 1].max() - tr[:, 1].min()) < 20.0:
        return tr
    order = np.argsort(tr[:, 1])[::-1]
    pts = tr[order]
    ys, xs = pts[:, 1], pts[:, 0]
    y_norm = (ys - ys.mean()) / max(1.0, ys.std())
    try:
        coeff = np.polyfit(y_norm, xs, deg=2)
    except np.linalg.LinAlgError:
        return tr
    x_hat = np.polyval(coeff, y_norm)
    # Only replace when residual is small so curved/kinked lanes aren't distorted
    if float(np.median(np.abs(x_hat - xs))) > 6.0:
        return tr
    ys_grid = np.linspace(ys[0], ys[-1], num=max(len(pts), 12))
    yg_norm = (ys_grid - ys.mean()) / max(1.0, ys.std())
    xg_hat = np.clip(np.polyval(coeff, yg_norm), 0.0, 639.0)
    return np.stack([xg_hat, ys_grid], axis=1)


def _sample_peak_embeds(embed: torch.Tensor | None, centres: torch.Tensor, h: int = 384, w: int = 640) -> np.ndarray | None:
    if embed is None or centres.numel() == 0:
        return None
    gx = centres[:, 0] / float(w) * 2.0 - 1.0
    gy = centres[:, 1] / float(h) * 2.0 - 1.0
    grid = torch.stack([gx, gy], dim=-1).view(1, -1, 1, 2)
    samp = F.grid_sample(embed.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)
    vecs = F.normalize(samp[0, :, :, 0].t(), dim=1, eps=1e-6)
    return vecs.cpu().numpy()


def trace_spatial_directional(
    heat: torch.Tensor,
    offset: torch.Tensor,
    direction: torch.Tensor,
    embed: torch.Tensor | None = None,
    stride: int = 2,
    thr: float = 0.4,
    max_dy: float = 28.0,
    max_perp: float = 10.0,
    min_points: int = 6,
    min_yspan: float = 45.0,
    embed_weight: float = 0.0,
    spline_fit: bool = False,
) -> list[np.ndarray]:
    """Bottom-up spatial + tangent-directional (+ optional embedding) lane tracker."""
    _, centres, tangents, _ = sublane_peaks(
        heat, offset, direction, stride=stride, thr=thr, nms="normal"
    )
    if centres.numel() == 0:
        return []
    embs_np = _sample_peak_embeds(embed, centres) if (embed is not None and embed_weight > 0.0) else None

    pts = centres.cpu().numpy()
    tans = tangents.cpu().numpy()
    flip = tans[:, 1] > 0
    tans[flip] *= -1.0

    order = np.argsort(pts[:, 1])[::-1]
    pts = pts[order]
    tans = tans[order]
    if embs_np is not None:
        embs_np = embs_np[order]

    tracks_pts: list[list[np.ndarray]] = []
    tracks_tan: list[np.ndarray] = []
    tracks_emb: list[np.ndarray] = []

    for idx, (p, t) in enumerate(zip(pts, tans)):
        e = embs_np[idx] if embs_np is not None else None
        best_ti = -1
        best_cost = 1e9
        for ti in range(len(tracks_pts)):
            head = tracks_pts[ti][-1]
            ht = tracks_tan[ti]
            dy = head[1] - p[1]
            if dy < 0 or dy > max_dy:
                continue
            dx = p[0] - head[0]
            dist = float(np.hypot(dx, dy))
            if dist > max_dy * 1.6:
                continue
            vec = p - head
            perp = abs(vec[0] * (-ht[1]) + vec[1] * ht[0])
            if perp > max_perp:
                continue
            if abs(float(np.dot(t, ht))) < 0.65:
                continue
            cost = perp + 0.35 * dist
            if e is not None:
                cos_e = float(np.dot(e, tracks_emb[ti]))
                cost += embed_weight * (1.0 - cos_e)
            if cost < best_cost:
                best_cost = cost
                best_ti = ti

        if best_ti >= 0:
            tracks_pts[best_ti].append(p)
            new_t = 0.7 * tracks_tan[best_ti] + 0.3 * t
            nrm = np.linalg.norm(new_t)
            if nrm > 1e-6:
                tracks_tan[best_ti] = new_t / nrm
            if e is not None:
                ne = 0.8 * tracks_emb[best_ti] + 0.2 * e
                enrm = np.linalg.norm(ne)
                if enrm > 1e-6:
                    tracks_emb[best_ti] = ne / enrm
        else:
            tracks_pts.append([p])
            tracks_tan.append(t.copy())
            if e is not None:
                tracks_emb.append(e.copy())

    # Collect raw tracks (>= 3 points) with mean embeddings
    raw_tracks: list[np.ndarray] = []
    raw_embs: list[np.ndarray | None] = []
    for ti, tr in enumerate(tracks_pts):
        if len(tr) >= 3:
            raw_tracks.append(np.stack(tr, axis=0))
            raw_embs.append(tracks_emb[ti] if embs_np is not None else None)

    sort_idx = sorted(range(len(raw_tracks)), key=lambda i: float(raw_tracks[i][0, 1]), reverse=True)
    raw_tracks = [raw_tracks[i] for i in sort_idx]
    raw_embs = [raw_embs[i] for i in sort_idx]

    merged: list[np.ndarray] = []
    used = [False] * len(raw_tracks)
    for i in range(len(raw_tracks)):
        if used[i]:
            continue
        cur = raw_tracks[i]
        cur_e = raw_embs[i]
        used[i] = True
        changed = True
        while changed:
            changed = False
            c_top = cur[-1]
            c_vec = cur[-1] - cur[max(0, len(cur) - 5)]
            c_nrm = np.linalg.norm(c_vec)
            c_dir = c_vec / c_nrm if c_nrm > 1e-6 else np.array([0.0, -1.0])
            best_j, best_score = -1, 1e9
            for j in range(len(raw_tracks)):
                if used[j]:
                    continue
                nxt = raw_tracks[j]
                dy = c_top[1] - nxt[0, 1]
                if -8.0 <= dy <= 110.0:
                    vec = nxt[0] - c_top
                    dist = float(np.linalg.norm(vec))
                    perp = abs(vec[0] * (-c_dir[1]) + vec[1] * c_dir[0])
                    n_vec = nxt[min(4, len(nxt) - 1)] - nxt[0]
                    n_nrm = np.linalg.norm(n_vec)
                    n_dir = n_vec / n_nrm if n_nrm > 1e-6 else c_dir
                    ang_cos = float(np.dot(c_dir, n_dir))
                    if dist <= 125.0 and perp <= 14.0 and ang_cos >= 0.80:
                        score = dist
                        if cur_e is not None and raw_embs[j] is not None:
                            score += embed_weight * 8.0 * (1.0 - float(np.dot(cur_e, raw_embs[j])))
                        if score < best_score:
                            best_score = score
                            best_j = j
            if best_j >= 0:
                cur = np.concatenate([cur, raw_tracks[best_j]], axis=0)
                if cur_e is not None and raw_embs[best_j] is not None:
                    ne = 0.5 * cur_e + 0.5 * raw_embs[best_j]
                    enrm = np.linalg.norm(ne)
                    if enrm > 1e-6:
                        cur_e = ne / enrm
                used[best_j] = True
                changed = True
        merged.append(cur)

    cands = [
        tr for tr in merged
        if len(tr) >= min_points and float(tr[:, 1].max() - tr[:, 1].min()) >= min_yspan
    ]
    cands.sort(key=lambda a: float(a[:, 1].max() - a[:, 1].min()), reverse=True)
    kept: list[np.ndarray] = []
    kept_masks: list[np.ndarray] = []
    for tr in cands:
        m = _draw_lane_mask(tr, 384, 640, width=16)
        dup = False
        for km in kept_masks:
            inter = np.logical_and(m, km).sum()
            if inter == 0:
                continue
            union = np.logical_or(m, km).sum()
            if union > 0 and (inter / union) > 0.35:
                dup = True
                break
        if not dup:
            kept.append(_fit_quadratic_spline(tr) if spline_fit else tr)
            kept_masks.append(m)
    return kept


def _preprocess_tensor(
    arr: np.ndarray,
    aspect_mode: str,
    crop_top: int,
    dst_h: int = 384,
    dst_w: int = 640,
) -> tuple[torch.Tensor, tuple[float, float, float, float, int, int]]:
    """Preprocess HWC float [0,1] numpy image -> (3, 384, 640) tensor + unmap params.

    Returns (tensor, (scale_x, scale_y, left, top, ori_w, ori_h)), where unmap is:
      x_ori = (x - left) / scale_x
      y_ori = (y - top) / scale_y + ctop_used
    Actually encoded as (scale_x, scale_y, left, top_minus_ctop_scaled, ori_w, ori_h) -> store exact tuple:
      (inv_sx, inv_sy, left, top, ctop, ori_w, ori_h) via x_ori=(x-left)*inv_sx, y_ori=(y-top)*inv_sy+ctop.
    """
    ori_h, ori_w = arr.shape[:2]
    if aspect_mode == "crop_letterbox":
        ctop = min(int(crop_top), max(0, ori_h - 10))
        sub = arr[ctop:]
        ch_h = ori_h - ctop
        scale = min(float(dst_w) / float(ori_w), float(dst_h) / float(ch_h))
        nw = max(1, int(round(ori_w * scale)))
        nh = max(1, int(round(ch_h * scale)))
        left = (dst_w - nw) // 2
        right = dst_w - nw - left
        top = (dst_h - nh) // 2
        bottom = dst_h - nh - top
        t = torch.from_numpy(sub).permute(2, 0, 1).unsqueeze(0)
        t = F.interpolate(t, size=(nh, nw), mode="bilinear", align_corners=False)
        t = F.pad(t, (left, right, top, bottom), value=0.447).squeeze(0)
        inv_s = 1.0 / scale
        return t, (inv_s, inv_s, float(left), float(top), float(ctop), ori_w, ori_h)

    # Default "stretch" (letterbox 16:9 -> 640x360 + 12px pad top/bottom)
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    t = F.interpolate(t, size=(360, dst_w), mode="bilinear", align_corners=False)
    t = F.pad(t, (0, 0, 12, 12), value=0.447).squeeze(0)
    return t, (float(ori_w) / float(dst_w), float(ori_h) / 360.0, 0.0, 12.0, 0.0, ori_w, ori_h)


def _unmap_polys(polys: list[np.ndarray], meta: tuple[float, ...]) -> list[np.ndarray]:
    inv_sx, inv_sy, left, top, ctop = meta[:5]
    mapped = []
    for p in polys:
        q = p.copy()
        q[:, 0] = (q[:, 0] - left) * inv_sx
        q[:, 1] = (q[:, 1] - top) * inv_sy + ctop
        mapped.append(q)
    return mapped


class _ImageEvalDataset(Dataset):
    def __init__(self, items: list[tuple[str, Path]], aspect_mode: str, crop_top: int) -> None:
        self.items = items
        self.aspect_mode = aspect_mode
        self.crop_top = crop_top

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        rel_c, img_p = self.items[idx]
        with Image.open(img_p) as im:
            im = im.convert("RGB")
            arr = np.asarray(im, dtype=np.float32) / 255.0
        t, meta = _preprocess_tensor(arr, self.aspect_mode, self.crop_top)
        return t, rel_c, torch.tensor(meta, dtype=torch.float64)


def _culane_categories(root: Path) -> dict[str, set[str]]:
    split_dir = root / "list" / "test_split"
    cats: dict[str, set[str]] = {}
    if not split_dir.is_dir():
        return cats
    for p in sorted(split_dir.glob("test*.txt")):
        name = p.stem
        rels = {ln.strip().lstrip("/") for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()}
        cats[name] = rels
    return cats


def _select_heat(lane_out: dict[str, torch.Tensor], heat_key: str) -> torch.Tensor:
    if heat_key in lane_out:
        lg = lane_out[heat_key].float()
        return F.softmax(lg, dim=1)[:, 1:2] if lg.shape[1] == 2 else lg[:, :1].sigmoid()
    if "heat_logits" in lane_out:
        return lane_out["heat_logits"].float()[:, :1].sigmoid()
    if "logits" in lane_out:
        lg = lane_out["logits"].float()
        return F.softmax(lg, dim=1)[:, 1:2] if lg.shape[1] == 2 else lg[:, :1].sigmoid()
    raise KeyError(f"Requested heat key '{heat_key}' not in lane outputs: {list(lane_out.keys())}")


def _decode_seg_polys(prob: torch.Tensor, embed: torch.Tensor | None, thr: float, args) -> list[np.ndarray]:
    if getattr(args, "seg_decode", "cc") == "strong":
        return seg_prob_to_polys_strong(
            prob,
            embed=embed,
            thr=thr,
            embed_weight=args.embed_weight if args.use_embed else 0.0,
            spline_fit=args.spline_fit,
        )
    return seg_prob_to_polys(prob, thr=thr)


def seg_prob_to_polys(
    prob_1hw: torch.Tensor,
    thr: float = 0.5,
    min_area: int = 45,
    min_yspan: float = 18.0,
    y_step: int = 4,
) -> list[np.ndarray]:
    """Convert predicted foreground probability map (1, H, W) to polylines cleanly."""
    p = prob_1hw[0].detach().float().cpu().numpy().copy()
    p[:12, :] = 0.0
    p[-12:, :] = 0.0
    mask = (p >= float(thr)).astype(np.uint8)
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    polys: list[np.ndarray] = []
    h = p.shape[0]
    for cid in range(1, n_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x0 = int(stats[cid, cv2.CC_STAT_LEFT])
        y0 = int(stats[cid, cv2.CC_STAT_TOP])
        w0 = int(stats[cid, cv2.CC_STAT_WIDTH])
        h0 = int(stats[cid, cv2.CC_STAT_HEIGHT])
        if h0 < min_yspan:
            continue
        comp = labels[y0 : y0 + h0, x0 : x0 + w0] == cid
        pts = []
        for ry in range(0, h0, y_step):
            xs = np.flatnonzero(comp[ry])
            if len(xs) > 0:
                pts.append([float(x0 + xs.mean()), float(y0 + ry)])
        if len(pts) >= 4:
            arr = np.asarray(pts, dtype=np.float64)
            if float(arr[:, 1].max() - arr[:, 1].min()) >= min_yspan and y0 + h0 <= h:
                polys.append(arr)
    return polys


def _prf(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-8, prec + rec)
    return {"TP": tp, "FP": fp, "FN": fn, "P": round(prec, 5), "R": round(rec, 5), "F1": round(f1, 5)}


def eval_culane(model, args) -> dict:
    root = Path(args.culane_root)
    list_name = "val_gt.txt" if args.split == "val" else "test.txt"
    raw_lines = (root / "list" / list_name).read_text(encoding="utf-8").splitlines()
    if args.max_samples > 0:
        step = max(1, len(raw_lines) // args.max_samples)
        raw_lines = raw_lines[::step][: args.max_samples]

    items: list[tuple[str, Path]] = []
    for ln in raw_lines:
        parts = ln.strip().split()
        if not parts:
            continue
        rel_c = parts[0].lstrip("/")
        img_p = root / rel_c
        if img_p.is_file():
            items.append((rel_c, img_p))

    cats = _culane_categories(root) if args.split == "test" else {}
    thrs = [float(x) for x in args.thrs.split(",")] if args.thrs else [float(args.thr)]
    stats = {thr: {"all": [0, 0, 0], **{k: [0, 0, 0] for k in cats}} for thr in thrs}

    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)

    ds = _ImageEvalDataset(items, args.aspect_mode, args.crop_top)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    processed = 0
    for imgs, rels, metas in loader:
        imgs = (imgs.cuda(non_blocking=True) - mean) / std
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(imgs)
        lane_out = out["lane"]
        is_seg = "offset" not in lane_out
        hk = args.heat_key if args.heat_key in lane_out else ("seg_logits" if is_seg else args.heat_key)
        heats = _select_heat(lane_out, hk)
        offsets = lane_out.get("offset")
        dirs = lane_out.get("direction")
        embs = lane_out.get("embed") if args.use_embed else None

        bsz = imgs.shape[0]
        for bi in range(bsz):
            rel_c = rels[bi]
            meta = tuple(float(v) for v in metas[bi].tolist())
            ori_w, ori_h = int(meta[5]), int(meta[6])
            gt = _read_culane_lines((root / rel_c).with_suffix(".lines.txt"))
            h_i = heats[bi : bi + 1]
            o_i = offsets[bi : bi + 1] if offsets is not None else None
            d_i = dirs[bi : bi + 1] if dirs is not None else None
            e_i = embs[bi : bi + 1] if embs is not None else None

            for thr in thrs:
                if is_seg:
                    polys = _decode_seg_polys(h_i[0], e_i, thr, args)
                else:
                    polys = trace_spatial_directional(
                        h_i, o_i, d_i, embed=e_i, stride=2, thr=thr,
                        embed_weight=args.embed_weight if args.use_embed else 0.0,
                        spline_fit=args.spline_fit,
                    )
                mapped = _unmap_polys(polys, meta)
                tp, fp, fn = _match_culane(mapped, gt, ori_h, ori_w)
                stats[thr]["all"][0] += tp
                stats[thr]["all"][1] += fp
                stats[thr]["all"][2] += fn
                for k, rel_set in cats.items():
                    if rel_c in rel_set:
                        stats[thr][k][0] += tp
                        stats[thr][k][1] += fp
                        stats[thr][k][2] += fn

        processed += bsz
        if processed % 4000 < bsz:
            cur = _prf(*stats[thrs[0]]["all"])
            print(f"[CULane {args.split}] {processed}/{len(items)} thr={thrs[0]} F1={cur['F1']:.4f}", flush=True)

    summary = {"dataset": f"culane_{args.split}", "num_images": len(items), "aspect_mode": args.aspect_mode, "heat_key": args.heat_key, "results": {}}
    best_thr, best_f1 = thrs[0], -1.0
    for thr in thrs:
        all_m = _prf(*stats[thr]["all"])
        cat_m = {k: _prf(*stats[thr][k]) for k in cats}
        summary["results"][str(thr)] = {"all": all_m, "categories": cat_m}
        print(
            f"CULane[{args.split}] ({len(items)} imgs, thr={thr}, mode={args.aspect_mode}, heat={args.heat_key}, embed={args.use_embed}, spline={args.spline_fit}) "
            f"-> P={all_m['P']:.4f}, R={all_m['R']:.4f}, F1={all_m['F1']:.4f} (TP={all_m['TP']}, FP={all_m['FP']}, FN={all_m['FN']})"
        )
        for k, cm in cat_m.items():
            print(f"  {k}: F1={cm['F1']:.4f} (P={cm['P']:.4f}, R={cm['R']:.4f}, FP={cm['FP']}, FN={cm['FN']})")
        if all_m["F1"] > best_f1:
            best_f1 = float(all_m["F1"])
            best_thr = thr
    summary["best_thr"] = best_thr
    summary["best_f1"] = round(best_f1, 5)
    return summary


def eval_tusimple(model, args) -> dict:
    root = Path(args.tusimple_root)
    rows = [json.loads(ln) for ln in (root / "test_label.json").read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.max_samples > 0:
        step = max(1, len(rows) // args.max_samples)
        rows = rows[::step][: args.max_samples]

    valid_rows = []
    items: list[tuple[str, Path]] = []
    for idx, row in enumerate(rows):
        img_p = root / "test_set" / row["raw_file"]
        if img_p.is_file():
            items.append((str(idx), img_p))
            valid_rows.append(row)

    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
    ds = _ImageEvalDataset(items, args.aspect_mode, args.crop_top)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    clip_accs, clip_f1s = [], []
    tot_matched_pts = tot_gt_pts = 0
    tot_tp_lanes = tot_fp_lanes = tot_fn_lanes = 0
    thr = float(args.thr)

    for imgs, idx_strs, metas in loader:
        imgs = (imgs.cuda(non_blocking=True) - mean) / std
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(imgs)
        lane_out = out["lane"]
        is_seg = "offset" not in lane_out
        hk = args.heat_key if args.heat_key in lane_out else ("seg_logits" if is_seg else args.heat_key)
        heats = _select_heat(lane_out, hk)
        offsets = lane_out.get("offset")
        dirs = lane_out.get("direction")
        embs = lane_out.get("embed") if args.use_embed else None

        for bi in range(imgs.shape[0]):
            row = valid_rows[int(idx_strs[bi])]
            meta = tuple(float(v) for v in metas[bi].tolist())
            if is_seg:
                polys = _decode_seg_polys(heats[bi], (embs[bi : bi + 1] if embs is not None else None), thr, args)
            else:
                polys = trace_spatial_directional(
                    heats[bi : bi + 1], offsets[bi : bi + 1], dirs[bi : bi + 1],
                    embed=(embs[bi : bi + 1] if embs is not None else None),
                    stride=2, thr=thr,
                    embed_weight=args.embed_weight if args.use_embed else 0.0,
                    spline_fit=args.spline_fit,
                )
            mapped = _unmap_polys(polys, meta)
            h_samples = np.array(row["h_samples"], dtype=np.float64)

            pred_xs_list = []
            for mp in mapped:
                order = np.argsort(mp[:, 1])
                my, mx = mp[order, 1], mp[order, 0]
                px = np.full_like(h_samples, -2.0)
                in_rng = (h_samples >= my.min()) & (h_samples <= my.max())
                if in_rng.any():
                    px[in_rng] = np.interp(h_samples[in_rng], my, mx)
                pred_xs_list.append(px)

            gt_raw = [np.array(ln, dtype=np.float64) for ln in row["lanes"]]
            valid_gt = [g for g in gt_raw if (g >= 0).sum() >= 2]
            n_pt_tot = int(sum((g >= 0).sum() for g in valid_gt))
            matched_lanes = 0
            matched_pts = 0
            used_pred = set()
            for g in valid_gt:
                best_acc, best_pi = 0.0, -1
                g_mask = g >= 0
                for pi, px in enumerate(pred_xs_list):
                    if pi in used_pred:
                        continue
                    hit = (np.abs(px[g_mask] - g[g_mask]) < 20.0).sum()
                    acc_l = hit / max(1, int(g_mask.sum()))
                    if acc_l > best_acc:
                        best_acc, best_pi = acc_l, pi
                if best_pi >= 0 and best_acc >= 0.85:
                    matched_lanes += 1
                    used_pred.add(best_pi)
                if best_pi >= 0:
                    matched_pts += int(round(best_acc * int(g_mask.sum())))

            tot_matched_pts += matched_pts
            tot_gt_pts += n_pt_tot
            tp_l = matched_lanes
            fp_l = max(0, len(pred_xs_list) - tp_l)
            fn_l = max(0, len(valid_gt) - tp_l)
            tot_tp_lanes += tp_l
            tot_fp_lanes += fp_l
            tot_fn_lanes += fn_l
            clip_accs.append(matched_pts / max(1, n_pt_tot))
            p_l = tp_l / max(1, len(pred_xs_list)) if pred_xs_list else (1.0 if not valid_gt else 0.0)
            r_l = tp_l / max(1, len(valid_gt)) if valid_gt else 1.0
            clip_f1s.append(2 * p_l * r_l / max(1e-8, p_l + r_l))

    mean_clip_acc = float(np.mean(clip_accs))
    mean_clip_f1 = float(np.mean(clip_f1s))
    global_acc = tot_matched_pts / max(1, tot_gt_pts)
    fp_rate = tot_fp_lanes / max(1, tot_tp_lanes + tot_fp_lanes)
    fn_rate = tot_fn_lanes / max(1, tot_tp_lanes + tot_fn_lanes)
    global_f1 = 2 * tot_tp_lanes / max(1, 2 * tot_tp_lanes + tot_fp_lanes + tot_fn_lanes)
    print(
        f"TuSimple ({len(clip_accs)} imgs, thr={thr}, mode={args.aspect_mode}) -> "
        f"ClipAcc={mean_clip_acc:.4f}, GlobalAcc={global_acc:.4f}, "
        f"GlobalF1={global_f1:.4f}, ClipF1={mean_clip_f1:.4f}, FP={fp_rate:.4f}, FN={fn_rate:.4f}"
    )
    return {
        "dataset": "tusimple_test",
        "num_images": len(clip_accs),
        "thr": thr,
        "clip_acc": round(mean_clip_acc, 5),
        "global_acc": round(global_acc, 5),
        "global_f1": round(global_f1, 5),
        "clip_f1": round(mean_clip_f1, 5),
        "fp_rate": round(fp_rate, 5),
        "fn_rate": round(fn_rate, 5),
    }


def _read_curvelanes_lines(json_path: Path) -> list[np.ndarray]:
    if not json_path.is_file():
        return []
    data = json.loads(json_path.read_text(encoding="utf-8"))
    polys = []
    for ln in data.get("Lines") or []:
        if len(ln) < 2:
            continue
        pts = np.array([[float(p["x"]), float(p["y"])] for p in ln], dtype=np.float64)
        if len(pts) >= 2:
            polys.append(pts)
    return polys


def eval_curvelanes(model, args) -> dict:
    root = Path(args.curvelanes_root) / "full" / "Curvelanes" / "valid"
    raw_lines = [ln.strip() for ln in (root / "valid.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.max_samples > 0:
        step = max(1, len(raw_lines) // args.max_samples)
        raw_lines = raw_lines[::step][: args.max_samples]

    items: list[tuple[str, Path]] = []
    for rel in raw_lines:
        img_p = root / rel
        if img_p.is_file():
            items.append((rel, img_p))

    thr = float(args.thr)
    stat = [0, 0, 0]
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
    ds = _ImageEvalDataset(items, args.aspect_mode, args.crop_top)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    for imgs, rels, metas in loader:
        imgs = (imgs.cuda(non_blocking=True) - mean) / std
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(imgs)
        lane_out = out["lane"]
        is_seg = "offset" not in lane_out
        hk = args.heat_key if args.heat_key in lane_out else ("seg_logits" if is_seg else args.heat_key)
        heats = _select_heat(lane_out, hk)
        offsets = lane_out.get("offset")
        dirs = lane_out.get("direction")
        embs = lane_out.get("embed") if args.use_embed else None
        for bi in range(imgs.shape[0]):
            rel_c = rels[bi]
            meta = tuple(float(v) for v in metas[bi].tolist())
            ori_w, ori_h = int(meta[5]), int(meta[6])
            gt = _read_curvelanes_lines(root / "labels" / f"{Path(rel_c).stem}.lines.json")
            if is_seg:
                polys = _decode_seg_polys(heats[bi], (embs[bi : bi + 1] if embs is not None else None), thr, args)
            else:
                polys = trace_spatial_directional(
                    heats[bi : bi + 1], offsets[bi : bi + 1], dirs[bi : bi + 1],
                    embed=(embs[bi : bi + 1] if embs is not None else None),
                    stride=2, thr=thr,
                    embed_weight=args.embed_weight if args.use_embed else 0.0,
                    spline_fit=args.spline_fit,
                )
            mapped = _unmap_polys(polys, meta)
            tp, fp, fn = _match_culane(mapped, gt, ori_h, ori_w)
            stat[0] += tp
            stat[1] += fp
            stat[2] += fn

    res = _prf(*stat)
    print(f"CurveLanes[valid] ({len(items)} imgs, thr={thr}, mode={args.aspect_mode}, heat={args.heat_key}) -> P={res['P']:.4f}, R={res['R']:.4f}, F1={res['F1']:.4f}", flush=True)
    return {"dataset": "curvelanes_valid", "num_images": len(items), "thr": thr, **res}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--dataset", choices=["culane", "tusimple", "curvelanes", "both", "all"], default="culane")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--culane-root", default=str(Path(__file__).resolve().parents[2] / "data/culane"))
    parser.add_argument("--tusimple-root", default=str(Path(__file__).resolve().parents[2] / "data/tusimple/full/TUSimple"))
    parser.add_argument("--curvelanes-root", default=str(Path(__file__).resolve().parents[2] / "data/curvelanes"))
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--thr", type=float, default=0.4)
    parser.add_argument("--thrs", type=str, default="")
    parser.add_argument("--heat-key", type=str, default="heat_logits")
    parser.add_argument("--seg-decode", choices=["cc", "strong"], default="cc")
    parser.add_argument("--aspect-mode", choices=["stretch", "crop_letterbox"], default="stretch")
    parser.add_argument("--crop-top", type=int, default=130)
    parser.add_argument("--use-embed", action="store_true")
    parser.add_argument("--embed-weight", type=float, default=6.0)
    parser.add_argument("--spline-fit", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args()

    cfg = load_config(args.config)
    model = build_model(cfg.model).cuda().eval()
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state, strict=False)

    out_data: dict = {"ckpt": args.ckpt, "config": args.config}
    if args.dataset in ("culane", "both", "all"):
        out_data["culane"] = eval_culane(model, args)
    if args.dataset in ("tusimple", "both", "all"):
        out_data["tusimple"] = eval_tusimple(model, args)
    if args.dataset in ("curvelanes", "all"):
        out_data["curvelanes"] = eval_curvelanes(model, args)

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(out_data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
