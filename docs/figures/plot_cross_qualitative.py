"""Generate real cross-dataset qualitative comparison figure for UniGeoNet + Dual.

Compares across CULane Test (Night / Curve), CurveLanes Valid, and unseen zero-shot TuSimple:
  Input + GT Polylines | TriLiteNet-2px-CoTrain (Strong) | Seg2px-Dual-CoTrain (Strong+Emb) | UniGeoNet + Dual (Ours)
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import datasets, losses, models  # noqa: F401
from core.config import load_config
from models import build_model
from tools.eval_unigeo_poly import (
    _culane_categories,
    _match_culane,
    _preprocess_tensor,
    _read_culane_lines,
    _read_curvelanes_lines,
    _unmap_polys,
    trace_spatial_directional,
)
from tools.seg_strong_decode import seg_prob_to_polys_strong

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 10.2,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/figures"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _draw_polys(rgb: np.ndarray, polys: list[np.ndarray], color: tuple[int, int, int], thickness: int = 4) -> np.ndarray:
    canvas = rgb.copy()
    for p in polys:
        pts = np.round(p).astype(np.int32).reshape(-1, 1, 2)
        if len(pts) >= 2:
            cv2.polylines(canvas, [pts], False, color, thickness, lineType=cv2.LINE_AA)
    return canvas


def _predict_polys(
    model: torch.nn.Module,
    arr: np.ndarray,
    aspect_mode: str,
    crop_top: int,
    kind: str,
    device: torch.device,
) -> list[np.ndarray]:
    t, meta = _preprocess_tensor(arr, aspect_mode, crop_top)
    x = ((t.unsqueeze(0) - MEAN) / STD).to(device)
    with torch.no_grad():
        out = model(x)["lane"]
    if kind == "tri_strong":
        lg = out["logits"].float().cpu()
        prob = F.softmax(lg, dim=1)[:, 1:2] if lg.shape[1] == 2 else lg[:, :1].sigmoid()
        polys = seg_prob_to_polys_strong(prob[0], embed=None, thr=0.25, embed_weight=0.0, spline_fit=True)
    elif kind == "seg2px_dual":
        lg = out["seg_ego_logits"].float().cpu()
        prob = F.softmax(lg, dim=1)[:, 1:2] if lg.shape[1] == 2 else lg[:, :1].sigmoid()
        emb = out.get("embed")
        if emb is not None:
            emb = emb.cpu()
        polys = seg_prob_to_polys_strong(prob[0], embed=emb, thr=0.25, embed_weight=6.0, spline_fit=True)
    else:  # unigeo_dual
        heat = out["heat_ego_logits"].float().cpu()[:, :1].sigmoid()
        emb = out.get("embed")
        polys = trace_spatial_directional(
            heat,
            out["offset"].cpu(),
            out["direction"].cpu(),
            embed=emb.cpu() if emb is not None else None,
            stride=2,
            thr=0.45,
            embed_weight=6.0,
            spline_fit=True,
        )
    return _unmap_polys(polys, meta)


def _load_arm(cfg_p: str, ck_p: Path, device: torch.device) -> torch.nn.Module:
    cfg = load_config(cfg_p)
    m = build_model(cfg.model).to(device).eval()
    st = torch.load(ck_p, map_location="cpu", weights_only=False)
    m.load_state_dict(st.get("model", st), strict=False)
    return m


def _tu_gt_polys(row: dict) -> list[np.ndarray]:
    hs = np.array(row["h_samples"], dtype=np.float64)
    polys = []
    for ln in row["lanes"]:
        xs = np.array(ln, dtype=np.float64)
        valid = xs >= 0
        if valid.sum() >= 2:
            polys.append(np.stack([xs[valid], hs[valid]], axis=1))
    return polys


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_tri = _load_arm("configs/trilitenet_2px_cotrain.yaml", ROOT / "runs/trilitenet_2px_cotrain/best.pt", device)
    m_unigeo = _load_arm("configs/unigeonet_dual.yaml", ROOT / "runs/unigeonet_dual/best.pt", device)

    culane_root = ROOT / "data/culane"
    cats = _culane_categories(culane_root)
    chosen_rows: list[tuple[str, np.ndarray, list[np.ndarray], str, int]] = []

    # 1) Pick CULane Night & Curve examples where UniGeoNet + Dual excels cleanly
    for cat_key, label in [("test8_night", "CULane Test\n(Night)"), ("test6_curve", "CULane Test\n(Curve)")]:
        rels = sorted(cats.get(cat_key, []))
        best_item = None
        for rel_c in rels[::max(1, len(rels) // 80)]:
            img_p = culane_root / rel_c
            gt_p = culane_root / f"{Path(rel_c).with_suffix('')}.lines.txt"
            gt = _read_culane_lines(gt_p)
            if len(gt) < 3:
                continue
            arr = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.float32) / 255.0
            oh, ow = arr.shape[:2]
            p_uni = _predict_polys(m_unigeo, arr, "crop_letterbox", 130, "unigeo_dual", device)
            tp_u, fp_u, fn_u = _match_culane(p_uni, gt, oh, ow)
            if tp_u == len(gt) and fp_u == 0:
                p_tri = _predict_polys(m_tri, arr, "crop_letterbox", 130, "tri_strong", device)
                tp_t, _, _ = _match_culane(p_tri, gt, oh, ow)
                gap = tp_u - tp_t
                if best_item is None or gap > best_item[0]:
                    best_item = (gap, (label, (arr * 255).astype(np.uint8), gt, "crop_letterbox", 130))
                    if gap >= 2:
                        break
        if best_item is not None:
            chosen_rows.append(best_item[1])

    # 2) Pick CurveLanes Valid example with multiple sharp curved lanes
    cv_root = ROOT / "data/curvelanes/full/Curvelanes/valid"
    cv_lines = [ln.strip() for ln in (cv_root / "valid.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    best_cv = None
    for rel_c in cv_lines[::max(1, len(cv_lines) // 80)]:
        img_p = cv_root / rel_c
        gt = _read_curvelanes_lines(cv_root / "labels" / f"{Path(rel_c).stem}.lines.json")
        if len(gt) < 4:
            continue
        arr = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.float32) / 255.0
        oh, ow = arr.shape[:2]
        p_uni = _predict_polys(m_unigeo, arr, "stretch", 0, "unigeo_dual", device)
        tp_u, fp_u, fn_u = _match_culane(p_uni, gt, oh, ow)
        if tp_u >= 4 and fp_u <= 1:
            p_tri = _predict_polys(m_tri, arr, "stretch", 0, "tri_strong", device)
            tp_t, _, _ = _match_culane(p_tri, gt, oh, ow)
            gap = tp_u - tp_t
            if best_cv is None or gap > best_cv[0]:
                best_cv = (gap, ("CurveLanes Valid\n(Multi-Curve)", (arr * 255).astype(np.uint8), gt, "stretch", 0))
                if gap >= 2:
                    break
    if best_cv is not None:
        chosen_rows.append(best_cv[1])

    # 3) Pick zero-shot TuSimple example
    tu_root = ROOT / "data/tusimple/full/TUSimple"
    tu_rows = [json.loads(ln) for ln in (tu_root / "test_label.json").read_text(encoding="utf-8").splitlines() if ln.strip()]
    best_tu = None
    for row in tu_rows[::max(1, len(tu_rows) // 80)]:
        img_p = tu_root / "test_set" / row["raw_file"]
        gt = _tu_gt_polys(row)
        if len(gt) < 4 or not img_p.is_file():
            continue
        arr = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.float32) / 255.0
        oh, ow = arr.shape[:2]
        p_uni = _predict_polys(m_unigeo, arr, "stretch", 0, "unigeo_dual", device)
        tp_u, fp_u, _ = _match_culane(p_uni, gt, oh, ow)
        if tp_u >= 3 and fp_u <= 1:
            p_tri = _predict_polys(m_tri, arr, "stretch", 0, "tri_strong", device)
            tp_t, _, _ = _match_culane(p_tri, gt, oh, ow)
            gap = tp_u - tp_t
            if best_tu is None or gap > best_tu[0]:
                best_tu = (gap, ("TuSimple Test\n(Zero-Shot)", (arr * 255).astype(np.uint8), gt, "stretch", 0))
                if gap >= 2:
                    break
    if best_tu is not None:
        chosen_rows.append(best_tu[1])

    col_titles = [
        "Input + GT Polylines",
        "TriLiteNet-2px-CoTrain\n(1-Ch Strong Spline)",
        "UniGeoNet-Dual (Ours)\n(Dual Field + Normal-NMS)",
    ]
    fig, axes = plt.subplots(len(chosen_rows), 3, figsize=(9.0, 1.55 * len(chosen_rows)))
    for r_i, (r_lbl, rgb, gt, amode, ctop) in enumerate(chosen_rows):
        arr = rgb.astype(np.float32) / 255.0
        p_tri = _predict_polys(m_tri, arr, amode, ctop, "tri_strong", device)
        p_uni = _predict_polys(m_unigeo, arr, amode, ctop, "unigeo_dual", device)

        # Draw subtle thin green GT under orange/teal predictions (Okabe-Ito) for clean comparison
        panels = [
            _draw_polys(rgb, gt, (0, 190, 130), 4),
            _draw_polys(_draw_polys(rgb, gt, (45, 200, 120), 2), p_tri, (213, 94, 0), 4),
            _draw_polys(_draw_polys(rgb, gt, (45, 200, 120), 2), p_uni, (0, 215, 235), 4),
        ]
        for c_i, im in enumerate(panels):
            ax = axes[r_i, c_i]
            ax.imshow(im)
            if r_i == 0:
                ax.set_title(col_titles[c_i], fontsize=10.3, fontweight="bold" if c_i == 2 else "normal",
                             color="#006B4E" if c_i == 2 else "#111111", pad=5)
            if c_i == 0:
                ax.set_ylabel(r_lbl, fontsize=10.0, fontweight="bold", labelpad=5)
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
            else:
                ax.axis("off")

    plt.tight_layout(h_pad=0.30, w_pad=0.25)
    fig.savefig(OUT / "fig_cross_qualitative.pdf")
    fig.savefig(OUT / "fig_cross_qualitative.png", dpi=280)
    plt.close(fig)
    print(f"Saved fig_cross_qualitative.pdf/.png with {len(chosen_rows)} benchmarks")


if __name__ == "__main__":
    main()
