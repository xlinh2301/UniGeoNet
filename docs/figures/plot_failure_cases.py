"""Generate 2-row failure-case & internal heatmap/Grad-CAM diagnostic figure for UniGeoNet."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_gradcam_heatmaps import _colorize_overlay, _compute_raw_maps

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

import datasets, losses, models  # noqa: F401
from core.config import load_config
from datasets import build_dataloader
from datasets.sublane_targets import load_lane_polylines
from models import build_model
from models.heads.sublane_head import decode_sublane

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 10.0,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/figures"


def _draw_diag(rgb: np.ndarray, pred_full: np.ndarray, gt_full: np.ndarray) -> np.ndarray:
    """Color-code TP=green, FP=red, FN=amber over frame for visual diagnosis."""
    canvas = rgb.copy()
    tp = pred_full & gt_full
    fp = pred_full & (~gt_full)
    fn = (~pred_full) & gt_full
    k = np.ones((3, 3), np.uint8)
    fn_d = cv2.dilate(fn.astype(np.uint8), k) > 0
    fp_d = cv2.dilate(fp.astype(np.uint8), k) > 0
    tp_d = cv2.dilate(tp.astype(np.uint8), k) > 0
    canvas[fn_d] = (255, 195, 0)
    canvas[fp_d] = (235, 55, 55)
    canvas[tp_d] = (45, 225, 105)
    return canvas


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config("configs/unigeonet.yaml")
    m = build_model(cfg.model).to(device).eval()
    st = torch.load(ROOT / "runs/unigeonet/best.pt", map_location="cpu", weights_only=False)
    m.load_state_dict(st.get("model", st), strict=True)
    cfg_ds = load_config("configs/trilitenet_2px.yaml", overrides=["dataset.val.params.max_samples=null", "dataset.num_workers=0"])
    ds = build_dataloader(cfg_ds.dataset, split="val", expected_tasks=("lane",), batch_size_override=1).dataset

    best_empty = best_night = best_rainy = best_urban = None
    step = max(1, len(ds.samples) // 300)
    with torch.no_grad():
        for idx in range(0, len(ds.samples), step):
            sid = ds.samples[idx][0]
            sample = ds[idx]
            meta = sample["meta"]
            tod = str(meta.get("timeofday", ""))
            wth = str(meta.get("weather", ""))
            x = sample["image"].unsqueeze(0).to(device)
            lout = m(x)["lane"]
            pred2 = decode_sublane(lout["heat_logits"].sigmoid(), lout["offset"], lout["direction"], 2, (384, 640), [2.5], thr=0.55, nms="normal")[2.5][0, 0, 12:-12, :].cpu().numpy()
            gt2 = (sample["targets"]["lane"]["mask"][0, 12:-12, :].numpy() >= 0.5)
            tp = int((pred2 & gt2).sum())
            fp = int((pred2 & ~gt2).sum())
            fn = int((~pred2 & gt2).sum())
            gt_sum = int(gt2.sum())
            iou = tp / max(1, tp + fp + fn)

            if gt_sum == 0 and fp > 300:
                if best_empty is None or fp > best_empty[0]:
                    best_empty = (fp, idx, sid, pred2, iou)
            elif gt_sum > 600:
                if tod == "night" and (best_night is None or iou < best_night[0]):
                    best_night = (iou, idx, sid, pred2, iou)
                elif wth == "rainy" and (best_rainy is None or iou < best_rainy[0]):
                    best_rainy = (iou, idx, sid, pred2, iou)
                elif tod == "daytime" and wth == "clear" and fn > 1400 and (best_urban is None or iou < best_urban[0]):
                    best_urban = (iou, idx, sid, pred2, iou)

    chosen = [
        ("Shadow / Curb FP", best_empty),
        ("Night Unlit Glare", best_night),
        ("Rainy Reflection", best_rainy),
        ("Worn Crosswalk", best_urban),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(9.2, 3.6))
    hook = m.heads["lane"].refine
    for col, (label, item) in enumerate(chosen):
        if item is None:
            axes[0, col].axis("off")
            axes[1, col].axis("off")
            continue
        _, idx, sid, pred_net, iou = item
        rgb = np.asarray(Image.open(ROOT / f"data/bdd100k/100k/val/{sid}.jpg").convert("RGB"))
        H, W = rgb.shape[:2]
        gt_full = np.zeros((H, W), dtype=bool)
        for p in load_lane_polylines(ROOT / f"data/bdd100k/100k/val/{sid}.json"):
            pts = np.round(p).astype(np.int32).reshape(-1, 1, 2)
            if len(pts) >= 2:
                tmp = np.zeros((H, W), dtype=np.uint8)
                cv2.polylines(tmp, [pts], False, 1, 2)
                gt_full |= tmp > 0
        pred_full = cv2.resize(pred_net.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        vis = _draw_diag(rgb, pred_full, gt_full)
        axes[0, col].imshow(vis)
        axes[0, col].set_title(f"{label}\n(IoU={iou*100:.1f}%)", fontsize=10.2, fontweight="bold", pad=4)

        x = ds[idx]["image"].unsqueeze(0).to(device)
        p_crop, g_raw = _compute_raw_maps(m, hook, x, "unigeo")
        g_norm = np.clip(g_raw / max(1e-6, float(np.percentile(g_raw, 99.6))), 0.0, 1.0)
        h_vis = _colorize_overlay(rgb, np.maximum(p_crop, 0.70 * g_norm) if iou > 0 else p_crop, cmap_name="inferno", alpha=0.82)
        axes[1, col].imshow(h_vis)

        if col == 0:
            axes[0, col].set_ylabel("Error Overlay", fontsize=10.2, fontweight="bold", labelpad=5)
            axes[1, col].set_ylabel("Conf. C / CAM", fontsize=10.2, fontweight="bold", labelpad=5)
            for r in (0, 1):
                axes[r, col].set_xticks([])
                axes[r, col].set_yticks([])
                for sp in axes[r, col].spines.values():
                    sp.set_visible(False)
        else:
            axes[0, col].axis("off")
            axes[1, col].axis("off")

    fig.text(
        0.5, -0.01,
        "Top: Green = TP  |  Red = FP  |  Amber = Missed GT (FN)      Bottom: Stride-2 Confidence C / Grad-CAM",
        ha="center", va="top", fontsize=9.8, fontweight="bold", color="#222222",
    )
    plt.tight_layout(h_pad=0.30, w_pad=0.25)
    fig.savefig(OUT / "fig_failure_cases.pdf")
    fig.savefig(OUT / "fig_failure_cases.png", dpi=280)
    plt.close(fig)
    print("Saved UniGeoNet 2-row failure + heatmap diagnostics:", [(lbl, it[2] if it else None, round(it[4], 4) if it else None) for lbl, it in chosen], flush=True)


if __name__ == "__main__":
    main()
