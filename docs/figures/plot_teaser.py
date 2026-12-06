"""Generate Page-1 Teaser Figure (2x2 layout, >=7pt print fonts, Okabe-Ito palette): 'One checkpoint, any width.'"""
from __future__ import annotations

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
from datasets import build_dataloader
from datasets.sublane_targets import load_lane_polylines
from models import build_model
from models.heads.sublane_head import decode_sublane
from models.paper_checkpoints import load_paper_checkpoint

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 10.2,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/figures"
OUT.mkdir(parents=True, exist_ok=True)

# Okabe-Ito palette (#009E73 fixed for UniGeoNet)
COL_GT = (230, 159, 0)       # Orange
COL_BASE8 = (213, 94, 0)     # Vermilion
COL_BASE2 = (86, 180, 233)   # Sky blue
COL_UNIGEO = (0, 158, 115)   # Bluish green (UniGeoNet)


def _overlay_lane(base_rgb: np.ndarray, lane_mask: np.ndarray, color: tuple[int, int, int], dilate_px: int = 1) -> np.ndarray:
    canvas = base_rgb.copy()
    m = lane_mask.astype(np.uint8)
    if dilate_px > 1:
        m = cv2.dilate(m, np.ones((dilate_px, dilate_px), np.uint8))
    m_b = m > 0
    if m_b.any():
        ov = canvas.copy()
        ov[m_b] = color
        canvas = cv2.addWeighted(ov, 0.86, canvas, 0.14, 0)
    return canvas


def _add_zoom(ax, img_rgb: np.ndarray, roi: tuple[int, int, int, int], border_col: str = "#FFFFFF") -> None:
    x0, y0, x1, y1 = roi
    rect = plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#FFFFFF", linewidth=1.2, linestyle="--")
    ax.add_patch(rect)
    axins = ax.inset_axes([0.52, 0.04, 0.45, 0.46])
    axins.imshow(img_rgb[y0:y1, x0:x1])
    axins.set_xticks([])
    axins.set_yticks([])
    for sp in axins.spines.values():
        sp.set_edgecolor(border_col)
        sp.set_linewidth(1.5)


@torch.no_grad()
def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = build_dataloader(
        load_config("configs/trilitenet_2px.yaml", overrides=["dataset.val.params.max_samples=null", "dataset.num_workers=0"]).dataset,
        split="val",
        expected_tasks=("lane",),
        batch_size_override=1,
    ).dataset

    sid = "b1cebfb7-284f5117"
    idx = next(i for i, s in enumerate(ds.samples) if s[0] == sid)
    x = ds[idx]["image"].unsqueeze(0).to(device)
    img_p = ROOT / f"data/bdd100k/100k/val/{sid}.jpg"
    jsn_p = ROOT / f"data/bdd100k/100k/val/{sid}.json"
    rgb = np.asarray(Image.open(img_p).convert("RGB"))
    H, W = rgb.shape[:2]

    gt_lane = np.zeros((H, W), dtype=np.uint8)
    for p in load_lane_polylines(jsn_p):
        pts = np.round(p).astype(np.int32).reshape(-1, 1, 2)
        if len(pts) >= 2:
            cv2.polylines(gt_lane, [pts], False, 1, 2)

    def _run_seg(cfg_p: str, ck_p: Path, fam: str | None, thr: float) -> np.ndarray:
        cfg = load_config(cfg_p)
        m = build_model(cfg.model).to(device).eval()
        if fam:
            load_paper_checkpoint(m, str(ck_p), family=fam, strict=True)
        else:
            st = torch.load(ck_p, map_location="cpu", weights_only=False)
            m.load_state_dict(st.get("model", st), strict=True)
        ll = m(x)["lane"]["logits"].float().cpu()
        lp = ll.softmax(1)[:, 1:2] if ll.shape[1] == 2 else ll.sigmoid()
        crop = (lp >= thr).float()[:, :, 12:-12, :]
        return F.interpolate(crop, size=(H, W), mode="nearest")[0, 0].numpy() >= 0.5

    m8 = _run_seg("configs/trilitenet_bdd100k_base.yaml", ROOT / "checkpoints/trilitenet/base.pth", "auto", 0.50)
    m2 = _run_seg("configs/trilitenet_2px.yaml", ROOT / "runs/sublane/S2_seg2px/best.pt", None, 0.40)

    cfg_u = load_config("configs/unigeonet.yaml")
    m_u = build_model(cfg_u.model).to(device).eval()
    st_u = torch.load(ROOT / "runs/unigeonet/best.pt", map_location="cpu", weights_only=False)
    m_u.load_state_dict(st_u.get("model", st_u), strict=True)
    lu = m_u(x)["lane"]
    dec25 = decode_sublane(lu["heat_logits"].sigmoid(), lu["offset"], lu["direction"], 2, (384, 640), [2.5], thr=0.55, nms="normal")
    u25 = F.interpolate(dec25[2.5].float().cpu()[:, :, 12:-12, :], size=(H, W), mode="nearest")[0, 0].numpy() >= 0.5
    dec60 = decode_sublane(lu["heat_logits"].sigmoid(), lu["offset"], lu["direction"], 2, (384, 640), [6.0], thr=0.45, nms="normal")
    u60 = F.interpolate(dec60[6.0].float().cpu()[:, :, 12:-12, :], size=(H, W), mode="nearest")[0, 0].numpy() >= 0.5

    # 4th panel: Split single-checkpoint render left (w=2.5 px) vs right (w=6.0 px) inside ROI
    vis25 = _overlay_lane(rgb, u25, COL_UNIGEO, dilate_px=2)
    vis60 = _overlay_lane(rgb, u60, COL_UNIGEO, dilate_px=2)
    # Split vertically around x=360 inside ROI (double lines on left, transition to thick on right)
    split_x = 340
    vis_split = vis25.copy()
    vis_split[:, split_x:] = vis60[:, split_x:]
    cv2.line(vis_split, (split_x, 0), (split_x, H - 1), (255, 255, 255), 3)

    roi = (160, 440, 560, 660)
    panels = [
        ("(a) Ground Truth (Vector Double Markings)", _overlay_lane(rgb, gt_lane > 0, COL_GT, dilate_px=3), "#E69F00"),
        ("(b) Public 8 px (TriLiteNet-Base): Merged", _overlay_lane(rgb, m8, COL_BASE8, dilate_px=2), "#D55E00"),
        ("(c) 2 px Seg (TriLiteNet-2px): Fragmented", _overlay_lane(rgb, m2, COL_BASE2, dilate_px=2), "#56B4E9"),
        ("(d) UniGeoNet (1 Ckpt): w=2.5 (L) | w=6.0 (R)", vis_split, "#009E73"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.2))
    axes = axes.flatten()
    for i, (title, im, bcol) in enumerate(panels):
        ax = axes[i]
        ax.imshow(im[180:, :, :])  # crop sky top slightly for bigger road markings
        _add_zoom(ax, im[180:, :, :], (roi[0], roi[1] - 180, roi[2], roi[3] - 180), border_col=bcol)
        ax.set_title(title, fontsize=10.2, fontweight="bold" if i == 3 else "normal",
                     color="#006B4E" if i == 3 else "#111111", pad=5)
        if i == 3:
            ax.text(0.03, 0.87, "w = 2.5 px", transform=ax.transAxes, color="white", fontsize=9.8, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.22", fc="#009E73", alpha=0.92))
            ax.text(0.55, 0.87, "w = 6.0 px", transform=ax.transAxes, color="white", fontsize=9.8, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.22", fc="#0072B2", alpha=0.92))
        ax.axis("off")

    plt.tight_layout(h_pad=0.55, w_pad=0.7)
    fig.savefig(OUT / "fig_teaser.pdf")
    fig.savefig(OUT / "fig_teaser.png", dpi=280)
    plt.close(fig)
    print("Saved 2x2 fig_teaser.pdf/.png successfully!")


if __name__ == "__main__":
    main()
