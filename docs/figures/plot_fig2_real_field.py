"""Generate compact 1-row (a)->(b)->(c)->(d) Geometric Field walkthrough from real UniGeoNet outputs.

Designed as bottom half of the combined Method (HOW) figure:
  (a) Vector GT | (b) Field {C, O, T} | (c) Normal-NMS | (d) Multi-Width Split (w=2.5 | w=6.0)
"""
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
from models.heads.sublane_head import decode_sublane, sublane_peaks

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 10.6,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/figures"


def _crop_box(arr: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    return arr[y0:y1, x0:x1]


@torch.no_grad()
def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config("configs/unigeonet.yaml")
    model = build_model(cfg.model).to(device).eval()
    st = torch.load(ROOT / "runs/unigeonet/best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(st.get("model", st), strict=True)

    cfg_ds = load_config("configs/trilitenet_2px.yaml", overrides=["dataset.val.params.max_samples=null", "dataset.num_workers=0"])
    ds = build_dataloader(cfg_ds.dataset, split="val", expected_tasks=("lane",), batch_size_override=1).dataset

    sid = "b1cd1e94-549d0bfe"
    idx = next(i for i, s in enumerate(ds.samples) if s[0] == sid)
    rgb = np.asarray(Image.open(ROOT / f"data/bdd100k/100k/val/{sid}.jpg").convert("RGB"))
    H, W = rgb.shape[:2]
    polys = load_lane_polylines(ROOT / f"data/bdd100k/100k/val/{sid}.json")

    x = ds[idx]["image"].unsqueeze(0).to(device)
    out = model(x)["lane"]
    heat = torch.sigmoid(out["heat_logits"])
    offset = out["offset"]
    tangent = out["direction"]

    c_crop = F.interpolate(heat[:, :, 6:-6, :], size=(H, W), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    o_crop = F.interpolate(offset[:, :, 6:-6, :], size=(H, W), mode="bilinear", align_corners=False)[0].cpu().numpy()
    t_crop = F.interpolate(tangent[:, :, 6:-6, :], size=(H, W), mode="bilinear", align_corners=False)[0].cpu().numpy()

    m_w25 = decode_sublane(heat, offset, tangent, 2, (384, 640), [2.5], thr=0.55, nms="normal")[2.5][:, :, 12:-12, :]
    m_w60 = decode_sublane(heat, offset, tangent, 2, (384, 640), [6.0], thr=0.55, nms="normal")[6.0][:, :, 12:-12, :]
    mask_25 = F.interpolate(m_w25.float(), size=(H, W), mode="nearest")[0, 0].cpu().numpy() > 0.5
    mask_60 = F.interpolate(m_w60.float(), size=(H, W), mode="nearest")[0, 0].cpu().numpy() > 0.5

    _, centers_net, tangents_net, _ = sublane_peaks(heat, offset, tangent, stride=2, thr=0.55, nms="normal")
    centers_px = centers_net.cpu().numpy()
    centers_px[:, 0] *= float(W) / 640.0
    centers_px[:, 1] = (centers_px[:, 1] - 12.0) * (float(H) / 360.0)
    t_vecs = tangents_net.cpu().numpy()

    # Tight multi-lane road ROI (1280x720)
    x0, y0, x1, y1 = 260, 410, 940, 675
    rgb_roi = _crop_box(rgb, x0, y0, x1, y1)
    c_roi = _crop_box(c_crop, x0, y0, x1, y1)
    ox = _crop_box(o_crop[0], x0, y0, x1, y1)
    oy = _crop_box(o_crop[1], x0, y0, x1, y1)
    tx = _crop_box(t_crop[0], x0, y0, x1, y1)
    ty = _crop_box(t_crop[1], x0, y0, x1, y1)
    theta_map = 0.5 * np.arctan2(ty, tx)

    fig, axes = plt.subplots(1, 4, figsize=(8.8, 2.45))
    fig.subplots_adjust(wspace=0.06)

    # (a) Continuous Vector GT
    ann_vis = (rgb_roi.copy().astype(np.float32) * 0.72).astype(np.uint8)
    for p in polys:
        pts = p.copy()
        pts[:, 0] -= x0
        pts[:, 1] -= y0
        ip = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
        if len(ip) >= 2:
            cv2.polylines(ann_vis, [ip], False, (0, 210, 145), 3, lineType=cv2.LINE_AA)
    axes[0].imshow(ann_vis)
    axes[0].set_title("(a) Continuous GT", fontsize=10.4, fontweight="bold", pad=5)
    axes[0].text(0.5, -0.08, "Float Bezier centerlines", transform=axes[0].transAxes, ha="center", va="top", fontsize=9.8, color="#333333")
    axes[0].axis("off")

    # (b) Field {C, O, T} — clean magma C + sparse white tangent ticks + cyan offset arrows
    axes[1].imshow(c_roi, cmap="magma", vmin=0.0, vmax=1.0)
    step_q = 26
    yy, xx = np.mgrid[step_q // 2:y1 - y0:step_q, step_q // 2:x1 - x0:step_q]
    valid_q = c_roi[yy, xx] > 0.36
    axes[1].quiver(xx[valid_q], yy[valid_q], np.cos(theta_map[yy, xx])[valid_q], -np.sin(theta_map[yy, xx])[valid_q],
                   color="#FFFFFF", scale=19, width=0.005, headlength=0, headaxislength=0)
    axes[1].quiver(xx[valid_q], yy[valid_q], ox[yy, xx][valid_q], -oy[yy, xx][valid_q],
                   color="#56B4E9", scale=13, width=0.006, headwidth=3.8)
    axes[1].set_title("(b) Field {C, O, T}", fontsize=10.4, fontweight="bold", pad=5)
    axes[1].text(0.5, -0.08, "C ridge + O, T vectors", transform=axes[1].transAxes, ha="center", va="top", fontsize=9.8, color="#333333")
    axes[1].axis("off")

    # (c) Normal-Direction NMS (zoomed peak neighborhood)
    roi_peaks = centers_px[
        (centers_px[:, 0] >= x0 + 60) & (centers_px[:, 0] <= x1 - 60) &
        (centers_px[:, 1] >= y0 + 45) & (centers_px[:, 1] <= y1 - 45)
    ]
    cx_m = int(np.median(roi_peaks[:, 0])) if len(roi_peaks) else 610
    cy_m = int(np.median(roi_peaks[:, 1])) if len(roi_peaks) else 540
    # Match ROI aspect ratio (680 / 265 ~= 2.56) -> 230 x 90 patch
    zx0, zy0, zx1, zy1 = cx_m - 115, cy_m - 45, cx_m + 115, cy_m + 45
    zc = _crop_box(c_crop, zx0, zy0, zx1, zy1)
    axes[2].imshow(zc, cmap="magma", vmin=0.0, vmax=1.0)
    in_z = (
        (centers_px[:, 0] >= zx0) & (centers_px[:, 0] < zx1) &
        (centers_px[:, 1] >= zy0) & (centers_px[:, 1] < zy1)
    )
    zk, zt = centers_px[in_z], t_vecs[in_z]
    axes[2].scatter(zk[:, 0] - zx0, zk[:, 1] - zy0, s=22, c="#009E73", edgecolors="white", linewidths=0.5, zorder=4)
    if len(zk) > 6:
        mid_i = len(zk) // 2
        px0, py0 = zk[mid_i, 0] - zx0, zk[mid_i, 1] - zy0
        nx, ny = -zt[mid_i, 1], zt[mid_i, 0]
        step_n = 15.0
        axes[2].annotate("", xy=(px0 + step_n * nx, py0 + step_n * ny), xytext=(px0 - step_n * nx, py0 - step_n * ny),
                         arrowprops=dict(arrowstyle="<->", color="#FFD54F", lw=1.8))
        axes[2].scatter([px0 + step_n * nx, px0 - step_n * nx], [py0 + step_n * ny, py0 - step_n * ny],
                        s=32, c="#D55E00", edgecolors="white", linewidths=0.5, zorder=5)
    axes[2].set_title("(c) Normal-NMS", fontsize=10.4, fontweight="bold", pad=5)
    axes[2].text(0.5, -0.08, r"Keep $\hat{C}(\mathbf{c}_g) \geq \hat{C}(\mathbf{c}_g \pm \mathbf{n})$", transform=axes[2].transAxes, ha="center", va="top", fontsize=9.6, color="#333333")
    axes[2].axis("off")

    # (d) Multi-Width Split Render (single checkpoint: w=2.5 left | w=6.0 right)
    m25_roi = _crop_box(mask_25, x0, y0, x1, y1)
    m60_roi = _crop_box(mask_60, x0, y0, x1, y1)
    mid_x = m25_roi.shape[1] // 2
    vis_split = rgb_roi.copy()
    vis_left = cv2.dilate(m25_roi[:, :mid_x].astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
    vis_right = m60_roi[:, mid_x:]
    vis_split[:, :mid_x][vis_left] = (0, 158, 115)
    vis_split[:, mid_x:][vis_right] = (0, 114, 178)
    axes[3].imshow(vis_split)
    axes[3].axvline(mid_x, color="white", ls="--", lw=1.5)
    axes[3].text(0.03, 0.86, "w=2.5 px", transform=axes[3].transAxes, color="white", fontsize=9.3, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.18", fc="#009E73", alpha=0.92))
    axes[3].text(0.97, 0.86, "w=6.0 px", transform=axes[3].transAxes, ha="right", color="white", fontsize=9.3, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.18", fc="#0072B2", alpha=0.92))
    axes[3].set_title("(d) Multi-Width Output", fontsize=10.4, fontweight="bold", pad=5)
    axes[3].text(0.5, -0.08, "One ckpt, any width", transform=axes[3].transAxes, ha="center", va="top", fontsize=9.6, color="#333333")
    axes[3].axis("off")

    fig.savefig(OUT / "fig_unigeonet_field.pdf")
    fig.savefig(OUT / "fig_unigeonet_field.png", dpi=280)
    plt.close(fig)
    print("Saved 1-row fig_unigeonet_field.{pdf,png}", flush=True)


if __name__ == "__main__":
    main()
