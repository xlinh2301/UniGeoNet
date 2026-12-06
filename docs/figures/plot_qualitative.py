"""Generate 2-scene large qualitative comparison figure for UniGeoNet on BDD100K Val.

Compares across Daytime Highway and Dense Urban Multi-Lane:
  Ground Truth | TriLiteNet-Base (8 px) | UniGeoNet-PixelHead (2 px skips) | UniGeoNet (Ours)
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
    "savefig.pad_inches": 0.04,
})

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/figures"


def _overlay_bdd(
    base_rgb: np.ndarray,
    da_mask: np.ndarray | None,
    lane_mask: np.ndarray | None,
    boxes: np.ndarray | None,
) -> np.ndarray:
    canvas = base_rgb.copy()
    if da_mask is not None and da_mask.any():
        overlay = canvas.copy()
        overlay[da_mask] = (0, 175, 220)
        canvas = cv2.addWeighted(overlay, 0.28, canvas, 0.72, 0)
    if lane_mask is not None and lane_mask.any():
        vis_lane = cv2.dilate(lane_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        canvas[vis_lane] = (255, 215, 0)
    if boxes is not None:
        for b in boxes:
            x1, y1, x2, y2 = [int(round(v)) for v in b[:4]]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (40, 235, 80), 2)
    return canvas


@torch.no_grad()
def _pick_diverse_scenes(ds) -> list[tuple[str, str]]:
    """Select 5 diverse visually distinct BDD100K val frames cleanly."""
    fixed = [
        ("Daytime Highway", "b1cebfb7-284f5117"),
        ("Dense Multi-Lane", "b1cd1e94-549d0bfe"),
    ]
    picked_ids = {s[1] for s in fixed}
    night_sid = rainy_sid = curve_sid = None
    for idx in range(0, len(ds.samples), max(1, len(ds.samples) // 350)):
        sid = ds.samples[idx][0]
        if sid in picked_ids:
            continue
        meta = ds[idx]["meta"]
        tod = str(meta.get("timeofday", ""))
        wth = str(meta.get("weather", ""))
        scene = str(meta.get("scene", ""))
        polys = load_lane_polylines(ROOT / f"data/bdd100k/100k/val/{sid}.json")
        if len(polys) < 5:
            continue
        if tod == "night" and night_sid is None:
            night_sid = sid
        elif wth == "rainy" and rainy_sid is None:
            rainy_sid = sid
        elif scene == "city street" and tod == "daytime" and len(polys) >= 7 and curve_sid is None:
            curve_sid = sid
        if night_sid and rainy_sid and curve_sid:
            break
    if curve_sid:
        fixed.append(("Curved Merge", curve_sid))
    if night_sid:
        fixed.append(("Night Illumination", night_sid))
    if rainy_sid:
        fixed.append(("Rainy Traffic", rainy_sid))
    return fixed


@torch.no_grad()
def eval_scene(sample_id: str, models_loaded: list[tuple], device: torch.device) -> list[tuple[str, np.ndarray]]:
    img_p = ROOT / f"data/bdd100k/100k/val/{sample_id}.jpg"
    jsn_p = ROOT / f"data/bdd100k/100k/val/{sample_id}.json"
    msk_p = ROOT / f"data/bdd100k/labels/driving_100k/val/{sample_id}.png"
    rgb = np.asarray(Image.open(img_p).convert("RGB"))
    H, W = rgb.shape[:2]

    d = json.loads(jsn_p.read_text())
    gt_boxes = [
        [o["box2d"]["x1"], o["box2d"]["y1"], o["box2d"]["x2"], o["box2d"]["y2"]]
        for o in d["frames"][0]["objects"]
        if o.get("category") in ("car", "truck", "bus", "train", "motor")
    ]
    gt_lane = np.zeros((H, W), dtype=np.uint8)
    for p in load_lane_polylines(jsn_p):
        pts = np.round(p).astype(np.int32).reshape(-1, 1, 2)
        if len(pts) >= 2:
            cv2.polylines(gt_lane, [pts], False, 1, 2)
    gt_da = (np.asarray(Image.open(msk_p)) == 1) if msk_p.is_file() else None
    row = [("Ground Truth\n(BDD100K Val)", _overlay_bdd(rgb, gt_da, gt_lane > 0, np.array(gt_boxes) if gt_boxes else None))]

    for title, m, ds, is_geo, lthr in models_loaded:
        idx = next(i for i, s in enumerate(ds.samples) if s[0] == sample_id)
        x = ds[idx]["image"].unsqueeze(0).to(device)
        out = m(x)
        da_logits = out["drivable"]["logits"].cpu()
        da_prob = da_logits.softmax(1)[:, 1:2] if da_logits.shape[1] == 2 else da_logits.sigmoid()
        da_crop = da_prob[:, :, 12:-12, :]
        da_full = (F.interpolate(da_crop, size=(H, W), mode="bilinear", align_corners=False)[0, 0] >= 0.5).numpy()

        lout = out["lane"]
        if is_geo:
            lm = decode_sublane(lout["heat_logits"].sigmoid(), lout["offset"], lout["direction"], 2, (384, 640), [2.5], thr=lthr, nms="normal")[2.5].float().cpu()
        else:
            ll = lout["logits"].float().cpu()
            lp = ll.softmax(1)[:, 1:2] if ll.shape[1] == 2 else ll.sigmoid()
            lm = (lp >= lthr).float()
        l_crop = lm[:, :, 12:-12, :]
        l_full = (F.interpolate(l_crop, size=(H, W), mode="nearest")[0, 0] >= 0.5).numpy()

        boxes = None
        if "det" in out and "proposals" in out["det"] and len(out["det"]["proposals"]) > 0:
            prop = out["det"]["proposals"][0]
            keep = prop["scores"].cpu() >= 0.30
            bx = prop["boxes"].cpu()[keep].numpy().copy()
            if len(bx) > 0:
                bx[:, [0, 2]] *= float(W) / 640.0
                bx[:, [1, 3]] = (bx[:, [1, 3]] - 12.0) * (float(H) / 360.0)
                boxes = bx
        row.append((title, _overlay_bdd(rgb, da_full, l_full, boxes)))
    return row


def _add_zoom_inset(ax, img_rgb: np.ndarray, roi: tuple[int, int, int, int]) -> None:
    """Render a white ROI box and top-right zoomed crop inset for fine-lane inspection."""
    x0, y0, x1, y1 = roi
    rect = plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#FFFFFF", linewidth=1.2, linestyle="--")
    ax.add_patch(rect)
    axins = ax.inset_axes([0.56, 0.04, 0.41, 0.43])
    axins.imshow(img_rgb[y0:y1, x0:x1])
    axins.set_xticks([])
    axins.set_yticks([])
    for sp in axins.spines.values():
        sp.set_edgecolor("#FFFFFF")
        sp.set_linewidth(1.1)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_img = build_dataloader(load_config("configs/trilitenet_2px.yaml", overrides=["dataset.val.params.max_samples=null", "dataset.num_workers=0"]).dataset, split="val", expected_tasks=("lane",), batch_size_override=1).dataset

    specs = [
        ("TriLiteNet-Base\n(Public, 8 px seg)", "configs/trilitenet_bdd100k_base.yaml", ROOT / "checkpoints/trilitenet/base.pth", "auto", False, 0.50, ds_img),
        ("UniGeoNet-PixelHead\n(Matched 2 px skips)", "configs/seg2px_s2_skips.yaml", ROOT / "runs/seg2px_s2_skips/best.pt", None, False, 0.40, ds_img),
        ("UniGeoNet (Ours)\n(Geometric Field)", "configs/unigeonet.yaml", ROOT / "runs/unigeonet/best.pt", None, True, 0.55, ds_img),
    ]
    loaded = []
    for title, cfg_p, ck_p, fam, is_geo, lthr, ds_use in specs:
        cfg = load_config(cfg_p)
        m = build_model(cfg.model).to(device).eval()
        if fam:
            load_paper_checkpoint(m, str(ck_p), family=fam, strict=True)
        else:
            st = torch.load(ck_p, map_location="cpu", weights_only=False)
            m.load_state_dict(st.get("model", st), strict=True)
        loaded.append((title, m, ds_use, is_geo, lthr))

    # 2 highest-clarity scenes (double lines + dense multi-lane) -> larger panels + >=7pt print fonts
    scenes = [
        ("Daytime\nHighway", "b1cebfb7-284f5117"),
        ("Dense\nMulti-Lane", "b1cd1e94-549d0bfe"),
    ]
    rois = [
        (160, 440, 560, 660),
        (380, 430, 780, 640),
    ]
    fig, axes = plt.subplots(len(scenes), 4, figsize=(9.2, 3.75))
    for r_i, (r_lbl, sid) in enumerate(scenes):
        row = eval_scene(sid, loaded, device)
        rx0, ry0, rx1, ry1 = rois[r_i]
        for c_i, (ttl, im) in enumerate(row):
            ax = axes[r_i, c_i]
            ax.imshow(im)
            _add_zoom_inset(ax, im, rois[r_i])
            if c_i in (1, 2, 3):
                ac = "#FFD54F" if c_i == 3 else "#FFFFFF"
                ax.annotate(
                    "", xy=((rx0 + rx1) * 0.44, (ry0 + ry1) * 0.50),
                    xytext=((rx0 + rx1) * 0.28, ry0 - 80),
                    arrowprops=dict(arrowstyle="->", color=ac, lw=1.9, shrinkA=0, shrinkB=4),
                )
            if r_i == 0:
                ax.set_title(ttl, fontsize=10.2, fontweight="bold" if c_i == 3 else "normal",
                             color="#006B4E" if c_i == 3 else "#111111", pad=6)
            if c_i == 0:
                ax.set_ylabel(r_lbl, fontsize=10.2, fontweight="bold", labelpad=6)
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
            else:
                ax.axis("off")
    plt.tight_layout(h_pad=0.55, w_pad=0.25)
    fig.savefig(OUT / "fig_qualitative_overlays.pdf")
    fig.savefig(OUT / "fig_qualitative_overlays.png", dpi=280)
    plt.close(fig)
    print(f"Saved UniGeoNet 2-scene large qualitative overlays ({[s[1] for s in scenes]})")


if __name__ == "__main__":
    main()
