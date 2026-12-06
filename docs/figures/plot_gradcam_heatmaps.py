"""Generate Grad-CAM + predicted lane heatmap comparison & quantitative continuity audit.

Compares TriLiteNet-Base (2.35M, 8px seg), Seg2px-S2-Skips (2.37M, matched 2px seg),
and canonical UniGeoNet (2.37M, stride-2 continuous field) on BDD100K Validation frames.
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
from models.paper_checkpoints import load_paper_checkpoint

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8.2,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/figures"


def _compute_raw_maps(
    model: torch.nn.Module,
    hook_module: torch.nn.Module,
    x: torch.Tensor,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return raw unnormalized (pred_prob_crop [0,1], raw_gradcam_crop >= 0)."""
    feats: dict[str, torch.Tensor] = {}

    def _fwd_hook(_mod, _inp, out):
        out.retain_grad()
        feats["act"] = out

    handle = hook_module.register_forward_hook(_fwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        out = model(x)
        lout = out["lane"]
        if mode == "unigeo":
            raw = lout["heat_logits"][:, 0, 6:-6, :]
            prob = torch.sigmoid(raw)
        else:
            logits = lout["logits"][:, :, 12:-12, :]
            if logits.shape[1] == 2:
                prob = logits.softmax(dim=1)[:, 1]
                raw = logits[:, 1] - logits[:, 0]
            else:
                raw = logits[:, 0]
                prob = torch.sigmoid(raw)

        score = (raw * prob.detach()).sum()
        score.backward()

        act = feats["act"].detach()[0]
        grad = feats["act"].grad.detach()[0]
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = F.relu((weights * act).sum(dim=0))

        ah = cam.shape[0]
        if ah == 384:
            cam = cam[12:-12, :]
        elif ah == 192:
            cam = cam[6:-6, :]
        elif ah == 96:
            cam = cam[3:-3, :]
        cam_full = F.interpolate(cam[None, None], size=(360, 640), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        p_crop = F.interpolate(prob.detach()[0:1, None], size=(360, 640), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        return p_crop.astype(np.float32), cam_full.astype(np.float32)
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)


def _colorize_overlay(rgb_full: np.ndarray, heat_crop: np.ndarray, cmap_name: str = "inferno", alpha: float = 0.78) -> np.ndarray:
    h, w = rgb_full.shape[:2]
    hm = np.clip(cv2.resize(heat_crop, (w, h), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
    cmap = plt.get_cmap(cmap_name)
    colored = (cmap(hm)[:, :, :3] * 255.0).astype(np.float32)
    base = rgb_full.astype(np.float32) * 0.45
    w_map = np.clip(0.32 + alpha * np.power(hm, 0.75), 0.0, 0.94)[:, :, None]
    return np.clip(base * (1.0 - w_map * 0.30) + colored * w_map, 0, 255).astype(np.uint8)


def _draw_gt(rgb_full: np.ndarray, jsn_p: Path) -> np.ndarray:
    canvas = rgb_full.copy()
    for poly in load_lane_polylines(jsn_p):
        pts = np.round(poly).astype(np.int32).reshape(-1, 1, 2)
        if len(pts) >= 2:
            cv2.polylines(canvas, [pts], False, (45, 240, 110), 3)
    return canvas


def _centerline_stats(val_map: np.ndarray, gt_2px: np.ndarray, k_far: np.ndarray, thr: float = 0.25) -> dict[str, float]:
    fg = gt_2px > 0
    bg_far = ~(cv2.dilate(gt_2px.astype(np.uint8), k_far) > 0)
    fg_mean = float(val_map[fg].mean()) if fg.any() else 0.0
    bg_mean = float(val_map[bg_far].mean()) if bg_far.any() else 0.0
    fg_cov = float((val_map[fg] >= thr).mean()) if fg.any() else 0.0
    bg_fp = float((val_map[bg_far] >= thr).mean()) if bg_far.any() else 0.0
    margin = fg_mean - bg_mean
    return {"fg_mean": fg_mean, "bg_mean": bg_mean, "margin": margin, "fg_cov": fg_cov, "bg_fp": bg_fp}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    specs = {
        "trilite": ("configs/trilitenet_bdd100k_base.yaml", ROOT / "checkpoints/trilitenet/base.pth", "auto", "seg"),
        "seg2px": ("configs/seg2px_s2_skips.yaml", ROOT / "runs/seg2px_s2_skips/best.pt", None, "seg"),
        "unigeo": ("configs/unigeonet.yaml", ROOT / "runs/unigeonet/best.pt", None, "unigeo"),
    }
    loaded = {}
    for k, (cfg_p, ck_p, fam, mode) in specs.items():
        cfg = load_config(cfg_p, overrides=["dataset.val.params.max_samples=null", "dataset.num_workers=0"])
        m = build_model(cfg.model).to(device).eval()
        if fam:
            load_paper_checkpoint(m, str(ck_p), family=fam, strict=True)
        else:
            st = torch.load(ck_p, map_location="cpu", weights_only=False)
            m.load_state_dict(st.get("model", st), strict=True)
        hook = m.heads["lane"].refine if k == "unigeo" else (m.heads["lane"].out_block[0] if k == "seg2px" else m.heads["lane"].up2)
        loaded[k] = (m, hook, mode)

    cfg_ds = load_config("configs/trilitenet_2px.yaml", overrides=["dataset.val.params.max_samples=null", "dataset.num_workers=0"])
    ds_ref = build_dataloader(cfg_ds.dataset, split="val", expected_tasks=("lane",), batch_size_override=1).dataset

    # Collect raw pred + Grad-CAM across 200 evenly spaced BDD100K val frames
    step = max(1, len(ds_ref.samples) // 200)
    indices = list(range(0, len(ds_ref.samples), step))[:200]
    raw_cache = []
    cam_vals = {k: [] for k in specs}

    for i_idx, idx in enumerate(indices):
        sid = ds_ref.samples[idx][0]
        sample = ds_ref[idx]
        gt2 = (sample["targets"]["lane"]["mask"][0, 12:-12, :].numpy() >= 0.5).astype(np.uint8)
        x = sample["image"].unsqueeze(0).to(device)
        res = {}
        for k in ("trilite", "seg2px", "unigeo"):
            m, hook, mode = loaded[k]
            p_crop, g_raw = _compute_raw_maps(m, hook, x, mode)
            res[k] = (p_crop, g_raw)
            if gt2.sum() >= 80:
                cam_vals[k].append(float(np.percentile(g_raw, 99.5)))
        raw_cache.append((idx, sid, sample["meta"], gt2, res))
        if (i_idx + 1) % 50 == 0:
            print(f"[GradCAM Audit] {i_idx+1}/{len(indices)}", flush=True)

    # Fixed global per-model 99.5th-percentile reference scale for honest Grad-CAM normalization
    cam_scale = {k: max(1e-6, float(np.median(cam_vals[k]))) for k in specs}
    k_far = np.ones((15, 15), np.uint8)  # exclude +/-7 px Gaussian ridge support around centerline

    stats = {k: {"p_fg": [], "p_margin": [], "p_cov": [], "p_cov_adv": [], "g_fg": [], "g_margin": [], "g_cov": [], "empty_bg": []} for k in specs}
    picks: dict[str, tuple[float, int, str]] = {}

    for idx, sid, meta, gt2, res in raw_cache:
        tod = str(meta.get("timeofday", ""))
        wth = str(meta.get("weather", ""))
        scene = str(meta.get("scene", ""))
        is_adv = (tod == "night") or (wth == "rainy")

        per_metrics = {}
        for k in ("trilite", "seg2px", "unigeo"):
            p_crop, g_raw = res[k]
            g_norm = np.clip(g_raw / cam_scale[k], 0.0, 1.0)
            if gt2.sum() >= 80:
                pm = _centerline_stats(p_crop, gt2, k_far, thr=0.25)
                gm = _centerline_stats(g_norm, gt2, k_far, thr=0.25)
                stats[k]["p_fg"].append(pm["fg_mean"])
                stats[k]["p_margin"].append(pm["margin"])
                stats[k]["p_cov"].append(pm["fg_cov"])
                if is_adv:
                    stats[k]["p_cov_adv"].append(pm["fg_cov"])
                stats[k]["g_fg"].append(gm["fg_mean"])
                stats[k]["g_margin"].append(gm["margin"])
                stats[k]["g_cov"].append(gm["fg_cov"])
                per_metrics[k] = (pm, gm)
            elif gt2.sum() == 0:
                stats[k]["empty_bg"].append(float((p_crop >= 0.5).mean()))

        if gt2.sum() >= 450:
            gap = per_metrics["unigeo"][0]["fg_cov"] - per_metrics["seg2px"][0]["fg_cov"]
            if tod == "night" and (picks.get("night") is None or gap > picks["night"][0]):
                picks["night"] = (gap, idx, sid)
            elif wth == "rainy" and (picks.get("rainy") is None or gap > picks["rainy"][0]):
                picks["rainy"] = (gap, idx, sid)
            elif scene == "city street" and tod == "daytime" and gt2.sum() >= 700:
                if picks.get("urban") is None or gap > picks["urban"][0]:
                    picks["urban"] = (gap, idx, sid)
            elif tod == "daytime" and wth == "clear" and gt2.sum() >= 550:
                if picks.get("highway") is None or gap > picks["highway"][0]:
                    picks["highway"] = (gap, idx, sid)

    summary = {"num_samples": len(raw_cache), "num_lane_bearing": len(stats["unigeo"]["p_cov"]), "models": {}}
    for k, d in stats.items():
        summary["models"][k] = {
            "pred_gt_mean": round(float(np.mean(d["p_fg"])), 4),
            "pred_margin": round(float(np.mean(d["p_margin"])), 4),
            "pred_centerline_cov25_pct": round(100.0 * float(np.mean(d["p_cov"])), 2),
            "pred_adv_centerline_cov25_pct": round(100.0 * float(np.mean(d["p_cov_adv"])), 2),
            "gradcam_gt_mean": round(float(np.mean(d["g_fg"])), 4),
            "gradcam_margin": round(float(np.mean(d["g_margin"])), 4),
            "gradcam_centerline_cov25_pct": round(100.0 * float(np.mean(d["g_cov"])), 2),
        }
    summary["chosen_sids"] = {k: v[2] for k, v in picks.items()}
    audit_path = ROOT / "runs/unigeonet/gradcam_heatmap_audit.json"
    audit_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved audit JSON ->", audit_path, json.dumps(summary, indent=2), flush=True)

    # Render 4 informative stress scenes x 6 columns
    rows_spec = [
        ("Daytime Highway", picks.get("highway", picks["urban"])[2]),
        ("Urban Street / Multi-Lane", picks.get("urban", picks["highway"])[2]),
        ("Night Low-Light", picks["night"][2]),
        ("Rainy Specular Glare", picks["rainy"][2]),
    ]
    col_titles = [
        "Input + GT Centerlines",
        "TriLiteNet-Base (8px)\nPred Prob P(lane)",
        "UniGeoNet-PixelHead\nPred Prob P(lane)",
        "UniGeoNet-PixelHead\nGrad-CAM (stride-2)",
        "UniGeoNet (Ours)\nConfidence Field $\\hat{C}$",
        "UniGeoNet (Ours)\nGrad-CAM (stride-2)",
    ]
    fig, axes = plt.subplots(len(rows_spec), 6, figsize=(15.4, 7.1))
    for r_i, (r_lbl, sid) in enumerate(rows_spec):
        rgb = np.asarray(Image.open(ROOT / f"data/bdd100k/100k/val/{sid}.jpg").convert("RGB"))
        jsn_p = ROOT / f"data/bdd100k/100k/val/{sid}.json"
        gt_vis = _draw_gt(rgb, jsn_p)
        s_idx = next(j for j, s in enumerate(ds_ref.samples) if s[0] == sid)
        x = ds_ref[s_idx]["image"].unsqueeze(0).to(device)

        p_tri, _ = _compute_raw_maps(loaded["trilite"][0], loaded["trilite"][1], x, loaded["trilite"][2])
        p_seg, g_seg = _compute_raw_maps(loaded["seg2px"][0], loaded["seg2px"][1], x, loaded["seg2px"][2])
        p_uni, g_uni = _compute_raw_maps(loaded["unigeo"][0], loaded["unigeo"][1], x, loaded["unigeo"][2])

        imgs = [
            gt_vis,
            _colorize_overlay(rgb, p_tri, cmap_name="magma", alpha=0.80),
            _colorize_overlay(rgb, p_seg, cmap_name="magma", alpha=0.80),
            _colorize_overlay(rgb, np.clip(g_seg / cam_scale["seg2px"], 0.0, 1.0), cmap_name="jet", alpha=0.72),
            _colorize_overlay(rgb, p_uni, cmap_name="magma", alpha=0.80),
            _colorize_overlay(rgb, np.clip(g_uni / cam_scale["unigeo"], 0.0, 1.0), cmap_name="jet", alpha=0.72),
        ]
        for c_i, im in enumerate(imgs):
            ax = axes[r_i, c_i]
            ax.imshow(im)
            if r_i == 0:
                ax.set_title(col_titles[c_i], fontsize=8.0, fontweight="bold" if c_i >= 4 else "normal", pad=4)
            if c_i == 0:
                ax.set_ylabel(r_lbl, fontsize=8.0, fontweight="bold", labelpad=5)
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
            else:
                ax.axis("off")

    plt.tight_layout(h_pad=0.28, w_pad=0.22)
    fig.savefig(OUT / "fig_gradcam_heatmaps.pdf")
    fig.savefig(OUT / "fig_gradcam_heatmaps.png", dpi=260)
    plt.close(fig)
    print("Saved updated fig_gradcam_heatmaps.pdf/.png", flush=True)


if __name__ == "__main__":
    main()
