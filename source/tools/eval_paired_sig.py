"""Paired per-image statistical significance (Wilcoxon, paired t-test, 95% bootstrap CI) on BDD100K Val."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

import datasets, losses, models  # noqa: F401
from core.config import load_config
from datasets import build_dataloader
from models import build_model
from models.heads.sublane_head import decode_sublane
from models.paper_checkpoints import load_paper_checkpoint


@torch.no_grad()
def _collect_per_image_iou(
    cfg_p: str,
    ckpt_p: str,
    mode: str,
    thr2: float,
    param2: float,
    thr8: float,
    param8: float,
    batch_size: int = 16,
    max_imgs: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    cfg = load_config(cfg_p, overrides=["dataset.val.params.max_samples=null", "dataset.val.params.lane_mask8=true"])
    model = build_model(cfg.model).cuda().eval()
    if mode == "auto":
        load_paper_checkpoint(model, ckpt_p, family="auto", strict=False)
    else:
        raw = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        model.load_state_dict(raw.get("model", raw), strict=False)

    dl = build_dataloader(cfg.dataset, split="val", expected_tasks=("lane",), batch_size_override=batch_size)
    ious2, ious8 = [], []
    is_geo = mode == "geo"
    for b in dl:
        imgs = b.images.cuda()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(imgs)["lane"]
        tl = b.targets["lane"]
        gt2 = (tl["mask"] if isinstance(tl, dict) else tl)[..., 12:-12, :].cuda() >= 0.5
        gt8 = tl["mask8"][..., 12:-12, :].cuda() >= 0.5
        if is_geo:
            p2 = decode_sublane(out["heat_logits"].sigmoid(), out["offset"], out["direction"], 2, (384, 640), [float(param2)], thr=float(thr2), nms="normal")[float(param2)][..., 12:-12, :]
            p8 = decode_sublane(out["heat_logits"].sigmoid(), out["offset"], out["direction"], 2, (384, 640), [float(param8)], thr=float(thr8), nms="normal")[float(param8)][..., 12:-12, :]
        else:
            lg = out["logits"].float()
            prob = lg.softmax(1)[:, 1:2] if lg.shape[1] == 2 else torch.sigmoid(lg)
            def _mk(t, d):
                pb = (prob >= float(t)).float()
                if int(d) > 0:
                    pb = F.max_pool2d(pb, 2 * int(d) + 1, 1, int(d))
                return pb.bool()[..., 12:-12, :]
            p2, p8 = _mk(thr2, param2), _mk(thr8, param8)

        # Per-image IoU over frames containing >=1 GT lane pixel (valid lane frames)
        for bi in range(imgs.shape[0]):
            g2, g8 = gt2[bi], gt8[bi]
            if not g2.any():
                ious2.append(np.nan)
                ious8.append(np.nan)
                continue
            pr2, pr8 = p2[bi], p8[bi]
            tp2 = float((pr2 & g2).sum())
            un2 = float((pr2 | g2).sum())
            tp8 = float((pr8 & g8).sum())
            un8 = float((pr8 | g8).sum())
            ious2.append(tp2 / max(1.0, un2))
            ious8.append(tp8 / max(1.0, un8))
        if max_imgs > 0 and len(ious2) >= max_imgs:
            break

    del model
    torch.cuda.empty_cache()
    return np.asarray(ious2[: max_imgs or None], dtype=np.float64), np.asarray(ious8[: max_imgs or None], dtype=np.float64)


def _compare(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict:
    valid = ~np.isnan(a) & ~np.isnan(b)
    va, vb = a[valid], b[valid]
    diff = va - vb
    t_res = stats.ttest_rel(va, vb)
    w_res = stats.wilcoxon(diff, alternative="greater")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    sd_diff = float(diff.std(ddof=1))
    cohen_dz = float(diff.mean()) / max(1e-12, sd_diff)
    nz = diff[diff != 0.0]
    rank_biserial = float((nz > 0).sum() - (nz < 0).sum()) / max(1.0, float(len(nz)))
    return {
        "n_valid_frames": int(len(diff)),
        "mean_a": round(float(va.mean()), 5),
        "mean_b": round(float(vb.mean()), 5),
        "mean_diff": round(float(diff.mean()), 5),
        "sd_diff": round(sd_diff, 5),
        "cohen_dz": round(cohen_dz, 3),
        "rank_biserial_r": round(rank_biserial, 3),
        "ci95_diff": [round(float(ci_lo), 5), round(float(ci_hi), 5)],
        "win_rate_pct": round(float((diff > 0).mean() * 100.0), 2),
        "ttest_p": float(t_res.pvalue),
        "wilcoxon_p": float(w_res.pvalue),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "runs/unigeonet/q1_paired_sig.json"))
    p.add_argument("--max-imgs", type=int, default=0)
    args = p.parse_args()

    s42_2, s42_8 = _collect_per_image_iou(
        "configs/unigeonet.yaml",
        str(Path(__file__).resolve().parents[2] / "runs/unigeonet/best.pt"),
        "geo", 0.55, 2.5, 0.55, 6.0, max_imgs=args.max_imgs,
    )
    base_2, base_8 = _collect_per_image_iou(
        "configs/trilitenet_bdd100k_base.yaml",
        str(Path(__file__).resolve().parents[2] / "checkpoints/trilitenet/base.pth"),
        "auto", 0.50, 0, 0.50, 0, max_imgs=args.max_imgs,
    )
    seg2_2, seg2_8 = _collect_per_image_iou(
        "configs/trilitenet_2px.yaml",
        str(Path(__file__).resolve().parents[2] / "runs/trilitenet_2px/best.pt"),
        "seg", 0.50, 0, 0.50, 3, max_imgs=args.max_imgs,
    )

    report = {
        "iou2_vs_TriLiteNet_Base": _compare(s42_2, base_2),
        "iou8_vs_TriLiteNet_Base": _compare(s42_8, base_8),
        "iou2_vs_TriLiteNet_S2_2px": _compare(s42_2, seg2_2),
        "iou8_vs_TriLiteNet_S2_2px": _compare(s42_8, seg2_8),
    }
    print(json.dumps(report, indent=2), flush=True)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
