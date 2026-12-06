"""Phase 4 Empirical Width-Invariance Evaluation: IoU@2px & IoU@8px across w in [1.5..8.0]."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

import datasets, losses, models  # noqa: F401
from core.config import load_config
from datasets import build_dataloader
from models import build_model
from models.heads.sublane_head import decode_sublane
from models.paper_checkpoints import load_paper_checkpoint


WIDTHS = [1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
DILS = [0, 1, 2, 3, 4]


def _eval_model(name: str, cfg_p: str, ckpt_p: str, mode: str, n_imgs: int = 1000) -> dict:
    cfg = load_config(cfg_p, overrides=["dataset.val.params.max_samples=null", "dataset.val.params.lane_mask8=true"])
    model = build_model(cfg.model).cuda().eval()
    if mode == "auto":
        load_paper_checkpoint(model, ckpt_p, family="auto", strict=False)
    else:
        raw = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        model.load_state_dict(raw.get("model", raw), strict=False)
    dl = build_dataloader(cfg.dataset, split="val", expected_tasks=tuple(cfg.model.heads.keys()), batch_size_override=16)

    is_geo = mode == "geo"
    keys = WIDTHS if is_geo else DILS
    s2 = {k: [0, 0, 0] for k in keys}
    s8 = {k: [0, 0, 0] for k in keys}
    seen = 0
    with torch.no_grad():
        for b in dl:
            imgs = b.images.cuda()
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(imgs)["lane"]
            tl = b.targets["lane"]
            gt2 = (tl["mask"] if isinstance(tl, dict) else tl)[..., 12:-12, :].cuda() >= 0.5
            gt8 = tl["mask8"][..., 12:-12, :].cuda() >= 0.5
            if is_geo:
                rendered = decode_sublane(
                    out["heat_logits"].sigmoid(), out["offset"], out["direction"],
                    2, (384, 640), WIDTHS, thr=0.55, nms="normal",
                )
                for w in WIDTHS:
                    pb = rendered[w][..., 12:-12, :]
                    s2[w][0] += int((pb & gt2).sum()); s2[w][1] += int((pb & ~gt2).sum()); s2[w][2] += int((~pb & gt2).sum())
                    s8[w][0] += int((pb & gt8).sum()); s8[w][1] += int((pb & ~gt8).sum()); s8[w][2] += int((~pb & gt8).sum())
            else:
                lg = out["logits"].float()
                prob = lg.softmax(1)[:, 1:2] if lg.shape[1] == 2 else torch.sigmoid(lg)
                for d in DILS:
                    pb = (prob >= 0.5).float()
                    if d > 0:
                        pb = F.max_pool2d(pb, 2 * d + 1, 1, d)
                    pb = pb.bool()[..., 12:-12, :]
                    s2[d][0] += int((pb & gt2).sum()); s2[d][1] += int((pb & ~gt2).sum()); s2[d][2] += int((~pb & gt2).sum())
                    s8[d][0] += int((pb & gt8).sum()); s8[d][1] += int((pb & ~gt8).sum()); s8[d][2] += int((~pb & gt8).sum())
            seen += imgs.shape[0]
            if seen >= n_imgs:
                break

    def _iou(v):
        return round(v[0] / max(1, v[0] + v[1] + v[2]), 4)

    res = {
        "model": name,
        "type": "sublane_width" if is_geo else "pixel_dilation_radius",
        "n_imgs": seen,
        "iou_2px": {str(k): _iou(s2[k]) for k in keys},
        "iou_8px": {str(k): _iou(s8[k]) for k in keys},
    }
    print(json.dumps(res), flush=True)
    del model
    torch.cuda.empty_cache()
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n-imgs", type=int, default=1000)
    p.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "runs/unigeonet/q1_width_invariance.json"))
    args = p.parse_args()

    out = [
        _eval_model("UniGeoNet (Canonical, 2.37M)", "configs/unigeonet.yaml",
                    str(Path(__file__).resolve().parents[2] / "runs/unigeonet/best.pt"), "geo", args.n_imgs),
        _eval_model("TriLiteNet-Base (2.35M, 8px)", "configs/trilitenet_bdd100k_base.yaml",
                    str(Path(__file__).resolve().parents[2] / "checkpoints/trilitenet/base.pth"), "auto", args.n_imgs),
        _eval_model("TriLiteNet-2px (2.35M)", "configs/trilitenet_2px.yaml",
                    str(Path(__file__).resolve().parents[2] / "runs/trilitenet_2px/best.pt"), "seg", args.n_imgs),
    ]
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"results": out}, indent=2) + "\n")
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
