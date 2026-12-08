"""Profile RoadGraphFormer & UniPercepNet-S and evaluate UniPercepNet-S on BDD100K 100K val."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.flop_counter import FlopCounterMode

import datasets, losses, models  # noqa: F401
from core.config import load_config
from datasets import build_dataloader
from engine import COCOEvaluator
from models import build_model

_VEHICLE_CLS_IDS = {2, 3, 4, 5}


def _bench_model(
    model: torch.nn.Module, h: int, w: int, fp16: bool, warmup: int = 20, iters: int = 100
) -> tuple[float, float]:
    dev = torch.device("cuda")
    x = torch.randn(1, 3, h, w, device=dev)
    with torch.no_grad():
        for _ in range(warmup):
            with torch.amp.autocast("cuda", enabled=fp16, dtype=torch.float16):
                _ = model(x)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(iters):
            with torch.amp.autocast("cuda", enabled=fp16, dtype=torch.float16):
                _ = model(x)
        torch.cuda.synchronize(dev)
        dt = time.perf_counter() - t0
    return round(dt / iters * 1000.0, 2), round(iters / dt, 1)


def profile_models() -> list[dict[str, Any]]:
    specs = [
        ("RoadGraphFormer (MiT-B2 + ViG H/8)", "configs/roadgraphformer_base.yaml", 384, 640),
        ("UniPercepNet-S (RegNetX-4.0GF+SE+SAM)", "configs/unipercepnet_s_bdd10k.yaml", 384, 640),
        ("UniPercepNet-S (RegNetX-4.0GF+SE+SAM)", "configs/unipercepnet_s_bdd10k.yaml", 736, 1280),
    ]
    rows: list[dict[str, Any]] = []
    for name, cfg_p, h, w in specs:
        m = build_model(load_config(cfg_p).model).cuda().eval()
        params_m = round(sum(p.numel() for p in m.parameters()) / 1e6, 3)

        x_f = torch.randn(1, 3, h, w, device="cuda")
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            _ = m(x_f)
        gflops = round(fc.get_total_flops() / 1e9, 2)

        ms32, fps32 = _bench_model(m, h, w, fp16=False)
        ms16, fps16 = _bench_model(m, h, w, fp16=True)
        row = {
            "model": name,
            "input": f"{h}x{w}",
            "params_M": params_m,
            "gflops": gflops,
            "fp32_ms": ms32,
            "fp32_fps": fps32,
            "fp16_ms": ms16,
            "fp16_fps": fps16,
        }
        rows.append(row)
        print(f"[PROFILE] {json.dumps(row)}", flush=True)
        del m
        torch.cuda.empty_cache()

    out = Path(__file__).resolve().parents[2] / "runs/heavy_refs_profile.json"
    out.write_text(json.dumps(rows, indent=2) + "\n")
    return rows


def _filter_vehicle_targets(targets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for t in targets:
        lbl = t["labels"]
        keep = torch.zeros_like(lbl, dtype=torch.bool)
        for cid in _VEHICLE_CLS_IDS:
            keep |= lbl == cid
        out.append({"boxes": t["boxes"][keep], "labels": torch.zeros((int(keep.sum().item()),), dtype=lbl.dtype, device=lbl.device)})
    return out


def _filter_vehicle_proposals(proposals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for p in proposals:
        lbl = p["labels"]
        keep = torch.zeros_like(lbl, dtype=torch.bool)
        for cid in _VEHICLE_CLS_IDS:
            keep |= lbl == cid
        out.append(
            {
                "boxes": p["boxes"][keep],
                "labels": torch.zeros((int(keep.sum().item()),), dtype=lbl.dtype, device=lbl.device),
                "scores": p["scores"][keep],
            }
        )
    return out


@torch.no_grad()
def eval_unipercepnet_s_bdd100k() -> list[dict[str, Any]]:
    ckpt = "../runs/unipercepnet_s_bdd10k/best.pt"
    base_cfg = load_config("configs/unipercepnet_s_bdd10k.yaml")
    model = build_model(base_cfg.model).cuda().eval()
    st = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(st.get("model", st), strict=True)

    results: list[dict[str, Any]] = []
    for h, w, bs in [(384, 640, 16), (736, 1280, 8)]:
        ds_cfg = load_config(
            "configs/trilitenet_bdd100k_base.yaml",
            overrides=[
                f"dataset.val.params.image_size=[{h},{w}]",
                "dataset.val.params.tasks=[det]",
                "dataset.val.params.resize_mode=keep_aspect_pad",
                "dataset.val.params.pad_tb=null",
                "dataset.val.params.bgr_order=true",
                "dataset.val.params.imagenet_norm=true",
                "dataset.val.params.det_class_mode=bdd8",
                "dataset.val.params.flip_prob=0.0",
                "dataset.num_workers=4",
            ],
        ).dataset
        loader = build_dataloader(ds_cfg, split="val", expected_tasks=("det",), batch_size_override=bs)

        ev_bdd8 = COCOEvaluator(iou_types=("bbox",), score_thr=0.05, rescale_to_ori=True, max_dets=100)
        ev_veh = COCOEvaluator(iou_types=("bbox",), score_thr=0.05, rescale_to_ori=True, max_dets=100)

        for batch in loader:
            images = batch.images.cuda(non_blocking=True)
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.float16):
                outputs = model(images)
            det_out = outputs["det"]
            gt_list = batch.targets["det"]
            ev_bdd8.update(det_out, gt_list, meta=batch.meta)
            veh_out = {"proposals": _filter_vehicle_proposals(det_out["proposals"])}
            veh_gt = _filter_vehicle_targets(gt_list)
            ev_veh.update(veh_out, veh_gt, meta=batch.meta)

        row = {
            "model": "UniPercepNet-S",
            "input": f"{h}x{w}",
            "split": "bdd100k_100k_val_9996",
            "bdd8": ev_bdd8.compute(),
            "vehicle": ev_veh.compute(),
        }
        results.append(row)
        print(f"[EVAL BDD100K 100K] {json.dumps(row)}", flush=True)

    out = Path(__file__).resolve().parents[2] / "runs/unipercepnet_s_bdd100k_eval.json"
    out.write_text(json.dumps(results, indent=2) + "\n")
    return results


if __name__ == "__main__":
    profile_models()
    eval_unipercepnet_s_bdd100k()
