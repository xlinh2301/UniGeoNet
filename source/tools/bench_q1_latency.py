"""Phase 3 Q1 Benchmark: Clean batch=1 Mean/P50/P95 Latency, Peak VRAM, FP32/FP16 size & Module Breakdown."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

import datasets, losses, models  # noqa: F401
from core.config import load_config
from models import build_model
from models.heads.sublane_head import decode_sublane

SPECS = [
    ("TwinMixing-Large (Public, 2T)", "configs/twinmixing_bdd100k_large.yaml", 384, 640),
    ("TwinLiteNet+-Large (Public, 2T)", "configs/twinlitenet_plus_bdd100k_large.yaml", 384, 640),
    ("TriLiteNet-Nano (Public, 3T)", "configs/trilitenet_bdd100k_base.yaml|model.backbone.params.variant=tiny", 384, 640),
    ("TriLiteNet-Small (Public, 3T)", "configs/trilitenet_bdd100k_base.yaml|model.backbone.params.variant=small", 384, 640),
    ("TriLiteNet-Base (Public, 3T)", "configs/trilitenet_bdd100k_base.yaml", 384, 640),
    ("UniGeoNet (Canonical, 3T)", "configs/unigeonet.yaml", 384, 640),
    ("UniGeoNet + PAN-C2 (3T)", "configs/unigeonet_pan_c2.yaml", 384, 640),
    ("UniGeoNet + Mixer (3T)", "configs/unigeonet_mixer.yaml", 384, 640),
]


def _load_cfg(spec_cfg: str):
    if "|" in spec_cfg:
        cfg_p, ov = spec_cfg.split("|", 1)
        return load_config(cfg_p, overrides=ov.split(","))
    return load_config(spec_cfg)


def _time_iters(fn, warmup: int = 30, iters: int = 200) -> list[float]:
    dev = torch.device("cuda")
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize(dev)
        times_ms = []
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        for _ in range(iters):
            ev_s.record()
            fn()
            ev_e.record()
            torch.cuda.synchronize(dev)
            times_ms.append(float(ev_s.elapsed_time(ev_e)))
    return times_ms


def _summarize_times(times_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(times_ms, dtype=np.float64)
    mean = float(arr.mean())
    return {
        "mean_ms": round(mean, 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "fps": round(1000.0 / max(1e-6, mean), 1),
    }


def _module_breakdown(model: torch.nn.Module, h: int, w: int, fp16: bool) -> dict[str, dict[str, float]]:
    dev = torch.device("cuda")
    x = torch.randn(1, 3, h, w, device=dev)
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=fp16, dtype=torch.float16):
        feats_bb = model.backbone(x)
        feats_caam = model.neck[0](feats_bb)
        feats_pan = model.neck[1](feats_caam)
        lane_head = model.heads["lane"]
        lane_head.train(True)
        raw_lane = lane_head(feats_pan, (h, w))
        lane_head.train(False)
        heat_sig = raw_lane["heat_logits"].sigmoid()
        off = raw_lane["offset"]
        direc = raw_lane["direction"]

    def run_bb():
        with torch.amp.autocast("cuda", enabled=fp16, dtype=torch.float16):
            return model.backbone(x)

    def run_caam():
        with torch.amp.autocast("cuda", enabled=fp16, dtype=torch.float16):
            return model.neck[0](feats_bb)

    def run_pan():
        with torch.amp.autocast("cuda", enabled=fp16, dtype=torch.float16):
            return model.neck[1](feats_caam)

    def run_det():
        with torch.amp.autocast("cuda", enabled=fp16, dtype=torch.float16):
            return model.heads["det"](feats_pan, (h, w))

    def run_da():
        with torch.amp.autocast("cuda", enabled=fp16, dtype=torch.float16):
            return model.heads["drivable"](feats_pan, (h, w))

    def run_sublane_conv():
        lane_head.train(True)
        with torch.amp.autocast("cuda", enabled=fp16, dtype=torch.float16):
            o = lane_head(feats_pan, (h, w))
        lane_head.train(False)
        return o

    def run_normal_nms_render():
        return decode_sublane(heat_sig, off, direc, lane_head.stride, (h, w), (2.5,), thr=0.55, nms="normal")

    def run_e2e_full():
        with torch.amp.autocast("cuda", enabled=fp16, dtype=torch.float16):
            return model(x)

    parts = {
        "backbone": _summarize_times(_time_iters(run_bb)),
        "neck_caam": _summarize_times(_time_iters(run_caam)),
        "neck_spppan": _summarize_times(_time_iters(run_pan)),
        "head_det_nms": _summarize_times(_time_iters(run_det)),
        "head_da": _summarize_times(_time_iters(run_da)),
        "head_sublane_conv": _summarize_times(_time_iters(run_sublane_conv)),
        "decode_normal_nms_render": _summarize_times(_time_iters(run_normal_nms_render)),
        "end_to_end_forward": _summarize_times(_time_iters(run_e2e_full)),
    }
    return parts


def main() -> None:
    dev = torch.device("cuda")
    rows = []
    for name, spec_cfg, h, w in SPECS:
        m = build_model(_load_cfg(spec_cfg).model).cuda().eval()
        n_params = sum(p.numel() for p in m.parameters())
        params_m = round(n_params / 1e6, 3)
        fp32_mb = round(n_params * 4 / (1024 * 1024), 2)
        fp16_mb = round(n_params * 2 / (1024 * 1024), 2)

        x = torch.randn(1, 3, h, w, device=dev)
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            _ = m(x)
        gflops = round(fc.get_total_flops() / 1e9, 2)

        torch.cuda.reset_peak_memory_stats(dev)
        s32 = _summarize_times(_time_iters(lambda: m(x)))
        vram32_mb = round(torch.cuda.max_memory_allocated(dev) / (1024 * 1024), 1)

        torch.cuda.reset_peak_memory_stats(dev)
        def _run16():
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.float16):
                return m(x)
        s16 = _summarize_times(_time_iters(_run16))
        vram16_mb = round(torch.cuda.max_memory_allocated(dev) / (1024 * 1024), 1)

        row = {
            "model": name,
            "input": f"{h}x{w}",
            "params_M": params_m,
            "gflops": gflops,
            "ckpt_fp32_mb": fp32_mb,
            "ckpt_fp16_mb": fp16_mb,
            "vram_fp32_mb": vram32_mb,
            "vram_fp16_mb": vram16_mb,
            "fp32": s32,
            "fp16": s16,
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
        del m
        torch.cuda.empty_cache()

    sub_m = build_model(_load_cfg("configs/unigeonet.yaml").model).cuda().eval()
    breakdown = {
        "fp32": _module_breakdown(sub_m, 384, 640, fp16=False),
        "fp16": _module_breakdown(sub_m, 384, 640, fp16=True),
    }
    del sub_m
    torch.cuda.empty_cache()

    out = Path(__file__).resolve().parents[2] / "runs/unigeonet/q1_latency_benchmark.json"
    out.write_text(json.dumps({"models": rows, "sublane_mtl_breakdown": breakdown}, indent=2) + "\n")
    print("Breakdown FP32:", json.dumps(breakdown["fp32"], indent=1), flush=True)
    print(f"Saved -> {out}", flush=True)


if __name__ == "__main__":
    main()
