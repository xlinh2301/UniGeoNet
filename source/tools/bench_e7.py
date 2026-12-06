"""E7 Benchmark: Params, GFLOPs, and FP32/FP16 GPU latency/FPS across SubGeo-MTL variants."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

import datasets, losses, models  # noqa: F401
from core.config import load_config
from models import build_model


SPECS = [
    ("TriLiteNet-base", "configs/trilitenet_bdd100k_base.yaml", 384, 640),
    ("UniGeoNet (3 ep)", "configs/unigeonet_3ep.yaml", 384, 640),
    ("UniGeoNet (Base Mixer)", "configs/unigeonet_mixer.yaml", 384, 640),
    ("UniGeoNet + Mixer", "configs/unigeonet_mixer.yaml", 384, 640),
    ("UniGeoNet + DWConv", "configs/unigeonet_dwconv.yaml", 384, 640),
    ("UniGeoNet + PAN-C2 (2.45M)", "configs/unigeonet_pan_c2.yaml", 384, 640),
    ("UniGeoNet + Dual + Mixer", "configs/unigeonet_dual_mixer.yaml", 384, 640),
    ("UniGeoNet + Mixer (HiRes 448x768)", "configs/unigeonet_mixer_hires.yaml", 448, 768),
]


def _bench(model: torch.nn.Module, h: int, w: int, fp16: bool, warmup: int = 20, iters: int = 100) -> tuple[float, float]:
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


def main() -> None:
    rows = []
    for name, cfg_p, h, w in SPECS:
        m = build_model(load_config(cfg_p).model).cuda().eval()
        params_m = round(sum(p.numel() for p in m.parameters()) / 1e6, 3)

        x_cpu = torch.randn(1, 3, h, w, device="cuda")
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            _ = m(x_cpu)
        gflops = round(fc.get_total_flops() / 1e9, 2)

        ms32, fps32 = _bench(m, h, w, fp16=False)
        ms16, fps16 = _bench(m, h, w, fp16=True)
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
        print(json.dumps(row), flush=True)
        del m
        torch.cuda.empty_cache()

    out = Path(__file__).resolve().parents[2] / "runs/unigeonet/e7_benchmark.json"
    out.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
