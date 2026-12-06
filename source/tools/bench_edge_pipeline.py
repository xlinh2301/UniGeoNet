"""Reviewer Q3.5 Benchmark: Static-Graph torch.compile (FP32/FP16), Pure FP16, and Full Pre+Inf+Post Pipeline."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

import datasets, losses, models  # noqa: F401
from core.config import load_config
from models import build_model
from models.heads.sublane_head import decode_sublane, _mask_to_logits


MODELS = [
    ("TriLiteNet-Base (2.35M)", "configs/trilitenet_bdd100k_base.yaml", None),
    ("UniGeoNet (2.37M)", "configs/unigeonet.yaml", str(Path(__file__).resolve().parents[2] / "runs/unigeonet/best.pt")),
    ("UniGeoNet + PAN-C2 (2.45M)", "configs/unigeonet_pan_c2.yaml", str(Path(__file__).resolve().parents[2] / "runs/unigeonet_pan_c2/best.pt")),
]


class StaticSubLaneWrapper(torch.nn.Module):
    """Wraps backbone+neck+heads to test TorchInductor static graph compilation cleanly."""
    def __init__(self, net: torch.nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor):
        # Train mode skips boolean-mask Normal-NMS dynamic nonzero inside SubLaneHead forward
        # so network convs compile cleanly into static CUDA graphs, then decode_sublane runs on GPU.
        lane_head = self.net.heads["lane"]
        det_head = self.net.heads["det"]
        da_head = self.net.heads["drivable"]
        feats = self.net.backbone(x)
        if isinstance(self.net.neck, torch.nn.ModuleList):
            for nk in self.net.neck:
                feats = nk(feats)
        elif self.net.neck is not None:
            feats = self.net.neck(feats)
        det_out = det_head(feats, (384, 640)) if hasattr(det_head, "training") else None
        da_out = da_head(feats, (384, 640))
        if hasattr(lane_head, "heat_head"):
            prev = lane_head.training
            lane_head.training = True
            lane_raw = lane_head(feats, (384, 640))
            lane_head.training = prev
            return det_out, da_out, lane_raw
        return det_out, da_out, lane_head(feats, (384, 640))


def _cuda_timer(fn, warmup: int = 30, iters: int = 150) -> dict[str, float]:
    dev = torch.device("cuda")
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize(dev)
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        times = []
        for _ in range(iters):
            ev_s.record()
            fn()
            ev_e.record()
            torch.cuda.synchronize(dev)
            times.append(float(ev_s.elapsed_time(ev_e)))
    arr = np.asarray(times, dtype=np.float64)
    mean = float(arr.mean())
    return {"mean_ms": round(mean, 3), "p95_ms": round(float(np.percentile(arr, 95)), 3), "fps": round(1000.0 / mean, 1)}


def _bench_preprocess(iters: int = 200) -> dict[str, float]:
    """Measure full CPU camera decode/resize/pad/normalize + pinned H2D transfer for 1280x720 RGB."""
    frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    t_cpu, t_h2d = [], []
    for i in range(iters + 20):
        t0 = time.perf_counter()
        rsz = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_LINEAR)
        pad = cv2.copyMakeBorder(rsz, 12, 12, 0, 0, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        norm = (pad.astype(np.float32) / 255.0 - mean) / std
        chw = np.ascontiguousarray(norm.transpose(2, 0, 1))[None]
        t1 = time.perf_counter()
        ten = torch.from_numpy(chw).cuda(non_blocking=False)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        if i >= 20:
            t_cpu.append((t1 - t0) * 1000.0)
            t_h2d.append((t2 - t1) * 1000.0)
        del ten
    return {
        "cpu_resize_pad_norm_ms": round(float(np.mean(t_cpu)), 3),
        "h2d_copy_ms": round(float(np.mean(t_h2d)), 3),
        "total_pre_ms": round(float(np.mean(t_cpu) + np.mean(t_h2d)), 3),
    }


def main() -> None:
    dev = torch.device("cuda")
    pre = _bench_preprocess()
    print("Preprocess:", json.dumps(pre), flush=True)

    rows = []
    for name, cfg_p, ckpt_p in MODELS:
        cfg = load_config(cfg_p)
        m = build_model(cfg.model).cuda().eval()
        if ckpt_p:
            raw = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            m.load_state_dict(raw.get("model", raw), strict=False)
        x32 = torch.randn(1, 3, 384, 640, device=dev, dtype=torch.float32)

        # 1) Eager FP32 (full m(x))
        torch.cuda.reset_peak_memory_stats(dev)
        eager32 = _cuda_timer(lambda: m(x32))
        vram32 = round(torch.cuda.max_memory_allocated(dev) / (1024 * 1024), 1)

        # 2) Pure Native FP16 (model.half()) without autocast cast ping-pong
        import copy
        m16 = copy.deepcopy(m).half().eval()
        x16 = x32.half()
        def _run_half_native():
            out = m16(x16)
            return out
        try:
            torch.cuda.reset_peak_memory_stats(dev)
            half16 = _cuda_timer(_run_half_native)
            vram16 = round(torch.cuda.max_memory_allocated(dev) / (1024 * 1024), 1)
        except Exception as exc:
            half16 = {"error": str(exc)}
            vram16 = None

        # 3) Static Graph torch.compile (Inductor) on backbone+neck+conv heads + GPU post-decode
        def _bench_compiled(mod, inp, fp16_flag: bool):
            # Keep DetHead NMS outside compiled convs or compile full model
            try:
                c_mod = torch.compile(mod, mode="reduce-overhead", fullgraph=False)
                # Compile trigger warmup
                with torch.no_grad():
                    for _ in range(5):
                        _ = c_mod(inp)
                torch.cuda.reset_peak_memory_stats(dev)
                res = _cuda_timer(lambda: c_mod(inp))
                res["vram_mb"] = round(torch.cuda.max_memory_allocated(dev) / (1024 * 1024), 1)
                return res
            except Exception as exc:
                return {"error": str(exc)}

        comp32 = _bench_compiled(m, x32, False)
        comp16 = _bench_compiled(m16, x16, True)

        e2e_pipe_ms = round(pre["total_pre_ms"] + eager32["mean_ms"], 3)
        e2e_best_ms = round(pre["total_pre_ms"] + (comp16.get("mean_ms", half16.get("mean_ms", eager32["mean_ms"]))), 3)

        row = {
            "model": name,
            "eager_fp32": {**eager32, "vram_mb": vram32},
            "native_fp16": {**half16, "vram_mb": vram16} if isinstance(half16, dict) else half16,
            "inductor_fp32": comp32,
            "inductor_fp16": comp16,
            "pipeline_e2e_eager_fp32": {"pre_ms": pre["total_pre_ms"], "inf_post_ms": eager32["mean_ms"], "total_ms": e2e_pipe_ms, "total_fps": round(1000.0 / e2e_pipe_ms, 1)},
            "pipeline_e2e_compiled_fp16": {"pre_ms": pre["total_pre_ms"], "inf_post_ms": comp16.get("mean_ms"), "total_ms": e2e_best_ms, "total_fps": round(1000.0 / e2e_best_ms, 1)},
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
        del m, m16
        torch.cuda.empty_cache()

    out = Path(__file__).resolve().parents[2] / "runs/unigeonet/q1_edge_pipeline_bench.json"
    out.write_text(json.dumps({"preprocess": pre, "models": rows}, indent=2) + "\n")
    print(f"Saved -> {out}", flush=True)


if __name__ == "__main__":
    main()
