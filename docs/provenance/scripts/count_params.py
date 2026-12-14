#!/usr/bin/env python3
"""Count parameters (per top-level module) and FLOPs (torch FlopCounterMode, same as tools/bench_q1_latency.py)
for the configs behind the paper's architecture numbers. CPU only, no weights loaded.
Run from source/:  PYTHONPATH=. python ../docs/provenance/scripts/count_params.py > ../docs/provenance/param_counts.json
(inside the MLR_LinhNX container, e.g. via tools/run_in_mlr.sh, CUDA_VISIBLE_DEVICES='')."""
import json, sys, torch
from torch.utils.flop_counter import FlopCounterMode
import datasets, losses, models  # noqa: F401
from core.config import load_config
from models import build_model
CFGS = {
  'UniGeoNet canonical (sublane_s2_e1_samebudget)': 'configs/sublane_s2_e1_samebudget.yaml',
  'UniGeoNet canonical (unigeonet.yaml)': 'configs/unigeonet.yaml',
  'UniGeoNet-S1': 'configs/sublane_s1_sublane.yaml',
  'UniGeoNet-S1 stride4': 'configs/sublane_s1_abl_stride4.yaml',
  'UniGeoNet-Dual': 'configs/sublane_mtl_dual.yaml',
  'UniGeoNet-1T': 'configs/sublane_culane_1task.yaml',
  'PixelHead (seg2px_s2skips)': 'configs/abl_seg2px_s2skips.yaml',
  'TriLiteNet-Base': 'configs/trilitenet_bdd100k_base.yaml',
  'TriLiteNet-Small': 'configs/trilitenet_bdd100k_small.yaml',
  'TriLiteNet-Nano': 'configs/trilitenet_bdd100k_nano.yaml',
  'TwinLiteNet+-Medium': 'configs/twinlitenet_plus_bdd100k_medium.yaml',
  'TwinLiteNet+-Large': 'configs/twinlitenet_plus_bdd100k_large.yaml',
  'TwinMixing-Large': 'configs/twinmixing_bdd100k_large.yaml',
  'HSCM-Lane-S': 'configs/hscm_lane_bdd100k.yaml',
  'LaneAF-MTL': 'configs/abl_laneaf_mtl.yaml',
  'RoadGraphFormer': 'configs/roadgraphformer_bdd100k_8px.yaml',
}
out = {}
for k, c in CFGS.items():
    try:
        cfg = load_config(c); m = build_model(cfg.model).eval()
        n = lambda mod: sum(p.numel() for p in mod.parameters())
        d = {'total': n(m)}
        for name, sub in m.named_children():
            if isinstance(sub, torch.nn.ModuleDict) or isinstance(sub, torch.nn.ModuleList):
                for kk, vv in sub.named_children(): d[f'{name}.{kk}'] = n(vv)
            else: d[name] = n(sub)
        x = torch.randn(1, 3, 384, 640)
        with torch.no_grad(), FlopCounterMode(display=False) as fc: m(x)
        d['gflops_flopcounter_total'] = fc.get_total_flops() / 1e9
        out[k] = d
    except Exception as e:
        out[k] = {'error': repr(e)[:300]}
print(json.dumps(out, indent=1))
