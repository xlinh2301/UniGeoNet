"""Render BDD100K lane_mark masks from a Scalabel JSON (works around to_mask CLI's to_coco
argparse that rejects -m lane_mark). usage: bdd_lanemark_masks.py <in.json> <out_dir> [nproc]"""
import os, sys
os.environ["QT_QPA_PLATFORM"] = "offscreen"
from scalabel.label.io import load
from bdd100k.common.utils import load_bdd100k_config
from bdd100k.label.to_mask import lanemark_to_masks
inp, out = sys.argv[1], sys.argv[2]; nproc = int(sys.argv[3]) if len(sys.argv) > 3 else 8
import json, tempfile
from scalabel.label.typing import Frame, Label, Poly2D
def fill(d, model):
    for k in getattr(model, "model_fields", None) or model.__fields__:
        d.setdefault(k, None)
    return d
raw = json.load(open(inp))
for f in raw:
    fill(f, Frame)
    for lb in f["labels"] or []:
        fill(lb, Label)
        for p in lb["poly2d"] or []:
            fill(p, Poly2D)
tmp = inp.replace(".json", "_filled.json"); json.dump(raw, open(tmp, "w"))
ds = load(tmp, nproc)
cfg = load_bdd100k_config("lane_mark")
lanemark_to_masks(ds.frames, out, cfg.scalabel, nproc)
print("done", len(ds.frames), "frames ->", out)
