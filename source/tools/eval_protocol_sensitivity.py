"""Sensitivity audit of BDD100K 2px evaluation protocol: GT thickness sweep (1..8 px), LINE_8 vs LINE_AA, and Zhang vs Lee skeletonizers."""
from __future__ import annotations

import copy
import datetime as _dt
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from skimage.morphology import skeletonize

import datasets, losses, models  # noqa: F401
from core.config import load_config
from datasets import build_dataloader
from datasets.sublane_targets import load_lane_polylines, transform_polylines
from models import build_model
from models.heads.sublane_head import decode_sublane
from models.paper_checkpoints import load_paper_checkpoint

ROOT = Path(__file__).resolve().parents[2]
THICKNESSES = (1, 2, 3, 4, 8)
TAUS = (1.0, 2.0, 4.0)


def _render_polys(polys: list[np.ndarray], h: int, w: int, thickness: int, line_type: int) -> np.ndarray:
    canvas = np.zeros((h, w), dtype=np.uint8)
    for p in polys:
        if len(p) < 2:
            continue
        pts = np.round(p).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [pts], False, 255, thickness=thickness, lineType=line_type)
    return canvas >= 128


def _worker_frame(args: tuple[np.ndarray, list[np.ndarray], np.ndarray]) -> dict[str, Any]:
    pred2, polys_net, gt2_disk = args
    h, w = pred2.shape
    out: dict[str, Any] = {}

    # 1) IoU sensitivity across vector-rendered GT thickness & LINE_8 vs LINE_AA
    for lt_name, lt in (("line8", cv2.LINE_8), ("lineaa", cv2.LINE_AA)):
        for th in THICKNESSES:
            gt = _render_polys(polys_net, h, w, th, lt)
            inter = int((pred2 & gt).sum())
            union = int((pred2 | gt).sum())
            out[f"iou_{lt_name}_t{th}"] = [inter, union]

    # 2) Skeletonizer sensitivity (Zhang-Suen vs Lee) across Chamfer tolerances
    for sk_m in ("zhang", "lee"):
        g_sk = skeletonize(gt2_disk, method=sk_m) if gt2_disk.any() else gt2_disk
        p_sk = skeletonize(pred2, method=sk_m) if pred2.any() else pred2
        ng, np_ = int(g_sk.sum()), int(p_sk.sum())
        if ng == 0 or np_ == 0:
            for t in TAUS:
                out[f"cf_{sk_m}_t{t}"] = [0, np_, 0, ng]
        else:
            dt_g = cv2.distanceTransform((~g_sk).astype(np.uint8), cv2.DIST_L2, 3)
            dt_p = cv2.distanceTransform((~p_sk).astype(np.uint8), cv2.DIST_L2, 3)
            d_p2g = dt_g[p_sk]
            d_g2p = dt_p[g_sk]
            for t in TAUS:
                out[f"cf_{sk_m}_t{t}"] = [int((d_p2g <= t).sum()), np_, int((d_g2p <= t).sum()), ng]
    return out


def _eval_one(name: str, cfg_p: str, ckpt_p: str, paper_fam: str | None, mode: str,
              thr: float, param: float, n_imgs: int = 2000, pool: ProcessPoolExecutor | None = None) -> dict[str, Any]:
    dev = torch.device("cuda")
    cfg = load_config(cfg_p, overrides=["dataset.val.params.max_samples=null", "dataset.val.params.lane_mask8=true"])
    cfg.dataset.test = copy.deepcopy(cfg.dataset.val)
    cfg.dataset.test.params["split"] = "test"
    cfg.dataset.test.params["max_samples"] = n_imgs
    loader = build_dataloader(cfg.dataset, split="test", expected_tasks=("lane",), batch_size_override=16)

    m = build_model(cfg.model).to(dev).eval()
    if paper_fam:
        load_paper_checkpoint(m, ckpt_p, family=paper_fam, strict=False)
    else:
        raw = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        m.load_state_dict(raw.get("model", raw), strict=False)

    totals_iou: dict[str, list[int]] = {f"iou_{lt}_t{th}": [0, 0] for lt in ("line8", "lineaa") for th in THICKNESSES}
    totals_cf: dict[str, list[int]] = {f"cf_{sk}_t{t}": [0, 0, 0, 0] for sk in ("zhang", "lee") for t in TAUS}

    tasks = []
    samples = loader.dataset.samples
    idx_global = 0
    with torch.no_grad():
        for batch in loader:
            imgs = batch.images.to(dev, non_blocking=True)
            tl = batch.targets["lane"]
            gt2_raw = (tl["mask"] if isinstance(tl, dict) else tl)[..., 12:-12, :].numpy() >= 0.5
            gt2_b = gt2_raw[:, 0] if gt2_raw.ndim == 4 else gt2_raw
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lane = m(imgs)["lane"]
            if mode == "geo":
                ren = decode_sublane(
                    torch.sigmoid(lane["heat_logits"].float()), lane["offset"].float(),
                    lane.get("direction").float() if lane.get("direction") is not None else None,
                    stride=2, image_size=(384, 640), widths=(param,), thr=thr, nms="normal",
                )[param]
                pred_b = ren[:, 0, 12:-12, :].cpu().numpy().astype(bool)
            else:
                lg = lane["logits"].float()
                pr = torch.softmax(lg, dim=1)[:, 1] if lg.shape[1] == 2 else torch.sigmoid(lg[:, 0])
                pm = (pr >= thr).float()
                rad = int(param)
                if rad > 0:
                    pm = F.max_pool2d(pm.unsqueeze(1), 2 * rad + 1, 1, rad).squeeze(1)
                pred_b = (pm[:, 12:-12, :] > 0.5).cpu().numpy().astype(bool)

            for bi in range(len(gt2_b)):
                jsn_p = Path(samples[idx_global][1]).with_suffix(".json")
                idx_global += 1
                polys_raw = load_lane_polylines(jsn_p) if jsn_p.is_file() else []
                polys_net = transform_polylines(polys_raw, 640.0 / 1280.0, 360.0 / 720.0, 0.0, 640, False)
                tasks.append((pred_b[bi], polys_net, gt2_b[bi]))

    results = list(pool.map(_worker_frame, tasks, chunksize=16)) if pool else [_worker_frame(t) for t in tasks]
    for r in results:
        for k in totals_iou:
            totals_iou[k][0] += r[k][0]
            totals_iou[k][1] += r[k][1]
        for k in totals_cf:
            for j in range(4):
                totals_cf[k][j] += r[k][j]

    iou_pct = {k: round(100.0 * v[0] / max(1, v[1]), 2) for k, v in totals_iou.items()}
    cf_pct = {}
    for k, (tp_p, np_, tp_g, ng) in totals_cf.items():
        p = tp_p / max(1, np_)
        r = tp_g / max(1, ng)
        cf_pct[k] = round(100.0 * (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0, 2)

    del m
    torch.cuda.empty_cache()
    return {"model": name, "n_imgs": len(tasks), "thr": thr, "param": param, "iou_pct": iou_pct, "chamfer_f_pct": cf_pct}


def main() -> None:
    out_p = ROOT / "runs/rev_eval/protocol_sensitivity_test_2k.json"
    specs = [
        ("UniGeoNet-8ep (s42, w=2.5)", "configs/sublane_s2_e1_samebudget.yaml",
         str(ROOT / "runs/unigeo_v2/E1_sublane_samebudget/best.pt"), None, "geo", 0.55, 2.5),
        ("PixelHead (3 ep)", "configs/abl_seg2px_s2skips.yaml",
         str(ROOT / "runs/abl/Seg2px_S2_Skips/best.pt"), None, "seg", 0.45, 0),
        ("TriLiteNet-Base (8 px)", "configs/trilitenet_bdd100k_base.yaml",
         str(ROOT / "checkpoints/trilitenet/base.pth"), "auto", "seg", 0.60, 0),
        ("RoadGraphFormer (8 px)", "configs/roadgraphformer_bdd100k_8px.yaml",
         str(ROOT / "runs/roadgraphformer_8px/best.pt"), None, "seg", 0.50, 0),
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for sp in specs:
            print(f"Evaluating sensitivity: {sp[0]} ...", flush=True)
            row = _eval_one(*sp, n_imgs=2000, pool=pool)
            print("  IoU:", row["iou_pct"], flush=True)
            print("  CF :", row["chamfer_f_pct"], flush=True)
            rows.append(row)

    out_p.write_text(json.dumps({
        "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
        "split": "test",
        "n_imgs": 2000,
        "results": rows,
    }, indent=2) + "\n")
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
