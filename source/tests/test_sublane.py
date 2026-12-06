"""SubLane targets/decode round-trip and loss/evaluator smoke tests."""

import numpy as np
import torch

from datasets.sublane_targets import build_sublane_targets, flatten_lane_poly_float, transform_polylines
from engine.lane_eval import LaneMultiWidthEvaluator
from losses.sublane_loss import SubLaneLoss
from models.heads.sublane_head import sublane_peaks


def test_peaks_recover_subpixel_line():
    # vertical line at x = 101.3 (input px) -> decoded centres should sit within 0.1px of it
    poly = [np.array([[101.3, 20.0], [101.3, 200.0]])]
    tg = build_sublane_targets(poly, (256, 256), stride=2)
    heat = torch.from_numpy(tg["heat"])[None]
    off = torch.from_numpy(tg["offset"])[None]
    dirn = torch.from_numpy(tg["direction"])[None]
    _, c, _, _ = sublane_peaks(heat, off, dirn, 2, thr=0.5)
    assert len(c) > 50
    assert (c[:, 0] - 101.3).abs().max() < 0.1


def test_flip_and_bezier():
    pts = flatten_lane_poly_float([[0, 0, "C"], [10, 0, "C"], [20, 10, "C"], [20, 20, "L"]])
    assert np.allclose(pts[0], [0, 0]) and np.allclose(pts[-1], [20, 20])
    q = transform_polylines([np.array([[9.5, 0.0]])], 1.0, 1.0, 0.0, 20, True)[0]
    assert np.isclose(q[0, 0], 10.0)


def test_loss_and_evaluator_run():
    tg = build_sublane_targets([np.array([[50.0, 10.0], [60.0, 120.0]])], (128, 128), stride=2)
    t = {k: torch.from_numpy(v)[None] for k, v in tg.items()}
    preds = {"heat_logits": torch.zeros(1, 1, 64, 64, requires_grad=True),
             "offset": torch.zeros(1, 2, 64, 64), "direction": torch.zeros(1, 2, 64, 64)}
    loss, parts = SubLaneLoss(crop_tb=None)(preds, t)
    loss.backward()
    assert torch.isfinite(loss) and set(parts) == {"heat", "offset", "dir"}
    ev = LaneMultiWidthEvaluator(pairs=[{"name": "2px", "pred": "logits", "gt": "mask"}], crop_tb=None)
    m = torch.zeros(1, 1, 8, 8); m[..., 2, 2] = 1
    ev.update({"logits": m * 20 - 10}, {"mask": m})
    assert ev.compute()["iou"] > 0.99
