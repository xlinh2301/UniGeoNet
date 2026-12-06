"""Unit tests for UniGeoNet modules, UniGeoNet + Dual, matched Seg2px/LaneAF baselines, and decoding."""

from __future__ import annotations

import torch

from core.config import load_config
from losses import build_loss
from models.meta_arch import build_model


def test_unigeonet_canonical_and_mixer_cpu() -> None:
    cfg_canon = load_config("configs/unigeonet.yaml")
    m_canon = build_model(cfg_canon.model)
    n_canon = sum(p.numel() for p in m_canon.parameters())
    assert 2_200_000 <= n_canon <= 2_500_000, f"Expected ~2.37M params, got {n_canon:,}"

    cfg = load_config("configs/unigeonet_mixer.yaml")
    cfg.model.heads["lane"].params["decode_polylines"] = True
    model = build_model(cfg.model)
    n_params = sum(p.numel() for p in model.parameters())
    assert 2_000_000 <= n_params <= 4_500_000, f"Expected <=4.5M params, got {n_params:,}"

    model.train()
    x = torch.randn(2, 3, 192, 320)
    targets = {
        "det": [
            {"boxes": torch.tensor([[20.0, 30.0, 80.0, 90.0]]), "labels": torch.tensor([0])},
            {"boxes": torch.zeros((0, 4)), "labels": torch.zeros((0,), dtype=torch.long)},
        ],
        "drivable": torch.randint(0, 2, (2, 192, 320)),
        "lane": {
            "heat": torch.zeros((2, 1, 96, 160)),
            "offset": torch.zeros((2, 2, 96, 160)),
            "direction": torch.zeros((2, 2, 96, 160)),
            "reg_mask": torch.ones((2, 1, 96, 160)),
        },
    }
    targets["lane"]["heat"][0, 0, 48, 80] = 1.0

    preds = model(x, targets=targets)
    loss_fn = build_loss(cfg.loss)
    loss, _ = loss_fn(preds, targets)
    assert torch.isfinite(loss)
    loss.backward()

    model.eval()
    with torch.no_grad():
        eval_out = model(x)
    assert "proposals" in eval_out["det"]
    assert "logits" in eval_out["lane"]
    assert "logits_w6" in eval_out["lane"]
    assert "polylines" in eval_out["lane"]
    assert len(eval_out["lane"]["polylines"]) == 2


def test_unigeonet_dual_mixer_forward_backward_cpu() -> None:
    cfg = load_config("configs/unigeonet_dual_mixer.yaml")
    model = build_model(cfg.model)
    n_params = sum(p.numel() for p in model.parameters())
    assert 2_000_000 <= n_params <= 4_500_000, f"Expected <=4.5M params, got {n_params:,}"

    model.train()
    x = torch.randn(2, 3, 192, 320)
    inst_map = torch.zeros((2, 1, 96, 160), dtype=torch.long)
    inst_map[0, 0, 20:80, 40] = 1
    inst_map[0, 0, 20:80, 100] = 2
    targets = {
        "det": [
            {"boxes": torch.tensor([[20.0, 30.0, 80.0, 90.0]]), "labels": torch.tensor([0])},
            {"boxes": torch.zeros((0, 4)), "labels": torch.zeros((0,), dtype=torch.long)},
        ],
        "drivable": torch.randint(0, 2, (2, 192, 320)),
        "lane": {
            "heat": torch.zeros((2, 1, 96, 160)),
            "offset": torch.zeros((2, 2, 96, 160)),
            "direction": torch.zeros((2, 2, 96, 160)),
            "reg_mask": torch.ones((2, 1, 96, 160)),
            "instance_map": inst_map,
        },
    }
    targets["lane"]["heat"][0, 0, 48, 40] = 1.0
    preds = model(x, targets=targets)
    loss_fn = build_loss(cfg.loss)
    loss, details = loss_fn(preds, targets)
    assert torch.isfinite(loss)
    assert "loss/lane.embed" in details
    loss.backward()


def test_dual_geo_lane_head_and_loss_cpu() -> None:
    from models.heads.dual_geo_lane_head import DualGeoLaneHead
    from losses.dual_geo_lane_loss import DualGeoLaneLoss

    in_ch = {"s8_seg": 64, "feat_s4": 64, "feat_s2": 16}
    in_st = {"s8_seg": 8, "feat_s4": 4, "feat_s2": 2}
    head = DualGeoLaneHead("lane", in_ch, in_st, decode_channel="all")
    feats = {
        "s8_seg": torch.randn(2, 64, 24, 40),
        "feat_s4": torch.randn(2, 64, 48, 80),
        "feat_s2": torch.randn(2, 16, 96, 160),
    }
    head.train()
    preds = head(feats, image_size=(192, 320))
    assert preds["heat_all_logits"].shape == (2, 1, 96, 160)
    assert preds["heat_ego_logits"].shape == (2, 1, 96, 160)

    inst = torch.zeros((2, 1, 96, 160), dtype=torch.long)
    inst[0, 0, 20:80, 40] = 1
    inst[1, 0, 20:80, 80] = 1
    mask = torch.zeros((2, 1, 192, 320), dtype=torch.float32)
    mask[1] = -1.0
    targets = {
        "heat": torch.zeros((2, 1, 96, 160)),
        "offset": torch.zeros((2, 2, 96, 160)),
        "direction": torch.zeros((2, 2, 96, 160)),
        "reg_mask": torch.ones((2, 1, 96, 160)),
        "mask": mask,
        "instance_map": inst,
    }
    targets["heat"][:, 0, 48, 40] = 1.0
    loss_fn = DualGeoLaneLoss()
    loss, details = loss_fn(preds, targets)
    assert torch.isfinite(loss)
    assert details["heat_all"] > 0 and details["heat_ego"] > 0
    loss.backward()


def test_seg2px_s2_skips_and_cldice_cpu() -> None:
    for cfg_p in ("configs/seg2px_s2_skips.yaml", "configs/seg2px_s2_skips_cldice.yaml"):
        cfg = load_config(cfg_p)
        model = build_model(cfg.model)
        loss_fn = build_loss(cfg.loss)
        model.train()
        x = torch.randn(2, 3, 192, 320)
        targets = {
            "det": [
                {"boxes": torch.tensor([[20.0, 30.0, 80.0, 90.0]]), "labels": torch.tensor([0])},
                {"boxes": torch.zeros((0, 4)), "labels": torch.zeros((0,), dtype=torch.long)},
            ],
            "drivable": torch.randint(0, 2, (2, 192, 320)),
            "lane": {"mask": (torch.rand(2, 1, 192, 320) > 0.92).float()},
        }
        preds = model(x, targets=targets)
        assert preds["lane"]["logits"].shape == (2, 2, 192, 320)
        loss, _ = loss_fn(preds, targets)
        assert torch.isfinite(loss)
        loss.backward()


def test_laneaf_head_loss_and_decode_cpu() -> None:
    cfg = load_config("configs/laneaf_mtl.yaml")
    model = build_model(cfg.model)
    loss_fn = build_loss(cfg.loss)
    model.train()
    x = torch.randn(2, 3, 192, 320)
    inst = torch.zeros((2, 1, 96, 160), dtype=torch.long)
    inst[0, 0, 20:80, 40:42] = 1
    inst[1, 0, 15:75, 100:102] = 2
    mask = torch.zeros((2, 1, 192, 320), dtype=torch.float32)
    mask[0, 0, 40:160, 80:83] = 1.0
    targets = {
        "det": [
            {"boxes": torch.tensor([[20.0, 30.0, 80.0, 90.0]]), "labels": torch.tensor([0])},
            {"boxes": torch.zeros((0, 4)), "labels": torch.zeros((0,), dtype=torch.long)},
        ],
        "drivable": torch.randint(0, 2, (2, 192, 320)),
        "lane": {"mask": mask, "instance_map": inst},
    }
    preds = model(x, targets=targets)
    assert preds["lane"]["mask_logits"].shape == (2, 1, 96, 160)
    assert preds["lane"]["haf"].shape == (2, 1, 96, 160)
    assert preds["lane"]["vaf"].shape == (2, 2, 96, 160)
    loss, details = loss_fn(preds, targets)
    assert torch.isfinite(loss)
    assert details["loss/lane.mask"] >= 0
    loss.backward()

    model.eval()
    with torch.no_grad():
        ev = model(x)
    assert "logits" in ev["lane"] and ev["lane"]["logits"].shape == (2, 2, 192, 320)
    assert "polylines" in ev["lane"] and len(ev["lane"]["polylines"]) == 2


def test_dual_seg_lane_and_strong_decode_cpu() -> None:
    from tools.seg_strong_decode import seg_prob_to_polys_strong

    cfg = load_config("configs/seg2px_dual_cotrain.yaml")
    model = build_model(cfg.model)
    loss_fn = build_loss(cfg.loss)
    model.train()
    x = torch.randn(2, 3, 192, 320)
    inst = torch.zeros((2, 1, 96, 160), dtype=torch.long)
    inst[0, 0, 20:80, 40:42] = 1
    inst[1, 0, 20:80, 90:92] = 1
    mask = torch.zeros((2, 1, 192, 320), dtype=torch.float32)
    mask[0, 0, 40:160, 80:83] = 1.0
    ego_m = torch.zeros((1, 192, 320), dtype=torch.float32)
    ego_m[0, 40:160, 180:183] = 1.0
    mask[1] = -(1.0 + ego_m)
    targets = {
        "det": [
            {"boxes": torch.tensor([[20.0, 30.0, 80.0, 90.0]]), "labels": torch.tensor([0])},
            {"boxes": torch.zeros((0, 4)), "labels": torch.zeros((0,), dtype=torch.long)},
        ],
        "drivable": torch.randint(0, 2, (2, 192, 320)),
        "lane": {"mask": mask, "instance_map": inst},
    }
    preds = model(x, targets=targets)
    loss, details = loss_fn(preds, targets)
    assert torch.isfinite(loss)
    assert details["loss/lane.seg_all"] > 0 and details["loss/lane.seg_ego"] > 0
    loss.backward()

    prob = torch.zeros((1, 192, 320), dtype=torch.float32)
    for y in range(40, 160):
        xc = int(round(100.0 + 0.15 * (y - 40)))
        prob[0, y, xc - 1 : xc + 2] = 0.9
    polys = seg_prob_to_polys_strong(prob, thr=0.4, spline_fit=True)
    assert len(polys) == 1 and len(polys[0]) >= 6
