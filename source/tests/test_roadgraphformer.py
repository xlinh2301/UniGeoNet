"""Unit tests for RoadGraphFormer (`MiTBackbone`, `SegFormerMLPHead`, `ViGRefine`)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

import datasets, losses, models  # noqa: F401
from core.config import load_config
from losses import build_loss
from models import build_model
from models.backbones.mit_backbone import MiTBackbone


def test_roadgraphformer_forward_params_flops_and_grad() -> None:
    cfg = load_config("configs/roadgraphformer_base.yaml")
    model = build_model(cfg.model).eval()

    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    assert 30.80 <= params_m <= 31.05, f"Unexpected RoadGraphFormer params: {params_m:.3f}M"

    x = torch.randn(1, 3, 384, 640)
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        out = model(x)
    gflops = fc.get_total_flops() / 1e9
    print(f"\n[RoadGraphFormer] params={params_m:.3f}M, gflops@384x640={gflops:.2f}G")
    assert 180.0 <= gflops <= 200.0, f"Unexpected GFLOPs @ 384x640: {gflops:.2f}"

    assert out["drivable"]["logits"].shape == (1, 2, 384, 640)
    assert out["lane"]["logits"].shape == (1, 2, 384, 640)
    assert out["lane"]["logits_base"].shape == (1, 2, 384, 640)
    assert out["lane"]["logits_graph"].shape == (1, 2, 384, 640)

    model.train()
    x_tr = torch.randn(2, 3, 192, 320)
    targets = {
        "drivable": torch.randint(0, 2, (2, 192, 320)),
        "lane": torch.randint(0, 2, (2, 1, 192, 320)).float(),
    }
    criterion = build_loss(cfg.loss)
    out_tr = model(x_tr, targets=targets)
    task_masks = {
        "drivable": torch.ones(2, dtype=torch.bool),
        "lane": torch.ones(2, dtype=torch.bool),
    }
    loss, _ = criterion(out_tr, targets, task_masks=task_masks)
    loss.backward()

    assert model.heads["lane"].vig_refine is not None
    assert model.heads["lane"].vig_refine.gate.grad is not None
    assert model.backbone.block[0][0].attention.self.query.weight.grad is not None


def test_mit_b2_imagenet_weights_strict_load() -> None:
    ckpt = Path("../checkpoints/backbones/mit_b2_imagenet1k.pth")
    if not ckpt.is_file():
        pytest.skip("mit_b2_imagenet1k.pth not present locally")
    backbone = MiTBackbone(variant="mit_b2", pretrained_path=str(ckpt))
    feats = backbone(torch.randn(1, 3, 384, 640))
    assert feats["s4"].shape == (1, 64, 96, 160)
    assert feats["s8"].shape == (1, 128, 48, 80)
    assert feats["s16"].shape == (1, 320, 24, 40)
    assert feats["s32"].shape == (1, 512, 12, 20)
