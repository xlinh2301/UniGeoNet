"""Tests for modular backbones, necks, heads, UnifiedPerceptionNet, and freezing."""

from __future__ import annotations

import unittest
from pathlib import Path

import torch

import models  # noqa: F401
from core.config import load_config
from models import build_model
from models.backbones import ResNetBackbone, TinyConvBackbone
from models.heads import DenseSegHead

CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"


class TestModelsAndShapes(unittest.TestCase):
    def test_backbones_output_shapes_and_strides(self) -> None:
        x = torch.randn(2, 3, 128, 128)
        for backbone in (
            TinyConvBackbone(base_channels=8),
            ResNetBackbone(arch="resnet18", pretrained=False),
        ):
            feats = backbone(x)
            self.assertEqual(set(feats.keys()), {"s4", "s8", "s16", "s32"})
            for stage, stride in backbone.out_strides.items():
                f = feats[stage]
                self.assertEqual(f.shape[0], 2)
                self.assertEqual(f.shape[1], backbone.out_channels[stage])
                self.assertEqual(f.shape[2], 128 // stride)
                self.assertEqual(f.shape[3], 128 // stride)

    def test_missing_stage_raises_fast(self) -> None:
        with self.assertRaises(ValueError):
            DenseSegHead(
                task_name="lane",
                in_channels={"s8": 32, "s16": 64},
                in_strides={"s8": 8, "s16": 16},
                in_stages=["s4", "s8"],
            )

    def test_multitask_and_single_task_forward_from_config(self) -> None:
        x = torch.randn(2, 3, 64, 64)

        cfg_multi = load_config(CONFIGS_DIR / "smoke_multitask.yaml")
        model_multi = build_model(cfg_multi.model)
        out_multi = model_multi(x)
        self.assertEqual(set(out_multi.keys()), {"det", "lane", "drivable"})
        self.assertEqual(out_multi["lane"]["logits"].shape, (2, 1, 64, 64))
        self.assertEqual(out_multi["drivable"]["logits"].shape, (2, 3, 64, 64))
        self.assertEqual(out_multi["det"]["mask_protos"].shape[0], 2)
        self.assertEqual(out_multi["det"]["mask_protos"].shape[-2:], (64, 64))

        cfg_single = load_config(CONFIGS_DIR / "smoke_single_lane.yaml")
        model_single = build_model(cfg_single.model)
        out_single = model_single(x)
        self.assertEqual(set(out_single.keys()), {"lane"})
        self.assertEqual(out_single["lane"]["logits"].shape, (2, 1, 64, 64))

    def test_freeze_stays_eval_across_train_calls(self) -> None:
        cfg = load_config(
            CONFIGS_DIR / "smoke_single_lane.yaml",
            overrides=["model.freeze=[backbone]"],
        )
        model = build_model(cfg.model)
        model.train(True)
        self.assertFalse(model.backbone.training)
        self.assertTrue(model.heads["lane"].training)
        self.assertTrue(all(not p.requires_grad for p in model.backbone.parameters()))
        self.assertTrue(any(p.requires_grad for p in model.heads["lane"].parameters()))


if __name__ == "__main__":
    unittest.main()
