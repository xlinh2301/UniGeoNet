"""Tests for YAML inheritance, dotlist overrides, schema validation, and registries."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

import datasets  # noqa: F401
import losses  # noqa: F401
import models  # noqa: F401
from core.config import load_config
from core.registry import BACKBONES, HEADS, LOSSES, Registry, build_from_cfg

CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"


class TestConfigAndRegistry(unittest.TestCase):
    def test_load_smoke_configs_with_base_inheritance(self) -> None:
        cfg_multi = load_config(CONFIGS_DIR / "smoke_multitask.yaml")
        self.assertEqual(cfg_multi.name, "smoke_multitask")
        self.assertEqual(cfg_multi.seed, 42)
        self.assertEqual(set(cfg_multi.model.heads.keys()), {"det", "lane", "drivable"})

        cfg_single = load_config(CONFIGS_DIR / "smoke_single_lane.yaml")
        self.assertEqual(cfg_single.name, "smoke_single_lane")
        self.assertEqual(set(cfg_single.model.heads.keys()), {"lane"})

    def test_dotlist_overrides(self) -> None:
        cfg = load_config(
            CONFIGS_DIR / "smoke_single_lane.yaml",
            overrides=["train.epochs=7", "device=cpu", "seed=123"],
        )
        self.assertEqual(cfg.train.epochs, 7)
        self.assertEqual(cfg.device, "cpu")
        self.assertEqual(cfg.seed, 123)

    def test_unknown_config_key_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.yaml"
            p.write_text(
                f"_base_: {(CONFIGS_DIR / 'smoke_single_lane.yaml').as_posix()}\n"
                "unknown_top_key: 123\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValidationError):
                load_config(p)

    def test_head_loss_mismatch_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "mismatch.yaml"
            p.write_text(
                f"_base_: {(CONFIGS_DIR / 'smoke_single_lane.yaml').as_posix()}\n"
                "loss:\n"
                "  tasks:\n"
                "    drivable:\n"
                "      type: CrossEntropySegLoss\n"
                "      params: {}\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValidationError):
                load_config(p)

    def test_circular_base_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "a.yaml"
            b = Path(tmp) / "b.yaml"
            a.write_text("_base_: b.yaml\nname: a\n", encoding="utf-8")
            b.write_text("_base_: a.yaml\nname: b\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(a)

    def test_registry_errors_and_build(self) -> None:
        reg = Registry("dummy")

        @reg.register("ItemA")
        class ItemA:
            def __init__(self, x: int) -> None:
                self.x = x

        with self.assertRaises(KeyError):
            @reg.register("ItemA")
            class DuplicateItem:
                pass

        with self.assertRaises(KeyError):
            reg.get("Missing")

        inst = build_from_cfg({"type": "ItemA", "params": {"x": 5}}, reg)
        self.assertEqual(inst.x, 5)
        self.assertTrue(BACKBONES.contains("TinyConvBackbone"))
        self.assertTrue(HEADS.contains("DenseSegHead"))
        self.assertTrue(LOSSES.contains("MultiTaskLossComposer"))


if __name__ == "__main__":
    unittest.main()
