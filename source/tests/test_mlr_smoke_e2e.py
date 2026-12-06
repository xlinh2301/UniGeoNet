"""End-to-end smoke tests executing train and eval CLIs inside container environment."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from tools import eval as eval_cli
from tools import train as train_cli

CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"


class TestEndToEndSmoke(unittest.TestCase):
    def test_train_and_eval_multitask_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "smoke_multi"
            train_cli.main(
                [
                    "--config",
                    str(CONFIGS_DIR / "smoke_multitask.yaml"),
                    "--set",
                    "device=cpu",
                    "--set",
                    f"train.output_dir={out_dir.as_posix()}",
                    "--set",
                    "train.epochs=1",
                    "--set",
                    "train.max_steps_per_epoch=2",
                ]
            )
            ckpt = out_dir / "last.pt"
            metrics_file = out_dir / "metrics.jsonl"
            self.assertTrue(ckpt.is_file())
            self.assertTrue(metrics_file.is_file())
            record = json.loads(metrics_file.read_text(encoding="utf-8").strip())
            self.assertIn("train/loss_total", record)
            self.assertIn("val/lane/iou", record)
            self.assertIn("val/drivable/miou", record)

            eval_cli.main(
                [
                    "--config",
                    str(CONFIGS_DIR / "smoke_multitask.yaml"),
                    "--checkpoint",
                    str(ckpt),
                    "--set",
                    "device=cpu",
                    "--benchmark",
                    "--height",
                    "64",
                    "--width",
                    "64",
                ]
            )

    def test_train_single_lane_on_cuda_if_available(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "smoke_cuda"
            train_cli.main(
                [
                    "--config",
                    str(CONFIGS_DIR / "smoke_single_lane.yaml"),
                    "--set",
                    "device=cuda:0",
                    "--set",
                    f"train.output_dir={out_dir.as_posix()}",
                    "--set",
                    "train.epochs=1",
                    "--set",
                    "train.max_steps_per_epoch=2",
                ]
            )
            self.assertTrue((out_dir / "last.pt").is_file())


if __name__ == "__main__":
    unittest.main()
