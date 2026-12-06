"""Tests for synthetic dataset, partial-label collation, evaluators, and profiler."""

from __future__ import annotations

import unittest

import torch

from datasets import SyntheticDrivingDataset, partial_label_collate_fn
from engine import BinarySegEvaluator, MultiClassSegEvaluator, benchmark_model
from models.backbones import TinyConvBackbone
from models.heads import DenseSegHead
from models.meta_arch import UnifiedPerceptionNet


class TestDatasetAndEngine(unittest.TestCase):
    def test_synthetic_dataset_deterministic(self) -> None:
        ds1 = SyntheticDrivingDataset(length=4, image_size=(32, 32), seed=99)
        ds2 = SyntheticDrivingDataset(length=4, image_size=(32, 32), seed=99)
        s1, s2 = ds1[2], ds2[2]
        self.assertTrue(torch.equal(s1["image"], s2["image"]))
        self.assertTrue(torch.equal(s1["targets"]["lane"], s2["targets"]["lane"]))

    def test_partial_label_collate_handles_missing_keys(self) -> None:
        samples = [
            {
                "image": torch.zeros(3, 16, 16),
                "targets": {"lane": torch.ones(1, 16, 16)},
                "meta": {"id": 0},
            },
            {
                "image": torch.ones(3, 16, 16),
                "targets": {
                    "drivable": torch.ones(16, 16, dtype=torch.long),
                    "det": {"boxes": torch.tensor([[1.0, 1.0, 5.0, 5.0]]), "labels": torch.tensor([2])},
                },
                "meta": {"id": 1},
            },
        ]
        batch = partial_label_collate_fn(samples, expected_tasks=("det", "lane", "drivable"))
        self.assertEqual(batch.images.shape, (2, 3, 16, 16))
        self.assertEqual(batch.task_masks["lane"].tolist(), [True, False])
        self.assertEqual(batch.task_masks["drivable"].tolist(), [False, True])
        self.assertEqual(batch.task_masks["det"].tolist(), [False, True])
        self.assertEqual(batch.targets["lane"].shape, (2, 1, 16, 16))
        self.assertEqual(batch.targets["drivable"].shape, (2, 16, 16))
        self.assertEqual(len(batch.targets["det"]), 2)
        self.assertEqual(batch.targets["det"][0], {})

    def test_binary_and_multiclass_evaluators_exact_metrics(self) -> None:
        # 2x2 binary mask: GT=[[1, 1], [0, 0]], Pred=[[1, 0], [1, 0]] -> TP=1, FP=1, FN=1, TN=1
        logits = torch.tensor([[[[5.0, -5.0], [5.0, -5.0]]]])
        gt = torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]]])
        ev = BinarySegEvaluator(threshold=0.5)
        ev.update({"logits": logits}, gt)
        m = ev.compute()
        self.assertAlmostEqual(m["iou"], 1.0 / 3.0, places=5)
        self.assertAlmostEqual(m["recall"], 0.5, places=5)
        self.assertAlmostEqual(m["acc_bal"], 0.5, places=5)

        # Multiclass 2 classes + ignore_index 255
        mc_logits = torch.tensor([[[[5.0, -5.0], [-5.0, 5.0]], [[-5.0, 5.0], [5.0, -5.0]]]])
        mc_gt = torch.tensor([[[0, 1], [255, 0]]])
        # Ignore (1,0); (0,0)->0==0, (0,1)->1==1, (1,1)->pred=0,gt=0 -> all 3 valid pixels exact!
        mc = MultiClassSegEvaluator(num_classes=2, ignore_index=255)
        mc.update({"logits": mc_logits}, mc_gt)
        self.assertAlmostEqual(mc.compute()["miou"], 1.0, places=5)

    def test_benchmark_model(self) -> None:
        bb = TinyConvBackbone(base_channels=8, out_stages=("s8",))
        head = DenseSegHead("lane", bb.out_channels, bb.out_strides, in_stages=("s8",))
        model = UnifiedPerceptionNet(backbone=bb, heads={"lane": head})
        stats = benchmark_model(model, input_shape=(1, 3, 64, 64), device="cpu", warmup=1, iters=3)
        self.assertGreater(stats["params_total"], 0)
        self.assertGreater(stats["latency_ms"], 0)
        self.assertGreater(stats["fps"], 0)


if __name__ == "__main__":
    unittest.main()
