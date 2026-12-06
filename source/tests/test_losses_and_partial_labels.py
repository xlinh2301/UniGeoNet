"""Tests for task losses, partial-label batch masking, and uncertainty weighting."""

from __future__ import annotations

import unittest

import torch

from losses import (
    BinaryFocalLoss,
    CombinedSegLoss,
    CrossEntropySegLoss,
    FocalTverskyLoss,
    MultiTaskLossComposer,
)


class TestLossesAndPartialLabels(unittest.TestCase):
    def test_seg_losses_finite_and_differentiable(self) -> None:
        logits = torch.randn(2, 1, 16, 16, requires_grad=True)
        target = torch.randint(0, 2, (2, 1, 16, 16)).float()

        for loss_fn in (
            BinaryFocalLoss(),
            FocalTverskyLoss(),
            CombinedSegLoss(
                [
                    {"type": "BinaryFocalLoss", "weight": 1.0},
                    {"type": "FocalTverskyLoss", "weight": 0.5},
                ]
            ),
        ):
            logits.grad = None
            val, details = loss_fn({"logits": logits}, target)
            self.assertTrue(torch.isfinite(val))
            self.assertTrue(len(details) > 0)
            val.backward()
            self.assertIsNotNone(logits.grad)
            self.assertTrue(torch.isfinite(logits.grad).all())

        ce_logits = torch.randn(2, 3, 16, 16, requires_grad=True)
        ce_target = torch.randint(0, 3, (2, 16, 16))
        ce_target[0, 0, 0] = 255
        ce_val, _ = CrossEntropySegLoss(ignore_index=255)(
            {"logits": ce_logits}, ce_target
        )
        ce_val.backward()
        self.assertTrue(torch.isfinite(ce_val))

    def test_partial_label_mask_zeros_unlabeled_sample_gradient(self) -> None:
        lane_logits = torch.randn(2, 1, 16, 16, requires_grad=True)
        lane_target = torch.tensor(
            [
                torch.ones(1, 16, 16).tolist(),
                torch.zeros(1, 16, 16).tolist(),
            ],
            dtype=torch.float32,
        )
        drivable_logits = torch.randn(2, 3, 16, 16, requires_grad=True)
        drivable_target = torch.zeros(2, 16, 16, dtype=torch.long)

        composer = MultiTaskLossComposer(
            task_losses={
                "lane": BinaryFocalLoss(),
                "drivable": CrossEntropySegLoss(),
            },
            weighting="fixed",
        )
        loss, metrics = composer(
            predictions={
                "lane": {"logits": lane_logits},
                "drivable": {"logits": drivable_logits},
            },
            targets={
                "lane": lane_target,
                "drivable": drivable_target,
            },
            task_masks={
                "lane": torch.tensor([True, False]),
                "drivable": torch.tensor([False, True]),
            },
        )
        loss.backward()

        self.assertEqual(metrics["valid/lane"], 0.5)
        self.assertEqual(metrics["valid/drivable"], 0.5)
        self.assertTrue(torch.allclose(lane_logits.grad[1], torch.zeros_like(lane_logits.grad[1])))
        self.assertGreater(lane_logits.grad[0].abs().sum().item(), 0.0)
        self.assertTrue(torch.allclose(drivable_logits.grad[0], torch.zeros_like(drivable_logits.grad[0])))
        self.assertGreater(drivable_logits.grad[1].abs().sum().item(), 0.0)

    def test_empty_task_under_uncertainty_weighting_leaves_log_var_untouched(self) -> None:
        lane_logits = torch.randn(2, 1, 8, 8, requires_grad=True)
        drivable_logits = torch.randn(2, 3, 8, 8, requires_grad=True)

        composer = MultiTaskLossComposer(
            task_losses={
                "lane": BinaryFocalLoss(),
                "drivable": CrossEntropySegLoss(),
            },
            weighting="uncertainty",
        )
        loss, metrics = composer(
            predictions={
                "lane": {"logits": lane_logits},
                "drivable": {"logits": drivable_logits},
            },
            targets={
                "lane": torch.ones(2, 1, 8, 8),
                "drivable": torch.zeros(2, 8, 8, dtype=torch.long),
            },
            task_masks={
                "lane": torch.tensor([False, False]),
                "drivable": torch.tensor([True, True]),
            },
        )
        loss.backward()

        self.assertEqual(metrics["loss/lane"], 0.0)
        self.assertEqual(metrics["valid/lane"], 0.0)
        self.assertIsNone(composer.log_vars["lane"].grad)
        self.assertIsNotNone(composer.log_vars["drivable"].grad)


if __name__ == "__main__":
    unittest.main()
