"""Comprehensive contract, parameter-scale, loss, and e2e tests for all 7 papers + UniPercepNet-L."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

import datasets  # noqa: F401
import losses  # noqa: F401
import models  # noqa: F401
from core.config import load_config
from datasets import build_dataloader
from losses import build_loss
from models import build_model
from tools import eval as eval_cli
from tools import train as train_cli

CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"

PAPER_CONFIGS = [
    "unipercepnet_s.yaml",
    "hscm_lane.yaml",
    "twinlitenet_plus_large.yaml",
    "trilitenet_base.yaml",
    "twinmixing_base.yaml",
    "umobilevit_1_0.yaml",
    "quantlanenet.yaml",
    "unipercepnet_l.yaml",
]


def _param_millions(model: torch.nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6


class TestAllPaperConfigs(unittest.TestCase):
    def test_parameter_counts_match_paper_scales(self) -> None:
        # HSCM-Lane: ~5.17M full vs ~3.09M without HSCM (ResNet18 truncated at s16)
        hscm_full = build_model(load_config(CONFIGS_DIR / "hscm_lane.yaml").model)
        hscm_no_attn = build_model(
            load_config(
                CONFIGS_DIR / "hscm_lane.yaml",
                overrides=["model.neck=null"],
            ).model
        )
        p_full = _param_millions(hscm_full)
        p_no = _param_millions(hscm_no_attn)
        self.assertGreater(p_full, 4.5)
        self.assertLess(p_full, 6.0)
        self.assertGreater(p_no, 2.7)
        self.assertLess(p_no, 3.6)

        # QuantLaneNet: ~77k params (Fig. 2 w/o offset) and ~102k params (with offset branch)
        ql = build_model(load_config(CONFIGS_DIR / "quantlanenet.yaml").model)
        p_ql = _param_millions(ql)
        self.assertGreater(p_ql, 0.07)
        self.assertLess(p_ql, 0.09)
        ql_off = build_model(
            load_config(
                CONFIGS_DIR / "quantlanenet.yaml",
                overrides=["model.heads.quant_lane.params.with_offset=true"],
            ).model
        )
        p_ql_off = _param_millions(ql_off)
        self.assertGreater(p_ql_off, 0.095)
        self.assertLess(p_ql_off, 0.115)

        # U-MobileViT 1.0: ~0.58M params
        umv = build_model(load_config(CONFIGS_DIR / "umobilevit_1_0.yaml").model)
        p_umv = _param_millions(umv)
        self.assertGreater(p_umv, 0.40)
        self.assertLess(p_umv, 0.85)

        # TwinLiteNet+ Large: ~1.94M params
        twl = build_model(load_config(CONFIGS_DIR / "twinlitenet_plus_large.yaml").model)
        p_twl = _param_millions(twl)
        self.assertGreater(p_twl, 1.5)
        self.assertLess(p_twl, 2.4)

        # TriLiteNet Base: ~2.35M params
        tri = build_model(load_config(CONFIGS_DIR / "trilitenet_base.yaml").model)
        p_tri = _param_millions(tri)
        self.assertGreater(p_tri, 1.8)
        self.assertLess(p_tri, 2.9)

        # TwinMixing Base: ~0.43M params
        tmix = build_model(load_config(CONFIGS_DIR / "twinmixing_base.yaml").model)
        p_tmix = _param_millions(tmix)
        self.assertGreater(p_tmix, 0.25)
        self.assertLess(p_tmix, 0.70)

        # UniPercepNet-S (RegNetX-4.0GF + SE + DilatedEncoder + TOOD + RoI-SAM): ~35.4M params
        ups = build_model(load_config(CONFIGS_DIR / "unipercepnet_s.yaml").model)
        p_ups = _param_millions(ups)
        self.assertGreater(p_ups, 25.0)
        self.assertLess(p_ups, 45.0)

    def test_all_paper_configs_forward_loss_and_backward(self) -> None:
        for cfg_name in PAPER_CONFIGS:
            with self.subTest(config=cfg_name):
                cfg = load_config(CONFIGS_DIR / cfg_name, overrides=["device=cpu"])
                expected_tasks = tuple(cfg.model.heads.keys())
                model = build_model(cfg.model)
                loss_fn = build_loss(cfg.loss)
                loader = build_dataloader(
                    cfg.dataset, split="train", expected_tasks=expected_tasks
                )
                batch = next(iter(loader))

                model.train()
                preds = model(batch.images, targets=batch.targets)
                self.assertEqual(set(preds.keys()), set(expected_tasks))

                total_loss, metrics = loss_fn(
                    preds, batch.targets, task_masks=batch.task_masks
                )
                self.assertTrue(torch.isfinite(total_loss))
                self.assertIn("loss/total", metrics)
                total_loss.backward()

                has_grad = any(
                    p.grad is not None and torch.isfinite(p.grad).all()
                    for p in model.parameters()
                    if p.requires_grad
                )
                self.assertTrue(has_grad, f"No finite gradients for {cfg_name}")

    def test_unipercepnet_l_four_task_e2e_train_and_eval(self) -> None:
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "unipercepnet_l"
            train_cli.main(
                [
                    "--config",
                    str(CONFIGS_DIR / "unipercepnet_l.yaml"),
                    "--set",
                    f"device={dev}",
                    "--set",
                    f"train.output_dir={out_dir.as_posix()}",
                    "--set",
                    "train.epochs=1",
                    "--set",
                    "train.max_steps_per_epoch=2",
                ]
            )
            ckpt = out_dir / "last.pt"
            self.assertTrue(ckpt.is_file())
            eval_cli.main(
                [
                    "--config",
                    str(CONFIGS_DIR / "unipercepnet_l.yaml"),
                    "--checkpoint",
                    str(ckpt),
                    "--set",
                    f"device={dev}",
                    "--benchmark",
                    "--height",
                    "128",
                    "--width",
                    "128",
                ]
            )


if __name__ == "__main__":
    unittest.main()
