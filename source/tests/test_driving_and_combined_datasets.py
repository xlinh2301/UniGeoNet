"""Tests for BDD100KDrivingDataset, CombinedMultiTaskDataset, and Binary/MultiClass evaluators."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

import datasets  # noqa: F401
import losses  # noqa: F401
import models  # noqa: F401
from datasets import BDD100KDrivingDataset, CombinedMultiTaskDataset, partial_label_collate_fn
from engine import BinarySegEvaluator, MultiClassSegEvaluator
from models import build_model
from core.config import load_config
from tools.prepare_bdd100k_100k import run_prepare
from tools.train import _load_partial_weights


class TestBDD100KDrivingAndCombined(unittest.TestCase):
    def test_prepare_and_driving_dataset_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_root = root / "data"
            manifests_dir = root / "manifests"
            rng = np.random.default_rng(7)
            for sp, clip, weather, tod in [
                ("train", "clip_a", "clear", "daytime"),
                ("val", "clip_b", "rainy", "night"),
                ("test", "clip_c", "snowy", "dawn/dusk"),
            ]:
                sp_dir = data_root / "bdd100k/100k" / sp
                sp_dir.mkdir(parents=True, exist_ok=True)
                sid = f"{clip}-0001"
                img = rng.integers(0, 255, size=(72, 128, 3), dtype=np.uint8)
                cv2.imwrite(str(sp_dir / f"{sid}.jpg"), img)
                payload = {
                    "attributes": {"weather": weather, "scene": "highway", "timeofday": tod},
                    "frames": [
                        {
                            "objects": [
                                {"category": "car", "box2d": {"x1": 20.0, "y1": 20.0, "x2": 60.0, "y2": 50.0}},
                                {"category": "person", "box2d": {"x1": 5.0, "y1": 15.0, "x2": 15.0, "y2": 40.0}},
                                {
                                    "category": "area/drivable",
                                    "poly2d": [[10, 40, "L"], [100, 40, "L"], [110, 70, "L"], [60, 65, "C"], [30, 65, "C"], [10, 70, "C"]],
                                },
                                {
                                    "category": "area/alternative",
                                    "poly2d": [[0, 40, "L"], [10, 40, "L"], [10, 70, "L"], [0, 70, "L"], [0, 40, "L"]],
                                },
                                {
                                    "category": "lane/single white",
                                    "poly2d": [[20, 60, "C"], [35, 50, "C"], [50, 45, "C"], [64, 40, "L"]],
                                },
                            ]
                        }
                    ],
                }
                (sp_dir / f"{sid}.json").write_text(json.dumps(payload), encoding="utf-8")

            summary = run_prepare(
                data_root=data_root,
                manifests_dir=manifests_dir,
                workers=1,
                lane_thickness=2,
                skip_existing=False,
            )
            self.assertEqual(summary["fallback_bezier_area"], 0)
            self.assertEqual(summary["fallback_bezier_lane"], 0)
            self.assertEqual(summary["counts"], {"test": 1, "train": 1, "val": 1})

            manifest_p = manifests_dir / "bdd100k_100k_manifest.csv"

            # 1) HSCM-Lane style stretch + pad_tb + [0,1] + drivable binary
            ds_hscm = BDD100KDrivingDataset(
                manifest_path=str(manifest_p),
                data_root=str(data_root),
                split="val",
                tasks=("drivable", "lane", "det"),
                image_size=(64, 128),
                resize_mode="stretch",
                pad_tb=(4, 4),
                bgr_order=False,
                imagenet_norm=False,
                drivable_binary=True,
                lane_thickness=6,
                det_class_mode="vehicle",
            )
            s0 = ds_hscm[0]
            self.assertEqual(tuple(s0["image"].shape), (3, 64, 128))
            self.assertLessEqual(float(s0["image"].max()), 1.0 + 1e-5)
            self.assertGreaterEqual(float(s0["image"].min()), 0.0)
            self.assertEqual(set(s0["targets"]["drivable"].unique().tolist()), {0, 1})
            self.assertEqual(tuple(s0["targets"]["lane"].shape), (1, 64, 128))
            # Only 'car' kept under vehicle mode, not 'person'
            self.assertEqual(len(s0["targets"]["det"]["boxes"]), 1)
            self.assertEqual(int(s0["targets"]["det"]["labels"][0]), 0)

            # 2) UniPercepNet-L style keep_aspect_pad + 3-class drivable + 8-class bdd8
            ds_uni = BDD100KDrivingDataset(
                manifest_path=str(manifest_p),
                data_root=str(data_root),
                split="train",
                tasks=("det", "drivable", "lane"),
                image_size=(96, 128),
                resize_mode="keep_aspect_pad",
                bgr_order=True,
                imagenet_norm=True,
                drivable_binary=False,
                det_class_mode="bdd8",
            )
            s1 = ds_uni[0]
            self.assertEqual(tuple(s1["image"].shape), (3, 96, 128))
            self.assertTrue({0, 1, 2}.issubset(set(s1["targets"]["drivable"].unique().tolist())))
            self.assertEqual(set(s1["targets"]["det"]["labels"].tolist()), {0, 2})  # person=0, car=2

            # 3) Partial-label CombinedMultiTaskDataset mixing missing ins_seg + missing drivable/lane
            combo = CombinedMultiTaskDataset(
                datasets=[
                    {
                        "type": "BDD100KDrivingDataset",
                        "params": {
                            "manifest_path": str(manifest_p),
                            "data_root": str(data_root),
                            "split": "train",
                            "tasks": ["det", "drivable", "lane"],
                            "image_size": [64, 128],
                        },
                    },
                    {
                        "type": "BDD100KDrivingDataset",
                        "params": {
                            "manifest_path": str(manifest_p),
                            "data_root": str(data_root),
                            "split": "val",
                            "tasks": ["det"],
                            "image_size": [64, 128],
                        },
                    },
                ],
                repeat_factors=[1, 2],
            )
            self.assertEqual(len(combo), 3)
            batch = partial_label_collate_fn([combo[0], combo[1]])
            self.assertEqual(batch.task_masks["det"].tolist(), [True, True])
            self.assertEqual(batch.task_masks["drivable"].tolist(), [True, False])
            self.assertEqual(batch.task_masks["lane"].tolist(), [True, False])

            # 4) Weather/timeofday filter + partial weight warm-start (_load_partial_weights)
            night_ds = BDD100KDrivingDataset(
                manifest_path=str(manifest_p),
                data_root=str(data_root),
                split="val",
                tasks=("lane",),
                image_size=(64, 128),
                timeofday_filter=("night",),
            )
            self.assertEqual(len(night_ds), 1)
            self.assertEqual(night_ds[0]["meta"]["timeofday"], "night")

            cfg_a = load_config("configs/hscm_lane_bdd100k.yaml")
            cfg_b = load_config("configs/hscm_lane_bdd100k.yaml")
            mod_a = build_model(cfg_a.model)
            ckpt_p = root / "init.pt"
            torch.save({"model": mod_a.state_dict()}, ckpt_p)
            mod_b = build_model(cfg_b.model)
            matched, total = _load_partial_weights(mod_b, ckpt_p)
            self.assertEqual(matched, total)

    def test_binary_and_multiclass_seg_evaluators_with_all_false_mask(self) -> None:
        ev_bin = BinarySegEvaluator()
        # Even if target is list of empty dicts when all task_masks are False, must safely no-op.
        ev_bin.update(
            {"logits": torch.zeros((2, 2, 8, 8))},
            [{}, {}],
            valid_mask=torch.tensor([False, False]),
        )
        gt = torch.zeros((1, 8, 8))
        gt[:, :4, :] = 1.0
        logits = torch.full((1, 1, 8, 8), -10.0)
        logits[:, :, :4, :] = 10.0
        ev_bin.update({"logits": logits}, {"mask": gt}, valid_mask=torch.tensor([True]))
        m = ev_bin.compute()
        self.assertAlmostEqual(m["iou"], 1.0, places=5)
        self.assertAlmostEqual(m["miou"], 1.0, places=5)

        ev_mc = MultiClassSegEvaluator(num_classes=3)
        ev_mc.update({"logits": torch.zeros((2, 3, 8, 8))}, [{}, {}], valid_mask=torch.tensor([False, False]))
        tgt_mc = torch.tensor([[[0, 1], [2, 0]]], dtype=torch.long)
        lg_mc = torch.zeros((1, 3, 2, 2))
        lg_mc[0, 0, 0, 0] = 5.0
        lg_mc[0, 1, 0, 1] = 5.0
        lg_mc[0, 2, 1, 0] = 5.0
        lg_mc[0, 0, 1, 1] = 5.0
        ev_mc.update({"logits": lg_mc}, {"mask": tgt_mc})
        mm = ev_mc.compute()
        self.assertAlmostEqual(mm["miou"], 1.0, places=5)
        self.assertAlmostEqual(mm["fg_miou"], 1.0, places=5)
        self.assertAlmostEqual(mm["bin_miou"], 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
