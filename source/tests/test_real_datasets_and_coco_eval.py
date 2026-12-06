"""Unit tests for locked manifests, real dataset adapters, TOOD/RoI heads, COCOEvaluator, and Trainer CSV/ckpts."""

from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import datasets  # noqa: F401
import losses  # noqa: F401
import models  # noqa: F401
from core.config import load_config
from datasets import (
    BDD100KInsSegDataset,
    COCODetSegDataset,
    build_dataloader,
    verify_and_load_manifest,
)
from engine import COCOEvaluator, QuantLaneEvaluator, Trainer
from losses import RoIMaskBCELoss, TOODDetLoss, build_loss
from models import build_model
from models.heads import RoISAMMaskHead, TOODDetHead, YOLODetectHead
from models.paper_checkpoints import load_paper_checkpoint

CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"


def _write_fake_bdd_pair(
    img_path: Path, msk_path: Path, cat_id: int = 3, inst_id: int = 1, pixel_val: int = 120
) -> None:
    img = Image.fromarray(np.full((64, 96, 3), pixel_val, dtype=np.uint8), mode="RGB")
    img.save(img_path)
    rgba = np.zeros((64, 96, 4), dtype=np.uint8)
    rgba[16:48, 24:72, 0] = cat_id  # R = class 1..8
    rgba[16:48, 24:72, 3] = inst_id  # A = instance id
    Image.fromarray(rgba, mode="RGBA").save(msk_path)


class TestLockedManifestAndRealDatasets(unittest.TestCase):
    def test_bdd10k_manifest_lock_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            img_dir = data_dir / "bdd/images"
            msk_dir = data_dir / "bdd/masks"
            img_dir.mkdir(parents=True)
            msk_dir.mkdir(parents=True)

            _write_fake_bdd_pair(
                img_dir / "clip1-01.jpg", msk_dir / "clip1-01.png", cat_id=1, inst_id=1, pixel_val=120
            )
            _write_fake_bdd_pair(
                img_dir / "clip2-01.jpg", msk_dir / "clip2-01.png", cat_id=3, inst_id=1, pixel_val=180
            )

            manifest_path = root / "manifests/bdd_manifest.csv"
            manifest_path.parent.mkdir(parents=True)
            rows = []
            for sid, sp in [("clip1-01", "train"), ("clip2-01", "test")]:
                ip = img_dir / f"{sid}.jpg"
                mp = msk_dir / f"{sid}.png"
                isha = hashlib.sha256(ip.read_bytes()).hexdigest()
                msha = hashlib.sha256(mp.read_bytes()).hexdigest()
                rows.append(
                    {
                        "sample_id": sid,
                        "clip_id": sid.split("-")[0],
                        "split": sp,
                        "image_relpath": str(ip.relative_to(data_dir)),
                        "mask_relpath": str(mp.relative_to(data_dir)),
                        "image_sha256": isha,
                        "mask_sha256": msha,
                    }
                )
            with manifest_path.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

            split_hashes = {}
            for r in rows:
                split_hashes[r["split"]] = hashlib.sha256(
                    f"{r['sample_id']}:{r['image_sha256']}:{r['mask_sha256']}\n".encode()
                ).hexdigest()
            lock_path = root / "manifests/bdd.lock.json"
            lock_path.write_text(
                json.dumps(
                    {
                        "manifest_file": manifest_path.name,
                        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                        "split_hashes": split_hashes,
                    }
                ),
                encoding="utf-8",
            )

            ds_train = BDD100KInsSegDataset(
                manifest_path=str(manifest_path),
                data_root=str(data_dir),
                split="train",
                image_size=(64, 96),
            )
            self.assertEqual(len(ds_train), 1)
            item = ds_train[0]
            self.assertEqual(item["image"].shape, (3, 64, 96))
            self.assertEqual(int(item["targets"]["det"]["labels"][0].item()), 0)  # cat_id=1 -> label=0
            self.assertEqual(item["targets"]["ins_seg"]["masks"].shape, (1, 64, 96))

            # Tamper manifest CSV -> lock verification must fail loudly.
            with manifest_path.open("a", encoding="utf-8") as fh:
                fh.write("\n")
            with self.assertRaises(RuntimeError):
                verify_and_load_manifest(manifest_path, split="train")

    def test_coco_evaluator_exact_match_and_empty_handling(self) -> None:
        ev = COCOEvaluator(iou_types=("bbox", "segm"), mask_threshold=0.5, rescale_to_ori=True)
        gt_mask = torch.zeros((1, 64, 96), dtype=torch.uint8)
        gt_mask[0, 10:40, 20:70] = 1
        targets = [
            {
                "boxes": torch.tensor([[20.0, 10.0, 70.0, 40.0]], dtype=torch.float32),
                "labels": torch.tensor([2], dtype=torch.long),
                "masks": gt_mask,
            }
        ]
        mask_logits = torch.full((1, 8, 28, 28), 6.0, dtype=torch.float32)
        preds = {
            "mask_logits": mask_logits,
            "roi_boxes": torch.tensor([[20.0, 10.0, 70.0, 40.0]], dtype=torch.float32),
            "roi_batch_idx": torch.tensor([0], dtype=torch.long),
            "roi_labels": torch.tensor([2], dtype=torch.long),
            "roi_scores": torch.tensor([0.99], dtype=torch.float32),
        }
        meta = [{"ori_shape": (64, 96), "img_shape": (64, 96), "scale_xy": (1.0, 1.0)}]
        ev.update(preds, targets, valid_mask=torch.tensor([True]), meta=meta)
        metrics = ev.compute()
        self.assertGreater(metrics["box_AP"], 0.99)
        self.assertGreater(metrics["segm_AP"], 0.99)

        # Empty predictions check
        ev2 = COCOEvaluator(iou_types=("bbox", "segm"))
        empty_preds = {
            "mask_logits": torch.zeros((0, 8, 28, 28)),
            "roi_boxes": torch.zeros((0, 4)),
            "roi_batch_idx": torch.zeros((0,), dtype=torch.long),
            "roi_labels": torch.zeros((0,), dtype=torch.long),
            "roi_scores": torch.zeros((0,)),
        }
        ev2.update(empty_preds, targets, meta=meta)
        self.assertEqual(ev2.compute()["box_AP"], 0.0)
        self.assertEqual(ev2.compute()["segm_AP"], 0.0)

    def test_roi_head_never_uses_gt_boxes_in_eval_mode(self) -> None:
        head = RoISAMMaskHead(
            task_name="ins_seg",
            in_channels={"s32": 32},
            in_strides={"s32": 32},
            in_stages=("s32",),
            num_classes=4,
            roi_size=7,
            conv_out_channels=16,
            num_convs=1,
            sam_on=True,
        )
        head.eval()
        feats = {"s32": torch.randn(1, 32, 4, 4)}
        gt_targets = [{"boxes": torch.tensor([[10.0, 10.0, 50.0, 50.0]]), "labels": torch.tensor([1])}]
        aux = {
            "det": {
                "proposals": [
                    {
                        "boxes": torch.tensor([[20.0, 20.0, 40.0, 40.0]]),
                        "scores": torch.tensor([0.8]),
                        "labels": torch.tensor([2]),
                    }
                ]
            }
        }
        out = head(feats, image_size=(128, 128), targets=gt_targets, aux_inputs=aux)
        self.assertTrue(torch.allclose(out["roi_boxes"], torch.tensor([[20.0, 20.0, 40.0, 40.0]])))
        self.assertEqual(int(out["roi_labels"][0].item()), 2)
        self.assertAlmostEqual(float(out["roi_scores"][0].item()), 0.8, places=5)

    def test_tood_loss_uniform_and_task_aligned_phases(self) -> None:
        head = TOODDetHead(
            task_name="det",
            in_channels={"s32": 32},
            in_strides={"s32": 32},
            in_stages=("s32",),
            num_classes=4,
            feat_channels=32,
            stacked_convs=2,
        )
        loss_fn = TOODDetLoss(initial_epoch=2, topk_init=3, topk_align=5)
        feats = {"s32": torch.randn(2, 32, 4, 4, requires_grad=True)}
        targets = [
            {"boxes": torch.tensor([[16.0, 16.0, 80.0, 80.0]]), "labels": torch.tensor([1])},
            {"boxes": torch.zeros((0, 4)), "labels": torch.zeros((0,), dtype=torch.long)},
        ]
        preds = head(feats, image_size=(128, 128), targets=targets)

        loss_fn.set_epoch(1)
        l1, _ = loss_fn(preds, targets)
        self.assertTrue(torch.isfinite(l1))

        loss_fn.set_epoch(5)
        l2, _ = loss_fn(preds, targets)
        self.assertTrue(torch.isfinite(l2))
        l2.backward()

    def test_trainer_saves_only_best_last_and_writes_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            out_dir = tmp_p / "run1"
            csv_path = tmp_p / "results_summary.csv"
            cfg = load_config(
                CONFIGS_DIR / "unipercepnet_s.yaml",
                overrides=[
                    "device=cpu",
                    f"train.output_dir={out_dir.as_posix()}",
                    "train.epochs=2",
                    "train.max_steps_per_epoch=2",
                    "train.grad_accum_steps=2",
                    "train.warmup_iters=1",
                    "train.lr_milestones=[1]",
                    f"train.results_csv={csv_path.as_posix()}",
                    "dataset.train.params.length=4",
                    "dataset.val.params.length=2",
                ],
            )
            cfg.dataset.test = cfg.dataset.val
            expected_tasks = tuple(cfg.model.heads.keys())
            model = build_model(cfg.model)
            loss_fn = build_loss(cfg.loss)
            train_loader = build_dataloader(cfg.dataset, split="train", expected_tasks=expected_tasks)
            val_loader = build_dataloader(cfg.dataset, split="val", expected_tasks=expected_tasks)
            test_loader = build_dataloader(cfg.dataset, split="test", expected_tasks=expected_tasks)

            trainer = Trainer(cfg, model, loss_fn, train_loader, val_loader, test_loader=test_loader)
            summary = trainer.fit()

            pts = sorted(p.name for p in out_dir.glob("*.pt*"))
            self.assertEqual(pts, ["best.pt", "last.pt"])
            self.assertTrue(csv_path.is_file())
            with csv_path.open("r", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 1)
            self.assertIn("test/loss_total", rows[0])

    def test_coco_dataset_category_remap_ignores_unmapped_classes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "val2017"
            img_dir.mkdir(parents=True)
            img_p = img_dir / "000001.jpg"
            Image.fromarray(np.full((64, 96, 3), 90, dtype=np.uint8), mode="RGB").save(img_p)
            ann_p = root / "instances.json"
            ann_p.write_text(
                json.dumps(
                    {
                        "images": [{"id": 1, "file_name": "000001.jpg", "height": 64, "width": 96}],
                        "categories": [
                            {"id": 1, "name": "person"},
                            {"id": 3, "name": "car"},
                            {"id": 18, "name": "dog"},
                        ],
                        "annotations": [
                            {
                                "id": 1,
                                "image_id": 1,
                                "category_id": 18,
                                "bbox": [10, 10, 20, 20],
                                "segmentation": [[10, 10, 30, 10, 30, 30, 10, 30]],
                                "area": 400,
                                "iscrowd": 0,
                            },
                            {
                                "id": 2,
                                "image_id": 1,
                                "category_id": 3,
                                "bbox": [20, 15, 30, 25],
                                "segmentation": [[20, 15, 50, 15, 50, 40, 20, 40]],
                                "area": 750,
                                "iscrowd": 0,
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            ds = COCODetSegDataset(
                images_dir=str(img_dir),
                ann_file=str(ann_p),
                image_size=(64, 96),
                category_remap={1: 0, 3: 2},
            )
            item = ds[0]
            self.assertEqual(item["targets"]["det"]["labels"].tolist(), [2])
            self.assertEqual(item["targets"]["ins_seg"]["masks"].shape[0], 1)

    def test_quant_lane_evaluator_and_yolo_proposals(self) -> None:
        qev = QuantLaneEvaluator(bin_tolerance=1, vert_thr=0.5)
        cls_logits = torch.full((1, 4, 8, 16), -5.0)
        cls_logits[0, 0, :, 5] = 5.0
        vert_logits = torch.full((1, 4, 8, 1), -5.0)
        vert_logits[0, 0, :, 0] = 5.0
        cls_bins = torch.zeros((1, 4, 8), dtype=torch.long)
        cls_bins[0, 0, :] = 5
        vert_mask = torch.zeros((1, 4, 8), dtype=torch.float32)
        vert_mask[0, 0, :] = 1.0
        qev.update(
            {"cls_logits": cls_logits, "vert_logits": vert_logits},
            {"cls_bins": cls_bins, "vert_mask": vert_mask},
        )
        qm = qev.compute()
        self.assertGreater(qm["lane_acc"], 0.99)
        self.assertGreater(qm["f1"], 0.99)

        yh = YOLODetectHead(
            task_name="det",
            in_channels={"det_s8": 16, "det_s16": 16, "det_s32": 16},
            in_strides={"det_s8": 8, "det_s16": 16, "det_s32": 32},
            score_thr=0.01,
        )
        yh.eval()
        feats = {
            "det_s8": torch.randn(1, 16, 8, 8),
            "det_s16": torch.randn(1, 16, 4, 4),
            "det_s32": torch.randn(1, 16, 2, 2),
        }
        out = yh(feats, image_size=(64, 64))
        self.assertIn("proposals", out)
        self.assertEqual(len(out["proposals"]), 1)
        self.assertEqual(set(out["proposals"][0].keys()), {"boxes", "scores", "labels"})


if __name__ == "__main__":
    unittest.main()
