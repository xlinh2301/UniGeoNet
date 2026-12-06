"""Dataset contracts, partial-label collation, synthetic and real dataset adapters."""

from .base import BaseMultiTaskDataset, build_dataloader, partial_label_collate_fn
from .bdd100k_driving import BDD100KDrivingDataset, CombinedMultiTaskDataset
from .bdd100k_ins import BDD100KInsSegDataset
from .coco_ins import COCODetSegDataset
from .manifest_lock import compute_file_sha256, verify_and_load_manifest
from .synthetic import SyntheticDrivingDataset
from .tusimple_lane import TuSimpleLaneDataset
from .lane_poly_dataset import LanePolyDataset
from .samplers import ChildGroupedBatchSampler, FixedRatioBatchSampler

__all__ = [
    "BaseMultiTaskDataset",
    "partial_label_collate_fn",
    "build_dataloader",
    "SyntheticDrivingDataset",
    "BDD100KInsSegDataset",
    "BDD100KDrivingDataset",
    "CombinedMultiTaskDataset",
    "COCODetSegDataset",
    "TuSimpleLaneDataset",
    "LanePolyDataset",
    "compute_file_sha256",
    "verify_and_load_manifest",
    "ChildGroupedBatchSampler",
    "FixedRatioBatchSampler",
]
