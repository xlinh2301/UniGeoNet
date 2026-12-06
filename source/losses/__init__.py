"""Loss package registering built-in and paper-specific task losses."""

from .base import BaseTaskLoss, slice_valid_predictions, slice_valid_targets
from .centerline_loss import CenterlineOffsetSegLoss
from .cond_kernel_loss import CondKernelInsLoss
from .det_losses import (
    DummyDenseDetLoss,
    QuantLaneLoss,
    RoIMaskBCELoss,
    TOODDetLoss,
    YOLODetLoss,
)
from .sublane_loss import SubLaneLoss
from .yolov5_det_loss import YOLOv5DetLoss
from .anchor_free_det_loss import AnchorFreeDetLoss
from .unigeo_lane_loss import UniGeoLaneLoss
from .dual_geo_lane_loss import DualGeoLaneLoss
from .dual_seg_lane_loss import DualSegLaneLoss
from .laneaf_loss import LaneAFLoss
from .multitask_loss import MultiTaskLossComposer, build_loss
from .seg_losses import (
    BinaryFocalLoss,
    ClDiceLoss,
    CombinedSegLoss,
    CrossEntropySegLoss,
    FocalTverskyLoss,
    MulticlassFocalLoss,
    MulticlassTverskyLoss,
)

__all__ = [
    "BaseTaskLoss",
    "slice_valid_predictions",
    "slice_valid_targets",
    "BinaryFocalLoss",
    "FocalTverskyLoss",
    "MulticlassFocalLoss",
    "MulticlassTverskyLoss",
    "ClDiceLoss",
    "CombinedSegLoss",
    "CenterlineOffsetSegLoss",
    "CondKernelInsLoss",
    "CrossEntropySegLoss",
    "DummyDenseDetLoss",
    "TOODDetLoss",
    "RoIMaskBCELoss",
    "YOLODetLoss",
    "QuantLaneLoss",
    "MultiTaskLossComposer",
    "build_loss",
]
