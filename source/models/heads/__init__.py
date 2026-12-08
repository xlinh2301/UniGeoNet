"""Task head base contract and all paper-specific detection, mask, and segmentation heads."""

from .base import BaseTaskHead
from .box_det_head import SimpleDetHead
from .centerline_lane_head import CenterlineOffsetLaneHead
from .decoder_seg_heads import DualBranchSegHead, UMobileViTSegHead, UpConvSegHead
from .dense_seg_head import DenseSegHead
from .projected_fusion_head import ProjectedFusionSegHead
from .prototype_ins_head import PrototypeInsSegHead
from .cond_kernel_ins_head import CondKernelInsHead
from .quantlane_head import QuantLaneRowHead
from .roadgraph_head import SegFormerMLPHead
from .roi_sam_mask_head import RoISAMMaskHead
from .sublane_head import SubLaneHead
from .tood_head import TOODDetHead
from .yolo_head import YOLODetectHead
from .anchor_free_det_head import AnchorFreeDetHead
from .unigeo_lane_head import UniGeoLaneHead
from .dual_geo_lane_head import DualGeoLaneHead
from .dual_seg_lane_head import DualSegLaneHead
from .laneaf_head import LaneAFHead

__all__ = [
    "BaseTaskHead",
    "DenseSegHead",
    "SimpleDetHead",
    "TOODDetHead",
    "RoISAMMaskHead",
    "PrototypeInsSegHead",
    "CondKernelInsHead",
    "YOLODetectHead",
    "ProjectedFusionSegHead",
    "UpConvSegHead",
    "CenterlineOffsetLaneHead",
    "DualBranchSegHead",
    "UMobileViTSegHead",
    "QuantLaneRowHead",
    "SegFormerMLPHead",
    "SubLaneHead",
]
