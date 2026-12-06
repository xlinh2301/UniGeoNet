"""Neck base contract and all paper-specific feature-pyramid / context necks."""

from .base import BaseBackboneNeck
from .fpn import IdentityNeck, SimpleFPNNeck
from .triloop_neck import HybridLoopPANNeck, LoopPANNeck
from .unigeo_neck import UniGeoPANNeck
from .paper_necks import (
    CAAMNeck,
    DilatedEncoderNeck,
    HSCMNeck,
    SPPPANNeck,
    UMobileViTDecoderNeck,
)

__all__ = [
    "BaseBackboneNeck",
    "IdentityNeck",
    "SimpleFPNNeck",
    "DilatedEncoderNeck",
    "HSCMNeck",
    "CAAMNeck",
    "SPPPANNeck",
    "UMobileViTDecoderNeck",
    "LoopPANNeck",
    "HybridLoopPANNeck",
]
