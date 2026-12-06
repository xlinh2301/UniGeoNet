"""Model package exposing builders and registering built-in components."""

from . import backbones, heads, necks
from .meta_arch import UnifiedPerceptionNet, build_model

__all__ = [
    "UnifiedPerceptionNet",
    "build_model",
    "backbones",
    "necks",
    "heads",
]
