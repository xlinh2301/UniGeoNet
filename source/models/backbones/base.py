"""Abstract base contract for multi-scale vision backbones."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from core.types import FeaturePyramid


class BaseBackbone(nn.Module, ABC):
    """Base interface every backbone must satisfy.

    Subclasses return a dict mapping canonical stride keys (``s4``, ``s8``,
    ``s16``, ``s32``) to 4D feature tensors and declare matching ``out_channels``
    and ``out_strides`` metadata.
    """

    @property
    @abstractmethod
    def out_channels(self) -> dict[str, int]:
        """Mapping from stage key (e.g. ``s8``) to output channel count."""

    @property
    @abstractmethod
    def out_strides(self) -> dict[str, int]:
        """Mapping from stage key (e.g. ``s8``) to spatial downsampling stride."""

    @abstractmethod
    def forward(self, x: torch.Tensor) -> FeaturePyramid:
        """Extract multi-scale features from input tensor ``(B, C, H, W)``."""
