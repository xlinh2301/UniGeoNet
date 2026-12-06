"""Abstract base contract for feature-pyramid necks."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch.nn as nn

from core.types import FeaturePyramid


class BaseBackboneNeck(nn.Module, ABC):
    """Transforms backbone feature pyramids before task heads."""

    def __init__(
        self,
        in_channels: dict[str, int],
        in_strides: dict[str, int],
    ) -> None:
        super().__init__()
        self._in_channels = dict(in_channels)
        self._in_strides = dict(in_strides)

    @property
    @abstractmethod
    def out_channels(self) -> dict[str, int]:
        """Mapping from output stage key to channel dimension."""

    @property
    @abstractmethod
    def out_strides(self) -> dict[str, int]:
        """Mapping from output stage key to spatial stride."""

    @abstractmethod
    def forward(self, features: FeaturePyramid) -> FeaturePyramid:
        """Transform backbone features into neck feature pyramid."""
