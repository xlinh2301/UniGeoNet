"""Abstract base contract for task-specific prediction heads."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

import torch.nn as nn

from core.types import FeaturePyramid


class BaseTaskHead(nn.Module, ABC):
    """Base interface for detection, instance segmentation, lane, and drivable heads."""

    def __init__(
        self,
        task_name: str,
        in_channels: dict[str, int],
        in_strides: dict[str, int],
        in_stages: Sequence[str] | None = None,
    ) -> None:
        super().__init__()
        self.task_name = task_name
        stages = tuple(in_stages) if in_stages is not None else tuple(in_channels.keys())
        missing = [s for s in stages if s not in in_channels]
        if missing:
            raise ValueError(
                f"Head '{task_name}' requires stages {missing} not provided by feature pyramid "
                f"(available: {sorted(in_channels.keys())})"
            )
        self.in_stages = stages
        self.in_channels = {s: in_channels[s] for s in stages}
        self.in_strides = {s: in_strides[s] for s in stages}

    @abstractmethod
    def forward(
        self,
        features: FeaturePyramid,
        image_size: tuple[int, int],
        targets: Any = None,
        aux_inputs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Produce structured task predictions from multi-scale feature maps."""
