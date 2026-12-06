"""Core primitives: registries, typed contracts, config validation, and seeding."""

from .config import (
    ComponentConfig,
    DatasetConfig,
    EvalConfig,
    ExperimentConfig,
    LossConfig,
    ModelConfig,
    TrainConfig,
    load_config,
)
from .registry import (
    BACKBONES,
    DATASETS,
    EVALUATORS,
    HEADS,
    LOSSES,
    MODELS,
    NECKS,
    Registry,
    build_from_cfg,
)
from .seed import get_device, set_seed
from .types import FeaturePyramid, MultiTaskBatch, TaskSpec

__all__ = [
    "BACKBONES",
    "DATASETS",
    "EVALUATORS",
    "HEADS",
    "LOSSES",
    "MODELS",
    "NECKS",
    "Registry",
    "build_from_cfg",
    "ComponentConfig",
    "DatasetConfig",
    "EvalConfig",
    "ExperimentConfig",
    "LossConfig",
    "ModelConfig",
    "TrainConfig",
    "load_config",
    "FeaturePyramid",
    "MultiTaskBatch",
    "TaskSpec",
    "set_seed",
    "get_device",
]
