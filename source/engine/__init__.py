"""Training, evaluation, and profiling engine."""

from .metrics import (
    BaseEvaluator,
    BinarySegEvaluator,
    COCOEvaluator,
    MultiClassSegEvaluator,
    QuantLaneEvaluator,
    benchmark_model,
    build_evaluators,
    upsert_results_csv,
)
from .trainer import Trainer

__all__ = [
    "BaseEvaluator",
    "BinarySegEvaluator",
    "COCOEvaluator",
    "MultiClassSegEvaluator",
    "QuantLaneEvaluator",
    "benchmark_model",
    "build_evaluators",
    "upsert_results_csv",
    "Trainer",
]
from . import lane_eval  # noqa: F401,E402 - registers LaneMultiWidthEvaluator
