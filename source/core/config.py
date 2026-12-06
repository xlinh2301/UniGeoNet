"""YAML configuration loader with ``_base_`` inheritance, CLI overrides, and Pydantic validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    """Base schema forbidding unknown config keys to catch typos early."""

    model_config = ConfigDict(extra="forbid")


class ComponentConfig(StrictModel):
    """Generic registered component configuration: ``type`` + ``params``."""

    type: str
    params: dict[str, Any] = Field(default_factory=dict)


class ModelConfig(StrictModel):
    """Config for a complete single-task or multi-task model."""

    type: str = "UnifiedPerceptionNet"
    backbone: ComponentConfig
    neck: ComponentConfig | list[ComponentConfig] | None = None
    heads: dict[str, ComponentConfig]
    freeze: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_non_empty_heads(self) -> "ModelConfig":
        if not self.heads:
            raise ValueError("ModelConfig.heads must define at least one task head")
        return self


class LossConfig(StrictModel):
    """Multi-task loss composer configuration."""

    type: str = "MultiTaskLossComposer"
    weighting: Literal["fixed", "uncertainty"] = "fixed"
    tasks: dict[str, ComponentConfig]
    task_weights: dict[str, float] = Field(default_factory=dict)


class DatasetConfig(StrictModel):
    """Train/val/test dataset and dataloader configuration."""

    train: ComponentConfig
    val: ComponentConfig | None = None
    test: ComponentConfig | None = None
    batch_size: int = Field(default=4, ge=1)
    num_workers: int = Field(default=0, ge=0)
    pin_memory: bool = False
    train_sampler: ComponentConfig | None = None


class TrainConfig(StrictModel):
    """Optimization and runtime training settings."""

    epochs: int = Field(default=1, ge=1)
    batch_size: int | None = Field(default=None, ge=1)
    init_from: str | None = None
    init_paper_checkpoint: str | None = None
    max_steps_per_epoch: int | None = Field(default=None, ge=1)
    grad_accum_steps: int = Field(default=1, ge=1)
    optimizer: ComponentConfig = Field(
        default_factory=lambda: ComponentConfig(
            type="AdamW", params={"lr": 1e-3, "weight_decay": 1e-4}
        )
    )
    lr_scheduler: Literal["multistep", "cosine", "poly"] = "multistep"
    lr_milestones: list[int] = Field(default_factory=list)
    lr_gamma: float = Field(default=0.1, gt=0.0, le=1.0)
    warmup_iters: int = Field(default=0, ge=0)
    warmup_epochs: int = Field(default=0, ge=0)
    min_lr_ratio: float = Field(default=0.01, ge=0.0, le=1.0)
    poly_power: float = Field(default=1.5, gt=0.0)
    ema_decay: float | None = Field(default=None, gt=0.0, lt=1.0)
    amp: bool = False
    grad_clip_norm: float | None = Field(default=1.0, gt=0.0)
    log_interval: int = Field(default=10, ge=1)
    output_dir: str = "runs/default"
    best_metric: str = "val/loss_total"
    best_mode: Literal["min", "max"] = "min"
    save_every_epoch: bool = False
    results_csv: str | None = None


class EvalConfig(StrictModel):
    """Evaluation settings per task."""

    tasks: list[str] = Field(default_factory=list)
    evaluators: dict[str, ComponentConfig] = Field(default_factory=dict)
    batch_size: int = Field(default=4, ge=1)


class ExperimentConfig(StrictModel):
    """Top-level configuration controlling one paper/model experiment."""

    name: str
    seed: int = 42
    deterministic: bool = False
    device: str = "auto"
    model: ModelConfig
    loss: LossConfig
    dataset: DatasetConfig
    train: TrainConfig = Field(default_factory=TrainConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
    tags: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_task_consistency(self) -> "ExperimentConfig":
        head_tasks = set(self.model.heads.keys())
        loss_tasks = set(self.loss.tasks.keys())
        missing_losses = head_tasks - loss_tasks
        if missing_losses:
            raise ValueError(
                f"Head tasks missing from loss.tasks: {sorted(missing_losses)}"
            )
        extra_losses = loss_tasks - head_tasks
        if extra_losses:
            raise ValueError(
                f"Loss tasks without matching model head: {sorted(extra_losses)}"
            )
        unknown_weights = set(self.loss.task_weights.keys()) - head_tasks
        if unknown_weights:
            raise ValueError(
                f"task_weights specified for unknown tasks: {sorted(unknown_weights)}"
            )
        return self


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` onto ``base`` without mutating inputs."""
    result = dict(base)
    for key, val in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(val, dict):
            # Replacing a typed component with a different type drops incompatible old params.
            if "type" in result[key] and "type" in val and result[key]["type"] != val["type"]:
                result[key] = _deep_merge({}, val)
            else:
                result[key] = _deep_merge(result[key], val)
        else:
            result[key] = val
    return result


def _load_yaml_with_bases(
    path: Path, seen: set[Path] | None = None
) -> dict[str, Any]:
    resolved = path.resolve()
    visited = set() if seen is None else set(seen)
    if resolved in visited:
        raise ValueError(f"Circular _base_ reference detected at {resolved}")
    visited.add(resolved)

    if not resolved.is_file():
        raise FileNotFoundError(f"Config file not found: {resolved}")

    with resolved.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise TypeError(f"Top-level YAML in {resolved} must be a mapping")

    bases = raw.pop("_base_", None)
    merged: dict[str, Any] = {}
    if bases is not None:
        base_list = [bases] if isinstance(bases, str) else list(bases)
        for rel in base_list:
            base_path = (resolved.parent / rel).resolve()
            merged = _deep_merge(merged, _load_yaml_with_bases(base_path, visited))

    return _deep_merge(merged, raw)


def _apply_dotlist_overrides(
    data: dict[str, Any], overrides: list[str]
) -> dict[str, Any]:
    result = _deep_merge({}, data)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override '{item}' must have form key.subkey=value")
        key_path, raw_val = item.split("=", 1)
        parts = [p.strip() for p in key_path.split(".") if p.strip()]
        if not parts:
            raise ValueError(f"Empty key path in override '{item}'")
        parsed_val = yaml.safe_load(raw_val)
        cursor = result
        for part in parts[:-1]:
            nxt = cursor.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                cursor[part] = nxt
            cursor = nxt
        cursor[parts[-1]] = parsed_val
    return result


def load_config(
    path: str | Path,
    overrides: list[str] | None = None,
) -> ExperimentConfig:
    """Load YAML config (resolving ``_base_``), apply dotlist overrides, and validate."""
    merged = _load_yaml_with_bases(Path(path))
    if overrides:
        merged = _apply_dotlist_overrides(merged, overrides)
    return ExperimentConfig.model_validate(merged)
