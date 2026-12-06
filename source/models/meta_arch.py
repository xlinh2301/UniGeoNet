"""Config-driven UnifiedPerceptionNet assembling backbone, optional neck, and task heads."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from core.config import ModelConfig
from core.registry import BACKBONES, HEADS, MODELS, NECKS, build_from_cfg


@MODELS.register("UnifiedPerceptionNet")
class UnifiedPerceptionNet(nn.Module):
    """Modular single- or multi-task perception model configured entirely via YAML."""

    def __init__(
        self,
        backbone: nn.Module,
        heads: dict[str, nn.Module],
        neck: nn.Module | list[nn.Module] | None = None,
        freeze: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        if isinstance(neck, (list, tuple)):
            self.neck: nn.Module | None = nn.ModuleList(neck)
        else:
            self.neck = neck
        self.heads = nn.ModuleDict(heads)
        self._freeze_targets = list(freeze or [])
        self._apply_freeze(self._freeze_targets)

    def train(self, mode: bool = True) -> "UnifiedPerceptionNet":
        super().train(mode)
        # Keep explicitly frozen modules in eval mode (e.g. frozen BatchNorm stats).
        if mode and self._freeze_targets:
            self._apply_freeze(self._freeze_targets)
        return self

    def _apply_freeze(self, freeze_targets: list[str]) -> None:
        for target in freeze_targets:
            if target == "backbone":
                self.backbone.requires_grad_(False)
                self.backbone.eval()
            elif target == "neck":
                if self.neck is None:
                    raise ValueError("Cannot freeze 'neck' when model.neck is None")
                self.neck.requires_grad_(False)
                self.neck.eval()
            elif target.startswith("heads."):
                head_name = target.split(".", 1)[1]
                if head_name not in self.heads:
                    raise ValueError(f"Cannot freeze unknown head '{head_name}'")
                self.heads[head_name].requires_grad_(False)
                self.heads[head_name].eval()
            else:
                raise ValueError(
                    f"Unsupported freeze target '{target}'. Expected 'backbone', 'neck', or 'heads.<task>'."
                )

    def forward(
        self,
        images: torch.Tensor,
        targets: dict[str, Any] | None = None,
    ) -> dict[str, dict[str, Any]]:
        image_size = (int(images.shape[-2]), int(images.shape[-1]))
        feats = self.backbone(images)
        if isinstance(self.neck, nn.ModuleList):
            for neck_mod in self.neck:
                feats = neck_mod(feats)
        elif self.neck is not None:
            feats = self.neck(feats)

        outputs: dict[str, dict[str, Any]] = {}
        for task_name, head in self.heads.items():
            task_target = targets.get(task_name) if targets is not None else None
            outputs[task_name] = head(
                feats,
                image_size=image_size,
                targets=task_target,
                aux_inputs=outputs,
            )
            if task_name == "ins_seg":
                outputs[task_name]["input_image"] = images
        return outputs


def build_model(cfg: ModelConfig) -> nn.Module:
    """Construct a complete model from ``ModelConfig``, wiring channels automatically."""
    if cfg.type != "UnifiedPerceptionNet":
        # Allow custom top-level meta-architectures registered in MODELS.
        return build_from_cfg(
            {"type": cfg.type, "params": cfg.model_dump(exclude={"type"})},
            MODELS,
        )

    backbone = build_from_cfg(cfg.backbone, BACKBONES)
    feat_channels = backbone.out_channels
    feat_strides = backbone.out_strides

    neck: nn.Module | list[nn.Module] | None = None
    if cfg.neck is not None:
        neck_cfgs = cfg.neck if isinstance(cfg.neck, list) else [cfg.neck]
        built_necks: list[nn.Module] = []
        for neck_cfg in neck_cfgs:
            n = build_from_cfg(
                neck_cfg,
                NECKS,
                in_channels=feat_channels,
                in_strides=feat_strides,
            )
            feat_channels = n.out_channels
            feat_strides = n.out_strides
            built_necks.append(n)
        neck = built_necks[0] if len(built_necks) == 1 else built_necks

    heads: dict[str, nn.Module] = {}
    for task_name, head_cfg in cfg.heads.items():
        heads[task_name] = build_from_cfg(
            head_cfg,
            HEADS,
            task_name=task_name,
            in_channels=feat_channels,
            in_strides=feat_strides,
        )

    return UnifiedPerceptionNet(
        backbone=backbone,
        neck=neck,
        heads=heads,
        freeze=cfg.freeze,
    )
