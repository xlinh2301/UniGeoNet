"""Local backbone checkpoint loader supporting Torchvision and OpenMMLab formats."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


def load_backbone_weights(
    backbone: nn.Module,
    ckpt_path: str | Path,
    format_hint: str = "auto",
) -> tuple[int, int]:
    """Load local ImageNet pretrained weights into ``ResNetBackbone`` or ``RegNetBackbone``.

    Returns ``(matched_tensors, total_target_tensors)``. Raises if zero keys match.
    """
    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"Backbone pretrained checkpoint not found: {p}")

    raw = torch.load(p, map_location="cpu", weights_only=False)
    sd = raw.get("state_dict", raw.get("model", raw)) if isinstance(raw, dict) else raw
    if not isinstance(sd, dict):
        raise TypeError(f"Unsupported checkpoint structure in {p}: {type(sd).__name__}")

    own = backbone.state_dict()
    is_openmmlab = format_hint == "openmmlab" or (
        format_hint == "auto" and any(k.startswith("backbone.") for k in sd)
    )

    mapped: dict[str, torch.Tensor] = {}
    if is_openmmlab:
        stage_map = {
            "layer1": "stages.s4",
            "layer2": "stages.s8",
            "layer3": "stages.s16",
            "layer4": "stages.s32",
        }
        for k, v in sd.items():
            sub = k[len("backbone.") :] if k.startswith("backbone.") else k
            if sub.startswith("conv1."):
                nk = "stem.0." + sub[len("conv1.") :]
            elif sub.startswith("bn1."):
                nk = "stem.1." + sub[len("bn1.") :]
            elif "." in sub:
                head, rest = sub.split(".", 1)
                nk = f"{stage_map[head]}.{rest}" if head in stage_map else sub
            else:
                nk = sub
            if nk in own and own[nk].shape == v.shape:
                mapped[nk] = v
    else:
        # Torchvision ResNet format -> ResNetBackbone (stem_conv.{0,1} + layer1..4 + optional SE).
        for k, v in sd.items():
            if k.startswith("conv1."):
                nk = "stem_conv.0." + k[len("conv1.") :]
            elif k.startswith("bn1."):
                nk = "stem_conv.1." + k[len("bn1.") :]
            elif k.startswith("layer"):
                parts = k.split(".", 2)
                # Direct match without SE vs wrapped _SEBlockWrapper (`layerX.Y.block.*`).
                se_key = f"{parts[0]}.{parts[1]}.block.{parts[2]}" if len(parts) == 3 else k
                nk = k if k in own else se_key
            else:
                nk = k
            if nk in own and own[nk].shape == v.shape:
                mapped[nk] = v

    if not mapped:
        raise RuntimeError(
            f"0 keys matched when loading {p} into {type(backbone).__name__}"
        )
    backbone.load_state_dict(mapped, strict=False)
    return len(mapped), len(own)
