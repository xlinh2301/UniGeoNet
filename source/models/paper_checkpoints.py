"""Load official published full-model checkpoints (TwinLiteNet+, TriLiteNet, TwinMixing)."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


def _normalize_esp_subkeys(rest: str) -> str:
    for d_name, b_idx in (
        (".d1.", ".branches.0."),
        (".d2.", ".branches.1."),
        (".d4.", ".branches.2."),
        (".d8.", ".branches.3."),
        (".d16.", ".branches.4."),
    ):
        rest = rest.replace(d_name, b_idx)
    if ".up_conv." not in rest and ".norm." not in rest:
        # Official ESP/EPM blocks sometimes nest `self.bn = BatchnormPReLU(...)` -> `.bn.bn.` / `.bn.act.`
        # whereas our blocks name it `self.norm = BatchnormPReLU(...)` -> `.norm.bn.` / `.norm.act.`.
        if ".bn.bn." in rest or ".bn.act." in rest:
            rest = rest.replace(".bn.bn.", ".norm.bn.").replace(".bn.act.", ".norm.act.")
        else:
            for seg_prefix in ("level2_0.", "level2.", "level3_0.", "level3."):
                if seg_prefix in rest:
                    rest = rest.replace(".bn.", ".norm.bn.").replace(".act.", ".norm.act.")
                    break
    return rest


def _normalize_upconv_norm(rest: str) -> str:
    # Our UpConvBlock/UpSimpleBlock wraps BN+PReLU in `.norm.{bn,act}` inside `up_conv` or `out_block`.
    parts = rest.split(".", 1)
    head = parts[0]
    if head == "up_conv" and len(parts) == 2 and parts[1].startswith(("bn.", "act.")):
        return f"up_conv.norm.{parts[1]}"
    return rest


def _map_twinlitenet_or_twinmixing_key(k: str) -> str:
    if k.startswith("encoder."):
        return "backbone." + _normalize_esp_subkeys(k[len("encoder.") :])
    if k.startswith("caam."):
        return "neck." + k
    if k.startswith("conv_caam."):
        return "neck.proj." + k[len("conv_caam.") :]

    seg_prefixes = {
        "up_1_da.": "heads.drivable.up1.",
        "up_2_da.": "heads.drivable.up2.",
        "out_da.": "heads.drivable.out_block.",
        "up_1_ll.": "heads.lane.up1.",
        "up_2_ll.": "heads.lane.up2.",
        "out_ll.": "heads.lane.out_block.",
    }
    for old_p, new_p in seg_prefixes.items():
        if k.startswith(old_p):
            rest = _normalize_upconv_norm(k[len(old_p) :])
            return new_p + rest
    return k


def _map_trilitenet_key(k: str) -> str:
    if k.startswith("model.0."):
        return "backbone." + _normalize_esp_subkeys(k[len("model.0.") :])
    if k.startswith("model.1."):
        rest = k[len("model.1.") :]
        rest = rest.replace("fpn.lateral_convs.", "lat_convs.")
        rest = rest.replace("fpn.output_convs.", "fpn_convs.")
        rest = rest.replace("pan.bottom_up_convs.", "pan_down.")
        rest = rest.replace("pan.smooth_convs.", "pan_smooth.")
        return "neck.1." + rest
    if k.startswith("model.2."):
        rest = k[len("model.2.") :]
        if rest.startswith("m."):
            return "heads.det.heads." + rest[len("m.") :]
        return "heads.det." + rest
    if k.startswith("model.3."):
        rest = k[len("model.3.") :]
        if rest.startswith("caam."):
            return "neck.0." + rest
        if rest.startswith("conv_caam."):
            return "neck.0.proj." + rest[len("conv_caam.") :]
        for old_p, new_p in {
            "up_1_da.": "heads.drivable.up1.",
            "up_2_da.": "heads.drivable.up2.",
            "up_1_ll.": "heads.lane.up1.",
            "up_2_ll.": "heads.lane.up2.",
        }.items():
            if rest.startswith(old_p):
                return new_p + _normalize_upconv_norm(rest[len(old_p) :])
    if k.startswith("model.4."):
        rest = k[len("model.4.") :]
        if rest.startswith(("bn.", "act.")):
            return "heads.drivable.out_block.norm." + rest
        return "heads.drivable.out_block." + rest
    if k.startswith("model.5."):
        rest = k[len("model.5.") :]
        if rest.startswith(("bn.", "act.")):
            return "heads.lane.out_block.norm." + rest
        return "heads.lane.out_block." + rest
    return k


def load_paper_checkpoint(
    model: nn.Module,
    ckpt_path: str | Path,
    family: str = "auto",
    strict: bool = True,
) -> tuple[int, int]:
    """Load official TwinLiteNet+/TriLiteNet/TwinMixing full-model checkpoints into our modules."""
    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"Paper checkpoint not found: {p}")

    raw = torch.load(p, map_location="cpu", weights_only=False)
    sd = raw.get("state_dict", raw.get("model", raw)) if isinstance(raw, dict) else raw
    if not isinstance(sd, dict):
        raise TypeError(f"Unsupported checkpoint payload in {p}: {type(sd).__name__}")

    if family == "auto":
        if any(k.startswith("model.0.") for k in sd):
            family = "trilitenet"
        elif any(k.startswith("encoder.") for k in sd):
            family = "twinlitenet_or_twinmixing"
        elif any(k.startswith(("backbone.", "neck.", "heads.")) for k in sd):
            family = "native"
        else:
            raise ValueError(f"Cannot auto-detect checkpoint family for {p}")

    own = model.state_dict()
    mapped: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if family == "trilitenet":
            nk = _map_trilitenet_key(k)
        elif family == "twinlitenet_or_twinmixing":
            nk = _map_twinlitenet_or_twinmixing_key(k)
        else:
            nk = k
        if nk in own and own[nk].shape == v.shape:
            mapped[nk] = v

    if strict and len(mapped) != len(own):
        missing = sorted(set(own.keys()) - set(mapped.keys()))
        raise RuntimeError(
            f"Incomplete key match for {p} ({len(mapped)}/{len(own)}): sample missing={missing[:8]}"
        )
    if not mapped:
        raise RuntimeError(f"0 matching tensors in {p}")

    model.load_state_dict(mapped, strict=strict)
    return len(mapped), len(own)
