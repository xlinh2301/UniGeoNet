"""Verify downloaded pretrained checkpoints and write pretrained_registry.csv."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Any

import torch


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _inspect_torch_ckpt(path: Path) -> tuple[bool, int, str]:
    try:
        obj: Any = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        return False, 0, f"load_error: {exc}"

    if isinstance(obj, dict):
        if "state_dict" in obj and isinstance(obj["state_dict"], dict):
            sd = obj["state_dict"]
        elif "model" in obj and isinstance(obj["model"], dict):
            sd = obj["model"]
        else:
            sd = obj
        tensors = [v for v in sd.values() if isinstance(v, torch.Tensor)]
        return True, len(tensors), f"dict({len(sd)} keys, {len(tensors)} tensors)"
    if hasattr(obj, "state_dict"):
        sd = obj.state_dict()
        return True, len(sd), f"module({type(obj).__name__}, {len(sd)} tensors)"
    return True, 0, f"object({type(obj).__name__})"


def _probe_file(root: Path, rel_path: str) -> dict[str, Any]:
    if not rel_path:
        return {"status": "", "bytes": "", "mb": "", "sha256": "", "summary": ""}
    p = root / rel_path
    if not p.is_file():
        return {"status": "missing", "bytes": "", "mb": "", "sha256": "", "summary": ""}
    ok, _, summary = _inspect_torch_ckpt(p)
    size = p.stat().st_size
    return {
        "status": "verified" if ok else "invalid",
        "bytes": size,
        "mb": f"{size / (1024 * 1024):.2f}",
        "sha256": _sha256(p),
        "summary": summary,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    ckpt_root = root / "checkpoints"
    csv_path = ckpt_root / "pretrained_registry.csv"

    entries = [
        {
            "model_name": "UniPercepNet-S",
            "variant": "regnetx_4.0gf_se_sam",
            "config_path": "source/configs/unipercepnet_s.yaml",
            "backbone_pretrained_path": "checkpoints/backbones/regnetx_4.0gf_imagenet1k.pth",
            "backbone_source_url": "https://download.openmmlab.com/mmclassification/v0/regnet/regnetx-4.0gf_8xb64_in1k_20211213-efed675c.pth",
            "model_checkpoint_path": "",
            "model_source_url": "",
            "notes": "Backbone ImageNet-1K downloaded; no public full-model checkpoint released",
        },
        {
            "model_name": "UniPercepNet-S",
            "variant": "resnet50_se_sam",
            "config_path": "source/configs/unipercepnet_s.yaml",
            "backbone_pretrained_path": "checkpoints/backbones/resnet50_imagenet1k.pth",
            "backbone_source_url": "torchvision://ResNet50_Weights.IMAGENET1K_V1",
            "model_checkpoint_path": "",
            "model_source_url": "",
            "notes": "Backbone ImageNet-1K downloaded; no public full-model checkpoint released",
        },
        {
            "model_name": "HSCM-Lane",
            "variant": "resnet18_hscm",
            "config_path": "source/configs/hscm_lane.yaml",
            "backbone_pretrained_path": "checkpoints/backbones/resnet18_imagenet1k.pth",
            "backbone_source_url": "torchvision://ResNet18_Weights.IMAGENET1K_V1",
            "model_checkpoint_path": "",
            "model_source_url": "",
            "notes": "Backbone ImageNet-1K downloaded; no public full-model checkpoint released",
        },
        {
            "model_name": "TwinLiteNet+",
            "variant": "nano",
            "config_path": "source/configs/twinlitenet_plus_large.yaml",
            "backbone_pretrained_path": "",
            "backbone_source_url": "",
            "model_checkpoint_path": "checkpoints/twinlitenet_plus/nano.pth",
            "model_source_url": "https://drive.google.com/file/d/1SvD03WZOq8eN4X0bMFNZyzj4upZM1QVl/view",
            "notes": "Official TwinLiteNetPlus checkpoint (override backbone.params.variant=nano)",
        },
        {
            "model_name": "TwinLiteNet+",
            "variant": "small",
            "config_path": "source/configs/twinlitenet_plus_large.yaml",
            "backbone_pretrained_path": "",
            "backbone_source_url": "",
            "model_checkpoint_path": "checkpoints/twinlitenet_plus/small.pth",
            "model_source_url": "https://drive.google.com/file/d/1N7jNsa8P1dM-UevqPRsx6heUpN4L00FJ/view",
            "notes": "Official TwinLiteNetPlus checkpoint (override backbone.params.variant=small)",
        },
        {
            "model_name": "TwinLiteNet+",
            "variant": "medium",
            "config_path": "source/configs/twinlitenet_plus_large.yaml",
            "backbone_pretrained_path": "",
            "backbone_source_url": "",
            "model_checkpoint_path": "checkpoints/twinlitenet_plus/medium.pth",
            "model_source_url": "https://drive.google.com/file/d/121z9XUh7_lgze8i6nS6Ne2HQ7ZG5_uG9/view",
            "notes": "Official TwinLiteNetPlus checkpoint (override backbone.params.variant=medium)",
        },
        {
            "model_name": "TwinLiteNet+",
            "variant": "large",
            "config_path": "source/configs/twinlitenet_plus_large.yaml",
            "backbone_pretrained_path": "",
            "backbone_source_url": "",
            "model_checkpoint_path": "checkpoints/twinlitenet_plus/large.pth",
            "model_source_url": "https://drive.google.com/file/d/1H8P-GrOUBOaVs5LEqXBfz0dC9gguUUio/view",
            "notes": "Official TwinLiteNetPlus checkpoint",
        },
        {
            "model_name": "TriLiteNet",
            "variant": "nano",
            "config_path": "source/configs/trilitenet_base.yaml",
            "backbone_pretrained_path": "",
            "backbone_source_url": "",
            "model_checkpoint_path": "checkpoints/trilitenet/nano.pth",
            "model_source_url": "https://drive.google.com/file/d/1sDAmGMXKOcaig2rly3CLVZY-k1kZDxtG/view",
            "notes": "Official TriLiteNet checkpoint (override backbone.params.variant=tiny)",
        },
        {
            "model_name": "TriLiteNet",
            "variant": "small",
            "config_path": "source/configs/trilitenet_base.yaml",
            "backbone_pretrained_path": "",
            "backbone_source_url": "",
            "model_checkpoint_path": "checkpoints/trilitenet/small.pth",
            "model_source_url": "https://drive.google.com/file/d/1d5x9GKI8xwtOVs9IiswnNVpwRvcXZrJs/view",
            "notes": "Official TriLiteNet checkpoint (override backbone.params.variant=small)",
        },
        {
            "model_name": "TriLiteNet",
            "variant": "base",
            "config_path": "source/configs/trilitenet_base.yaml",
            "backbone_pretrained_path": "",
            "backbone_source_url": "",
            "model_checkpoint_path": "checkpoints/trilitenet/base.pth",
            "model_source_url": "https://drive.google.com/file/d/1epItRM5XxZ_Eh0izAZlXOvafNZhf9q9Y/view",
            "notes": "Official TriLiteNet checkpoint",
        },
        {
            "model_name": "TwinMixing",
            "variant": "tiny",
            "config_path": "source/configs/twinmixing_base.yaml",
            "backbone_pretrained_path": "",
            "backbone_source_url": "",
            "model_checkpoint_path": "",
            "model_source_url": "",
            "notes": "Not published; only large.pth is in Jun0se7en/TwinMixing/pretrained",
        },
        {
            "model_name": "TwinMixing",
            "variant": "base",
            "config_path": "source/configs/twinmixing_base.yaml",
            "backbone_pretrained_path": "",
            "backbone_source_url": "",
            "model_checkpoint_path": "",
            "model_source_url": "",
            "notes": "Not published; only large.pth is in Jun0se7en/TwinMixing/pretrained",
        },
        {
            "model_name": "TwinMixing",
            "variant": "large",
            "config_path": "source/configs/twinmixing_base.yaml",
            "backbone_pretrained_path": "",
            "backbone_source_url": "",
            "model_checkpoint_path": "checkpoints/twinmixing/large.pth",
            "model_source_url": "https://raw.githubusercontent.com/Jun0se7en/TwinMixing/main/pretrained/large.pth",
            "notes": "Official TwinMixing checkpoint (override backbone.params.variant=large)",
        },
        {
            "model_name": "U-MobileViT",
            "variant": "alpha_1.0",
            "config_path": "source/configs/umobilevit_1_0.yaml",
            "backbone_pretrained_path": "",
            "backbone_source_url": "",
            "model_checkpoint_path": "",
            "model_source_url": "",
            "notes": "No public checkpoint released on quyongkeomut/UMobileViT",
        },
        {
            "model_name": "QuantLaneNet",
            "variant": "base",
            "config_path": "source/configs/quantlanenet.yaml",
            "backbone_pretrained_path": "",
            "backbone_source_url": "",
            "model_checkpoint_path": "",
            "model_source_url": "",
            "notes": "No public checkpoint released in paper",
        },
        {
            "model_name": "UniPercepNet-L",
            "variant": "resnet18_se_hscm",
            "config_path": "source/configs/unipercepnet_l.yaml",
            "backbone_pretrained_path": "checkpoints/backbones/resnet18_imagenet1k.pth",
            "backbone_source_url": "torchvision://ResNet18_Weights.IMAGENET1K_V1",
            "model_checkpoint_path": "",
            "model_source_url": "",
            "notes": "Proposed model initialized from ImageNet-1K backbone",
        },
    ]

    fieldnames = [
        "model_name",
        "variant",
        "config_path",
        "backbone_pretrained_path",
        "backbone_source_url",
        "backbone_status",
        "backbone_file_mb",
        "model_checkpoint_path",
        "model_source_url",
        "model_status",
        "model_file_bytes",
        "model_file_mb",
        "model_sha256",
        "model_tensor_summary",
        "notes",
    ]

    rows: list[dict[str, Any]] = []
    for entry in entries:
        bb_info = _probe_file(root, entry["backbone_pretrained_path"])
        m_info = _probe_file(root, entry["model_checkpoint_path"])
        rows.append(
            {
                **entry,
                "backbone_status": bb_info["status"],
                "backbone_file_mb": bb_info["mb"],
                "model_status": m_info["status"],
                "model_file_bytes": m_info["bytes"],
                "model_file_mb": m_info["mb"],
                "model_sha256": m_info["sha256"],
                "model_tensor_summary": m_info["summary"],
            }
        )

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {csv_path} ({len(rows)} rows)")
    for r in rows:
        print(
            f"  {r['model_name']:16s} | {r['variant']:20s} | "
            f"bb={r['backbone_status'] or '-':8s} ({r['backbone_file_mb'] or '-':>5s}MB) | "
            f"model={r['model_status'] or '-':8s} ({r['model_file_mb'] or '-':>5s}MB)"
        )


if __name__ == "__main__":
    main()
