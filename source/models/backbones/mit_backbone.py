"""Mix Transformer (MiT) hierarchical backbone for SegFormer and RoadGraphFormer."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.registry import BACKBONES
from core.types import FeaturePyramid

from .base import BaseBackbone

_STAGE_NAMES = ("s4", "s8", "s16", "s32")
_STAGE_STRIDES = {"s4": 4, "s8": 8, "s16": 16, "s32": 32}

_MIT_ARCHS: dict[str, dict[str, tuple[int, ...]]] = {
    "mit_b0": dict(
        hidden_sizes=(32, 64, 160, 256),
        depths=(2, 2, 2, 2),
        num_heads=(1, 2, 5, 8),
        sr_ratios=(8, 4, 2, 1),
        patch_sizes=(7, 3, 3, 3),
        strides=(4, 2, 2, 2),
        mlp_ratios=(4, 4, 4, 4),
    ),
    "mit_b1": dict(
        hidden_sizes=(64, 128, 320, 512),
        depths=(2, 2, 2, 2),
        num_heads=(1, 2, 5, 8),
        sr_ratios=(8, 4, 2, 1),
        patch_sizes=(7, 3, 3, 3),
        strides=(4, 2, 2, 2),
        mlp_ratios=(4, 4, 4, 4),
    ),
    "mit_b2": dict(
        hidden_sizes=(64, 128, 320, 512),
        depths=(3, 4, 6, 3),
        num_heads=(1, 2, 5, 8),
        sr_ratios=(8, 4, 2, 1),
        patch_sizes=(7, 3, 3, 3),
        strides=(4, 2, 2, 2),
        mlp_ratios=(4, 4, 4, 4),
    ),
    "mit_b3": dict(
        hidden_sizes=(64, 128, 320, 512),
        depths=(3, 4, 18, 3),
        num_heads=(1, 2, 5, 8),
        sr_ratios=(8, 4, 2, 1),
        patch_sizes=(7, 3, 3, 3),
        strides=(4, 2, 2, 2),
        mlp_ratios=(4, 4, 4, 4),
    ),
}


class _DropPath(nn.Module):
    """Per-sample stochastic depth regularization."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep_prob)
        return x * mask.div(keep_prob)


class _OverlapPatchEmbed(nn.Module):
    """Overlapping convolutional patch embedding followed by LayerNorm."""

    def __init__(self, patch_size: int, stride: int, in_chans: int, embed_dim: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=patch_size,
            stride=stride,
            padding=patch_size // 2,
        )
        self.layer_norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        x = self.proj(x)
        h, w = x.shape[-2], x.shape[-1]
        tokens = self.layer_norm(x.flatten(2).transpose(1, 2))
        return tokens, h, w


class _EfficientSelfAttentionCore(nn.Module):
    """Spatial-reduction multi-head self-attention (HF SegformerEfficientSelfAttention key layout)."""

    def __init__(self, dim: int, num_heads: int, sr_ratio: int, attn_drop: float = 0.0) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.attn_drop = float(attn_drop)
        self.sr_ratio = int(sr_ratio)

        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        if self.sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=self.sr_ratio, stride=self.sr_ratio)
            self.layer_norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, n, c = x.shape
        q = self.query(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)

        if self.sr_ratio > 1:
            kv_in = x.transpose(1, 2).reshape(b, c, h, w)
            kv_in = self.sr(kv_in).reshape(b, c, -1).transpose(1, 2)
            kv_in = self.layer_norm(kv_in)
        else:
            kv_in = x

        n_kv = kv_in.shape[1]
        k = self.key(kv_in).view(b, n_kv, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.value(kv_in).view(b, n_kv, self.num_heads, self.head_dim).transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.attn_drop if self.training else 0.0,
        )
        return attn_out.transpose(1, 2).reshape(b, n, c)


class _SelfOutput(nn.Module):
    """Linear projection + dropout matching HF SegformerSelfOutput keys."""

    def __init__(self, dim: int, proj_drop: float = 0.0) -> None:
        super().__init__()
        self.dense = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.dense(x))


class _SegformerAttention(nn.Module):
    """Attention wrapper matching HF `segformer.encoder.block.*.*.attention` submodule names."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        sr_ratio: int,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.self = _EfficientSelfAttentionCore(dim, num_heads, sr_ratio, attn_drop=attn_drop)
        self.output = _SelfOutput(dim, proj_drop=proj_drop)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        return self.output(self.self(x, h, w))


class _DWConv3x3(nn.Module):
    """Depthwise 3x3 spatial mixer inside Mix-FFN."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=True, groups=dim)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, n, c = x.shape
        x_2d = x.transpose(1, 2).reshape(b, c, h, w)
        return self.dwconv(x_2d).flatten(2).transpose(1, 2)


class _MixFFN(nn.Module):
    """SegFormer Mix-FFN (MLP + 3x3 DWConv + GELU + MLP) matching HF key layout."""

    def __init__(self, in_features: int, hidden_features: int, drop: float = 0.0) -> None:
        super().__init__()
        self.dense1 = nn.Linear(in_features, hidden_features)
        self.dwconv = _DWConv3x3(hidden_features)
        self.dense2 = nn.Linear(hidden_features, in_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        x = self.dense1(x)
        x = self.dwconv(x, h, w)
        x = F.gelu(x)
        x = self.drop(x)
        x = self.dense2(x)
        return self.drop(x)


class _MixTransformerBlock(nn.Module):
    """Single MiT Transformer block with Pre-LayerNorm, SR-Attention, and Mix-FFN."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        sr_ratio: int,
        mlp_ratio: int = 4,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.layer_norm_1 = nn.LayerNorm(dim, eps=1e-6)
        self.attention = _SegformerAttention(
            dim,
            num_heads=num_heads,
            sr_ratio=sr_ratio,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.drop_path = _DropPath(drop_path)
        self.layer_norm_2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _MixFFN(dim, dim * mlp_ratio, drop=drop)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        x = x + self.drop_path(self.attention(self.layer_norm_1(x), h, w))
        x = x + self.drop_path(self.mlp(self.layer_norm_2(x), h, w))
        return x


@BACKBONES.register("MiTBackbone")
class MiTBackbone(BaseBackbone):
    """Hierarchical Mix Transformer encoder (`mit_b0`–`mit_b3`) for SegFormer / RoadGraphFormer."""

    def __init__(
        self,
        variant: str = "mit_b2",
        out_stages: Sequence[str] = _STAGE_NAMES,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        pretrained_path: str | None = None,
    ) -> None:
        super().__init__()
        key = variant.lower()
        if key not in _MIT_ARCHS:
            raise ValueError(f"Unsupported MiT variant '{variant}'. Available: {sorted(_MIT_ARCHS)}")
        spec = _MIT_ARCHS[key]

        selected = tuple(out_stages)
        invalid = [s for s in selected if s not in _STAGE_STRIDES]
        if invalid:
            raise ValueError(f"Unsupported MiT output stages {invalid}. Valid: {_STAGE_NAMES}")
        self._out_stages = selected

        hidden_sizes = spec["hidden_sizes"]
        depths = spec["depths"]
        num_heads = spec["num_heads"]
        sr_ratios = spec["sr_ratios"]
        patch_sizes = spec["patch_sizes"]
        strides = spec["strides"]
        mlp_ratios = spec["mlp_ratios"]

        self._out_channels = {s: hidden_sizes[i] for i, s in enumerate(_STAGE_NAMES) if s in selected}
        self._out_strides = {s: _STAGE_STRIDES[s] for s in selected}

        dpr = torch.linspace(0, drop_path_rate, sum(depths)).tolist()
        cur = 0
        self.patch_embeddings = nn.ModuleList()
        self.block = nn.ModuleList()
        self.layer_norm = nn.ModuleList()

        in_chans = 3
        for idx, dim in enumerate(hidden_sizes):
            self.patch_embeddings.append(
                _OverlapPatchEmbed(
                    patch_size=patch_sizes[idx],
                    stride=strides[idx],
                    in_chans=in_chans,
                    embed_dim=dim,
                )
            )
            blocks = nn.ModuleList(
                [
                    _MixTransformerBlock(
                        dim=dim,
                        num_heads=num_heads[idx],
                        sr_ratio=sr_ratios[idx],
                        mlp_ratio=mlp_ratios[idx],
                        drop=drop_rate,
                        attn_drop=attn_drop_rate,
                        drop_path=dpr[cur + j],
                    )
                    for j in range(depths[idx])
                ]
            )
            cur += depths[idx]
            self.block.append(blocks)
            self.layer_norm.append(nn.LayerNorm(dim, eps=1e-6))
            in_chans = dim

        if pretrained_path:
            self.load_pretrained(pretrained_path)

    @property
    def out_channels(self) -> dict[str, int]:
        return dict(self._out_channels)

    @property
    def out_strides(self) -> dict[str, int]:
        return dict(self._out_strides)

    def load_pretrained(self, ckpt_path: str | Path) -> tuple[int, int]:
        """Load HuggingFace `nvidia/mit-b*` encoder weights strictly into this backbone."""
        p = Path(ckpt_path)
        if not p.is_file():
            raise FileNotFoundError(f"MiT pretrained checkpoint not found: {p}")
        raw = torch.load(p, map_location="cpu", weights_only=True)
        sd = raw.get("state_dict", raw.get("model", raw)) if isinstance(raw, dict) else raw

        own_keys = set(self.state_dict().keys())
        mapped: dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            nk = k[len("segformer.encoder.") :] if k.startswith("segformer.encoder.") else k
            if nk in own_keys:
                mapped[nk] = v

        missing = own_keys - set(mapped.keys())
        if missing:
            raise RuntimeError(
                f"Incomplete MiT weight load from {p}: missing {len(missing)} keys (e.g. {sorted(missing)[:5]})"
            )
        self.load_state_dict(mapped, strict=True)
        return len(mapped), len(own_keys)

    def forward(self, x: torch.Tensor) -> FeaturePyramid:
        outputs: FeaturePyramid = {}
        feat = x
        for stage_name, patch_embed, blocks, norm in zip(
            _STAGE_NAMES, self.patch_embeddings, self.block, self.layer_norm
        ):
            tokens, h, w = patch_embed(feat)
            for blk in blocks:
                tokens = blk(tokens, h, w)
            tokens = norm(tokens)
            feat = tokens.transpose(1, 2).reshape(x.shape[0], -1, h, w).contiguous()
            if stage_name in self._out_stages:
                outputs[stage_name] = feat
        return outputs
