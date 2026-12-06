"""Separable Attention and U-MobileViT encoder/decoder blocks (2026 U-MobileViT)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def unfold_patches(x: torch.Tensor, patch_size: tuple[int, int]) -> torch.Tensor:
    b, c, h, w = x.shape
    ph, pw = patch_size
    if h % ph != 0 or w % pw != 0:
        raise ValueError(f"Feature shape {(h, w)} not divisible by patch_size={patch_size}")
    nh, nw = h // ph, w // pw
    return x.reshape(b, c, nh, ph, nw, pw).transpose(-2, -3).reshape(b, c, nh * nw, ph * pw)


def fold_patches(
    x: torch.Tensor, output_size: tuple[int, int], patch_size: tuple[int, int]
) -> torch.Tensor:
    b, c, _, _ = x.shape
    h, w = output_size
    ph, pw = patch_size
    nh, nw = h // ph, w // pw
    return x.reshape(b, c, nh, nw, ph, pw).transpose(-2, -3).reshape(b, c, h, w)


class SeparableAttention(nn.Module):
    """O(S) linear-complexity separable self/cross attention over unfolded patches."""

    def __init__(
        self,
        in_channels: int,
        dropout_p: float = 0.1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.q_proj = nn.Linear(in_channels, 1, bias=bias)
        self.k_proj = nn.Linear(in_channels, in_channels, bias=bias)
        self.v_proj = nn.Linear(in_channels, in_channels, bias=bias)
        self.out_proj = nn.Linear(in_channels, in_channels, bias=bias)
        self.dropout = nn.Dropout(dropout_p)

    def forward(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> torch.Tensor:
        # Input shape: (B, C, S, P) -> transpose to (B, P, S, C)
        qt = query.transpose(1, -1)
        kt = key.transpose(1, -1)
        vt = value.transpose(1, -1)

        q = self.q_proj(qt)  # (B, P, S, 1)
        k = self.k_proj(kt)  # (B, P, S, C)
        v = F.relu(self.v_proj(vt))  # (B, P, S, C)

        context_scores = self.dropout(F.softmax(q, dim=-2))
        context_vec = torch.sum(context_scores * k, dim=-2, keepdim=True)
        out = self.out_proj(context_vec * v)
        return out.transpose(1, -1)


class _TransformerEncoderBlock(nn.Module):
    def __init__(
        self, in_channels: int, dropout_p: float = 0.1, norm_groups: int = 1, bias: bool = True
    ) -> None:
        super().__init__()
        self.self_attn = SeparableAttention(in_channels, dropout_p=dropout_p, bias=bias)
        self.drop = nn.Dropout(dropout_p)
        self.norm = nn.GroupNorm(norm_groups, in_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.drop(self.self_attn(x, x, x))
        return self.norm(z + x)


class _TransformerDecoderBlock(nn.Module):
    def __init__(
        self, in_channels: int, dropout_p: float = 0.1, norm_groups: int = 1, bias: bool = True
    ) -> None:
        super().__init__()
        self.self_attn = SeparableAttention(in_channels, dropout_p=dropout_p, bias=bias)
        self.drop_sa = nn.Dropout(dropout_p)
        self.norm_sa = nn.GroupNorm(norm_groups, in_channels)

        self.cross_attn = SeparableAttention(in_channels, dropout_p=dropout_p, bias=bias)
        self.drop_ca = nn.Dropout(dropout_p)
        self.norm_ca = nn.GroupNorm(norm_groups, in_channels)

    def forward(self, x: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        z = self.norm_sa(self.drop_sa(self.self_attn(x, x, x)) + x)
        z = self.norm_ca(self.drop_ca(self.cross_attn(z, memory, memory)) + z)
        return z


def _make_local_block(channels: int, norm_groups: int, bias: bool) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=bias),
        nn.ReLU(),
        nn.Conv2d(channels, channels, 1, bias=bias),
        nn.ReLU(),
        nn.GroupNorm(norm_groups, channels),
    )


def _make_expansion_block(
    channels: int, expansion_factor: float, dropout_p: float, bias: bool
) -> nn.Sequential:
    mid = max(1, int(channels * expansion_factor))
    return nn.Sequential(
        nn.Conv2d(channels, mid, 1, bias=bias),
        nn.ReLU(),
        nn.Conv2d(mid, mid, 3, padding=1, groups=mid, bias=bias),
        nn.ReLU(),
        nn.Conv2d(mid, channels, 1, bias=bias),
        nn.Dropout(dropout_p),
    )


def get_downsample_block(channels: int, bias: bool = True) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(channels, channels, 3, stride=2, padding=1, groups=channels, bias=bias),
        nn.ReLU(),
    )


def get_upsample_block(channels: int, bias: bool = True) -> nn.Sequential:
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=bias),
        nn.ReLU(),
    )


class UMobileViTEncoderLayer(nn.Module):
    def __init__(
        self,
        in_channels: int,
        expansion_factor: float = 3.0,
        patch_size: tuple[int, int] = (2, 2),
        dropout_p: float = 0.1,
        norm_groups: int = 4,
        bias: bool = True,
        num_transformer_block: int = 2,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.local_block = _make_local_block(in_channels, norm_groups, bias)
        self.global_block = nn.ModuleList(
            [
                _TransformerEncoderBlock(in_channels, dropout_p, norm_groups, bias)
                for _ in range(num_transformer_block)
            ]
        )
        self.expansion_block = _make_expansion_block(
            in_channels, expansion_factor, dropout_p, bias
        )
        self.out_norm = nn.GroupNorm(norm_groups, in_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hw = (int(x.shape[-2]), int(x.shape[-1]))
        z = unfold_patches(self.local_block(x), self.patch_size)
        for blk in self.global_block:
            z = blk(z)
        z = fold_patches(z, hw, self.patch_size)
        return self.out_norm(self.expansion_block(z) + x)


class UMobileViTDecoderLayer(nn.Module):
    def __init__(
        self,
        in_channels: int,
        expansion_factor: float = 3.0,
        patch_size: tuple[int, int] = (2, 2),
        dropout_p: float = 0.1,
        norm_groups: int = 4,
        bias: bool = True,
        num_transformer_block: int = 2,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.local_block = _make_local_block(in_channels, norm_groups, bias)
        self.global_block = nn.ModuleList(
            [
                _TransformerDecoderBlock(in_channels, dropout_p, norm_groups, bias)
                for _ in range(num_transformer_block)
            ]
        )
        self.expansion_block = _make_expansion_block(
            in_channels, expansion_factor, dropout_p, bias
        )
        self.out_norm = nn.GroupNorm(norm_groups, in_channels)

    def forward(self, x: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        hw = (int(x.shape[-2]), int(x.shape[-1]))
        z = unfold_patches(self.local_block(x), self.patch_size)
        mem = unfold_patches(memory, self.patch_size)
        for blk in self.global_block:
            z = blk(z, mem)
        z = fold_patches(z, hw, self.patch_size)
        return self.out_norm(self.expansion_block(z) + x)


class UMobileViTDecoderConcatLayer(nn.Module):
    """Additive skip-fusion decoder layer (U-MobileViT Sec. 4.2)."""

    def __init__(
        self,
        in_channels: int,
        dropout_p: float = 0.1,
        norm_groups: int = 4,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.memory_proj = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=bias),
            nn.ReLU(),
        )
        self.global_block = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels, bias=bias),
            nn.ReLU(),
            nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=bias),
            nn.ReLU(),
        )
        self.drop = nn.Dropout(dropout_p)
        self.out_norm = nn.GroupNorm(norm_groups, in_channels)

    def forward(self, x: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        z = self.global_block(x + self.memory_proj(memory))
        return self.out_norm(self.drop(z) + x)
