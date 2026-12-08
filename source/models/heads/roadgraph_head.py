"""SegFormer All-MLP decode head and ViGRefine graph refinement for RoadGraphFormer."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.registry import HEADS
from core.types import FeaturePyramid

from .base import BaseTaskHead

_NBR8_OFFSETS = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)


@lru_cache(maxsize=32)
def _cached_grid8_graph(h: int, w: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Build fixed 8-connected grid neighbor index matrix ``(N, 8)`` and ``(N, 8, 2)`` relative positions."""
    ys = torch.linspace(-1.0, 1.0, steps=h) if h > 1 else torch.zeros(1)
    xs = torch.linspace(-1.0, 1.0, steps=w) if w > 1 else torch.zeros(1)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    pos = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1)  # (N, 2)

    gy = torch.arange(h, dtype=torch.long).unsqueeze(1).expand(h, w)
    gx = torch.arange(w, dtype=torch.long).unsqueeze(0).expand(h, w)
    self_idx = (gy * w + gx).reshape(-1)

    nbr_cols: list[torch.Tensor] = []
    for dy, dx in _NBR8_OFFSETS:
        ny = gy + dy
        nx = gx + dx
        valid = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
        # Boundary nodes replace out-of-bound neighbors with a self-loop to preserve |N(i)|=8.
        ny_c = ny.clamp(0, h - 1)
        nx_c = nx.clamp(0, w - 1)
        cand = (ny_c * w + nx_c).reshape(-1)
        nbr_cols.append(torch.where(valid.reshape(-1), cand, self_idx))

    nbr_idx = torch.stack(nbr_cols, dim=1)  # (N, 8)
    rel_pos = pos.unsqueeze(1) - pos[nbr_idx]  # p_i - p_j, shape (N, 8, 2)
    return nbr_idx, rel_pos


class ViGGraphBlock(nn.Module):
    """Local 8-neighbor graph attention + relative-position bias + Pre-LN GELU FFN."""

    def __init__(
        self,
        dim: int,
        ffn_ratio: float = 4.0,
        pos_hidden: int = 16,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.scale = dim ** -0.5

        self.norm1 = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.pos_mlp = nn.Sequential(
            nn.Linear(2, pos_hidden),
            nn.GELU(),
            nn.Linear(pos_hidden, 1),
        )
        self.out_proj = nn.Linear(dim, dim)

        self.norm2 = nn.LayerNorm(dim)
        hidden_dim = int(round(dim * ffn_ratio))
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(drop),
        )

    def forward(
        self, x: torch.Tensor, nbr_idx: torch.Tensor, rel_pos: torch.Tensor
    ) -> torch.Tensor:
        h = self.norm1(x)
        q = self.q_proj(h)
        k = self.k_proj(h)
        v = self.v_proj(h)

        k_nbr = k[:, nbr_idx, :]  # (B, N, 8, C)
        v_nbr = v[:, nbr_idx, :]  # (B, N, 8, C)

        attn_score = (q.unsqueeze(2) * k_nbr).sum(dim=-1) * self.scale
        attn_score = attn_score + self.pos_mlp(rel_pos).squeeze(-1).unsqueeze(0)
        attn_w = F.softmax(attn_score, dim=-1)

        msg = (attn_w.unsqueeze(-1) * v_nbr).sum(dim=2)
        x = x + self.out_proj(msg)
        x = x + self.ffn(self.norm2(x))
        return x


class ViGRefineModule(nn.Module):
    """Fixed grid-8 ViGRefine branch (Conv1x1 -> Patchify -> Lx ViGGraphBlock -> Unpatchify -> Conv1x1 + gate)."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int = 2,
        patch_size: int = 2,
        num_blocks: int = 2,
        ffn_ratio: float = 4.0,
        pos_hidden: int = 16,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.patch_size = int(patch_size)
        self.in_proj = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.pool = (
            nn.AvgPool2d(kernel_size=self.patch_size, stride=self.patch_size)
            if self.patch_size > 1
            else nn.Identity()
        )
        self.blocks = nn.ModuleList(
            [
                ViGGraphBlock(
                    dim=in_channels,
                    ffn_ratio=ffn_ratio,
                    pos_hidden=pos_hidden,
                    drop=drop,
                )
                for _ in range(num_blocks)
            ]
        )
        self.out_conv = nn.Conv2d(in_channels, num_classes, kernel_size=1)
        self.gate = nn.Parameter(torch.zeros(1, num_classes, 1, 1))
        self._graph_cache: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_graph(
        self, gh: int, gw: int, ref: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (gh, gw, str(ref.device))
        cached = self._graph_cache.get(key)
        if cached is not None and cached[1].dtype == ref.dtype:
            return cached
        nbr_cpu, rel_cpu = _cached_grid8_graph(gh, gw)
        pair = (
            nbr_cpu.to(device=ref.device),
            rel_cpu.to(device=ref.device, dtype=ref.dtype),
        )
        self._graph_cache[key] = pair
        return pair

    def forward(self, feat: torch.Tensor, image_size: tuple[int, int]) -> torch.Tensor:
        b, c, hs, ws = feat.shape
        z = self.in_proj(feat)
        pooled = self.pool(z)
        gh, gw = pooled.shape[-2], pooled.shape[-1]

        nbr_idx, rel_pos = self._get_graph(gh, gw, pooled)
        nodes = pooled.flatten(2).transpose(1, 2)  # (B, N, C)
        for blk in self.blocks:
            nodes = blk(nodes, nbr_idx, rel_pos)

        refined = nodes.transpose(1, 2).reshape(b, c, gh, gw)
        if self.patch_size > 1 or refined.shape[-2:] != (hs, ws):
            refined = F.interpolate(refined, size=(hs, ws), mode="nearest")

        logits_low = self.out_conv(refined)
        return F.interpolate(logits_low, size=image_size, mode="bilinear", align_corners=False)


@HEADS.register("SegFormerMLPHead")
class SegFormerMLPHead(BaseTaskHead):
    """All-MLP SegFormer decode head with optional H/8 ViGRefine residual graph branch."""

    def __init__(
        self,
        task_name: str,
        in_channels: dict[str, int],
        in_strides: dict[str, int],
        in_stages: Sequence[str] = ("s4", "s8", "s16", "s32"),
        embed_dim: int = 768,
        num_classes: int = 2,
        dropout: float = 0.1,
        use_vig_refine: bool = False,
        vig_stage: str = "s8",
        vig_patch_size: int = 2,
        vig_num_blocks: int = 2,
        vig_ffn_ratio: float = 4.0,
        vig_pos_hidden: int = 16,
    ) -> None:
        super().__init__(task_name, in_channels, in_strides, in_stages=in_stages)
        self.num_classes = int(num_classes)
        self.embed_dim = int(embed_dim)
        self._ordered_stages = tuple(
            sorted(self.in_stages, key=lambda s: self.in_strides[s])
        )

        self.linear_c = nn.ModuleDict(
            {s: nn.Linear(self.in_channels[s], self.embed_dim) for s in self._ordered_stages}
        )
        self.linear_fuse = nn.Sequential(
            nn.Conv2d(self.embed_dim * len(self._ordered_stages), self.embed_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(self.embed_dim),
            nn.ReLU(inplace=True),
        )
        self.dropout = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()
        self.classifier = nn.Conv2d(self.embed_dim, self.num_classes, kernel_size=1)

        self.use_vig_refine = bool(use_vig_refine)
        self.vig_stage = str(vig_stage)
        if self.use_vig_refine:
            if self.vig_stage not in self.in_channels:
                raise ValueError(f"ViGRefine stage '{self.vig_stage}' missing from {self.in_stages}")
            self.vig_refine: ViGRefineModule | None = ViGRefineModule(
                in_channels=self.in_channels[self.vig_stage],
                num_classes=self.num_classes,
                patch_size=vig_patch_size,
                num_blocks=vig_num_blocks,
                ffn_ratio=vig_ffn_ratio,
                pos_hidden=vig_pos_hidden,
                drop=dropout,
            )
        else:
            self.vig_refine = None

    def forward(
        self,
        features: FeaturePyramid,
        image_size: tuple[int, int],
        targets: Any = None,
        aux_inputs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        target_hw = features[self._ordered_stages[0]].shape[-2:]
        projected: list[torch.Tensor] = []
        for s in self._ordered_stages:
            f = features[s]
            b, _, h, w = f.shape
            tokens = self.linear_c[s](f.flatten(2).transpose(1, 2))
            proj = tokens.transpose(1, 2).reshape(b, self.embed_dim, h, w)
            if (h, w) != target_hw:
                proj = F.interpolate(proj, size=target_hw, mode="bilinear", align_corners=False)
            projected.append(proj)

        fused = self.linear_fuse(torch.cat(projected, dim=1))
        logits_low = self.classifier(self.dropout(fused))
        logits_base = F.interpolate(logits_low, size=image_size, mode="bilinear", align_corners=False)

        if self.vig_refine is None:
            return {"logits": logits_base}

        logits_graph = self.vig_refine(features[self.vig_stage], image_size)
        logits = logits_base + torch.sigmoid(self.vig_refine.gate) * logits_graph
        return {"logits": logits, "logits_base": logits_base, "logits_graph": logits_graph}
