"""UniGeoNet backbone: ESP ConvStem (1/2 -> 1/8) + Linear-Complexity Global Mixer (1/16, 1/32)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.registry import BACKBONES
from core.types import FeaturePyramid

from .base import BaseBackbone
from .esp_backbones import ESPEncoderBackbone


class _LinearGlobalAttention2D(nn.Module):
    """O(N) 2D Linear Attention with ELU+1 kernel feature map + local depthwise residual."""

    def __init__(self, dim: int, num_heads: int = 8) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=False)
        self.dw_local = nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim, bias=False)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            xf = x.float()
            b, c, h, w = xf.shape
            n = h * w
            qkv = self.qkv(xf).view(b, 3, self.num_heads, self.head_dim, n)
            q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # (B, H, D_h, N)

            q = F.elu(q) + 1.0
            k = F.elu(k) + 1.0

            kv = torch.einsum("bhdn,bhen->bhde", k, v)  # (B, H, D_h, D_h)
            k_sum = k.sum(dim=-1, keepdim=True)  # (B, H, D_h, 1)
            num = torch.einsum("bhdn,bhde->bhen", q, kv)  # (B, H, D_h, N)
            den = (q * k_sum).sum(dim=2, keepdim=True).clamp_min(1e-4)  # (B, H, 1, N)
            out = (num / den).view(b, c, h, w) + self.dw_local(xf)
            return self.proj(out).to(dtype=x.dtype)


class _LinearGlobalBlock(nn.Module):
    """Pre-norm Linear Global Attention + Depthwise FFN with LayerScale (FP32-safe)."""

    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 1.5) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(1, dim)
        self.attn = _LinearGlobalAttention2D(dim, num_heads=num_heads)
        self.gamma1 = nn.Parameter(torch.full((1, dim, 1, 1), 0.1))
        self.norm2 = nn.GroupNorm(1, dim)
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Conv2d(dim, hidden, kernel_size=1, bias=False)
        self.dw = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=False)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Conv2d(hidden, dim, kernel_size=1, bias=False)
        self.gamma2 = nn.Parameter(torch.full((1, dim, 1, 1), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            xf = x.float()
            xf = xf + self.gamma1 * self.attn(self.norm1(xf))
            h = self.act(self.dw(self.fc1(self.norm2(xf))))
            xf = xf + self.gamma2 * self.fc2(h)
            return xf.to(dtype=x.dtype)


class _DWDownsample(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=2, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@BACKBONES.register("UniGeoBackbone")
class UniGeoBackbone(BaseBackbone):
    """ESP ConvStem (1/2 -> 1/8) + Linear-Complexity Global Mixer at 1/16 and 1/32."""

    def __init__(
        self,
        stem_variant: str = "base",
        in_channels: int = 3,
        s16_channels: int = 192,
        s32_channels: int = 256,
        s16_blocks: int = 2,
        s32_blocks: int = 2,
        num_heads: int = 8,
        mlp_ratio: float = 1.5,
    ) -> None:
        super().__init__()
        self.stem = ESPEncoderBackbone(
            variant=stem_variant,
            family="trilitenet",
            in_channels=in_channels,
            include_b3=False,
            expose_feats=True,
        )
        stem_oc = self.stem.out_channels
        c_s8 = stem_oc["s8"]

        self.down_s16 = _DWDownsample(c_s8, s16_channels)
        self.stage4 = nn.Sequential(
            *[_LinearGlobalBlock(s16_channels, num_heads=num_heads, mlp_ratio=mlp_ratio) for _ in range(s16_blocks)]
        )
        self.down_s32 = _DWDownsample(s16_channels, s32_channels)
        self.stage5 = nn.Sequential(
            *[_LinearGlobalBlock(s32_channels, num_heads=num_heads, mlp_ratio=mlp_ratio) for _ in range(s32_blocks)]
        )

        self._out_channels = {
            "feat_s2": stem_oc["feat_s2"],
            "feat_s4": stem_oc["feat_s4"],
            "s8": c_s8,
            "s16": s16_channels,
            "s32": s32_channels,
            "img_s2": in_channels,
            "img_s4": in_channels,
        }
        self._out_strides = {
            "feat_s2": 2,
            "feat_s4": 4,
            "s8": 8,
            "s16": 16,
            "s32": 32,
            "img_s2": 2,
            "img_s4": 4,
        }

    @property
    def out_channels(self) -> dict[str, int]:
        return dict(self._out_channels)

    @property
    def out_strides(self) -> dict[str, int]:
        return dict(self._out_strides)

    def forward(self, x: torch.Tensor) -> FeaturePyramid:
        feats = dict(self.stem(x))
        s16 = self.stage4(self.down_s16(feats["s8"]))
        s32 = self.stage5(self.down_s32(s16))
        feats["s16"] = s16
        feats["s32"] = s32
        return feats
