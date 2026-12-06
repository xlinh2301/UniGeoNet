"""Paper-specific necks: DilatedEncoder, HSCM, CAAM, SPP+LitePAN, and U-MobileViT Decoder."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.registry import NECKS
from core.types import FeaturePyramid
from models.layers import (
    CAAM,
    ConvBatchnormPReLU,
    DepthwiseSeparableConv,
    HSCMBlock,
    ShuffleUnitBR,
    UMobileViTDecoderConcatLayer,
    UMobileViTDecoderLayer,
    get_upsample_block,
)

from .base import BaseBackboneNeck


class _DilatedBottleneck(nn.Module):
    def __init__(self, channels: int, mid_channels: int, dilation: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, mid_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                mid_channels,
                mid_channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


@NECKS.register("DilatedEncoderNeck")
class DilatedEncoderNeck(BaseBackboneNeck):
    """YOLOF-style dilated residual encoder (UniPercepNet-S neck)."""

    def __init__(
        self,
        in_channels: dict[str, int],
        in_strides: dict[str, int],
        in_stage: str = "s32",
        out_channels: int = 512,
        block_mid_channels: int = 128,
        block_dilations: Sequence[int] = (2, 4, 6, 8),
    ) -> None:
        super().__init__(in_channels, in_strides)
        if in_stage not in in_channels:
            raise ValueError(f"DilatedEncoderNeck missing stage '{in_stage}'")
        self.in_stage = in_stage

        in_ch = in_channels[in_stage]
        self.lateral_conv = nn.Sequential(
            nn.Conv2d(in_ch, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.fpn_conv = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.dilated_blocks = nn.Sequential(
            *[
                _DilatedBottleneck(out_channels, block_mid_channels, d)
                for d in block_dilations
            ]
        )
        self._out_channels = {**in_channels, in_stage: out_channels}
        self._out_strides = dict(in_strides)

    @property
    def out_channels(self) -> dict[str, int]:
        return dict(self._out_channels)

    @property
    def out_strides(self) -> dict[str, int]:
        return dict(self._out_strides)

    def forward(self, features: FeaturePyramid) -> FeaturePyramid:
        out = dict(features)
        x = self.fpn_conv(self.lateral_conv(features[self.in_stage]))
        out[self.in_stage] = self.dilated_blocks(x)
        return out


@NECKS.register("HSCMNeck")
class HSCMNeck(BaseBackboneNeck):
    """Hierarchical Spatial Context Module applying Swin W-MSA/SW-MSA to selected stages."""

    def __init__(
        self,
        in_channels: dict[str, int],
        in_strides: dict[str, int],
        stages: Sequence[str] = ("s4", "s8", "s16"),
        num_heads: dict[str, int] | None = None,
        window_size: int = 8,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__(in_channels, in_strides)
        missing = [s for s in stages if s not in in_channels]
        if missing:
            raise ValueError(f"HSCMNeck stages missing from backbone: {missing}")

        default_heads = {"s4": 4, "s8": 8, "s16": 8, "s32": 8}
        heads_map = {**default_heads, **(num_heads or {})}
        self.blocks = nn.ModuleDict(
            {
                s: HSCMBlock(
                    dim=in_channels[s],
                    num_heads=int(heads_map.get(s, 4)),
                    window_size=window_size,
                    mlp_ratio=mlp_ratio,
                )
                for s in stages
            }
        )
        self._out_channels = dict(in_channels)
        self._out_strides = dict(in_strides)

    @property
    def out_channels(self) -> dict[str, int]:
        return dict(self._out_channels)

    @property
    def out_strides(self) -> dict[str, int]:
        return dict(self._out_strides)

    def forward(self, features: FeaturePyramid) -> FeaturePyramid:
        out = dict(features)
        for s, blk in self.blocks.items():
            out[s] = blk(out[s])
        return out


@NECKS.register("CAAMNeck")
class CAAMNeck(BaseBackboneNeck):
    """Applies CAAM + channel projection to s8 (TwinLiteNet+, TriLiteNet, TwinMixing)."""

    def __init__(
        self,
        in_channels: dict[str, int],
        in_strides: dict[str, int],
        in_stage: str = "s8",
        out_stage: str = "s8",
        out_channels: int | None = None,
        bin_size: tuple[int, int] = (2, 4),
        proj_type: str = "cbr",
    ) -> None:
        super().__init__(in_channels, in_strides)
        if in_stage not in in_channels:
            raise ValueError(f"CAAMNeck missing stage '{in_stage}'")
        self.in_stage = in_stage
        self.out_stage = out_stage

        in_ch = in_channels[in_stage]
        proj_out = out_channels if out_channels is not None else max(1, in_ch // 2)
        self.caam = CAAM(in_ch, num_classes=in_ch, bin_size=tuple(bin_size))
        if proj_type == "shuffle":
            self.proj: nn.Module = ShuffleUnitBR(in_ch, proj_out, kernel_size=3, stride=1)
        else:
            self.proj = ConvBatchnormPReLU(in_ch, proj_out, kernel_size=3, stride=1)

        self._out_channels = {**in_channels, out_stage: proj_out}
        self._out_strides = {**in_strides, out_stage: in_strides[in_stage]}

    @property
    def out_channels(self) -> dict[str, int]:
        return dict(self._out_channels)

    @property
    def out_strides(self) -> dict[str, int]:
        return dict(self._out_strides)

    def forward(self, features: FeaturePyramid) -> FeaturePyramid:
        out = dict(features)
        out[self.out_stage] = self.proj(self.caam(features[self.in_stage]))
        return out


class _SPPBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: tuple[int, ...] = (5, 9, 13)) -> None:
        super().__init__()
        mid = in_ch // 2
        self.cv1 = nn.Conv2d(in_ch, mid, kernel_size=1)
        self.cv2 = nn.Conv2d(mid * (len(k) + 1), out_ch, kernel_size=1)
        self.pools = nn.ModuleList(
            [nn.MaxPool2d(kernel_size=ks, stride=1, padding=ks // 2) for ks in k]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cv1(x)
        return self.cv2(torch.cat([x] + [p(x) for p in self.pools], dim=1))


@NECKS.register("SPPPANNeck")
class SPPPANNeck(BaseBackboneNeck):
    """TriLiteNet detection neck: downsamples s8 -> s16,s32 + SPP + LiteFPN + LitePAN."""

    def __init__(
        self,
        in_channels: dict[str, int],
        in_strides: dict[str, int],
        in_stage: str = "s8",
        out_channels: int = 128,
        out_stages: tuple[str, str, str] = ("det_s8", "det_s16", "det_s32"),
    ) -> None:
        super().__init__(in_channels, in_strides)
        if in_stage not in in_channels:
            raise ValueError(f"SPPPANNeck missing stage '{in_stage}'")
        self.in_stage = in_stage
        self.out_stages = out_stages
        ch = in_channels[in_stage]

        self.cbr1 = ConvBatchnormPReLU(ch, ch, kernel_size=3, stride=2)
        self.cbr2 = ConvBatchnormPReLU(ch, ch, kernel_size=3, stride=2)
        self.spp = _SPPBlock(ch, ch)

        self.lat_convs = nn.ModuleList([nn.Conv2d(ch, out_channels, 1) for _ in range(3)])
        self.fpn_convs = nn.ModuleList(
            [DepthwiseSeparableConv(out_channels, out_channels, 3) for _ in range(3)]
        )
        self.pan_down = nn.ModuleList(
            [DepthwiseSeparableConv(out_channels, out_channels, 3, stride=2) for _ in range(2)]
        )
        self.pan_smooth = nn.ModuleList(
            [DepthwiseSeparableConv(out_channels, out_channels, 3) for _ in range(3)]
        )

        self._out_channels = {
            **in_channels,
            out_stages[0]: out_channels,
            out_stages[1]: out_channels,
            out_stages[2]: out_channels,
        }
        self._out_strides = {
            **in_strides,
            out_stages[0]: 8,
            out_stages[1]: 16,
            out_stages[2]: 32,
        }

    @property
    def out_channels(self) -> dict[str, int]:
        return dict(self._out_channels)

    @property
    def out_strides(self) -> dict[str, int]:
        return dict(self._out_strides)

    def forward(self, features: FeaturePyramid) -> FeaturePyramid:
        out = dict(features)
        c3 = features[self.in_stage]
        c4 = self.cbr1(c3)
        c5 = self.spp(self.cbr2(c4))

        m5 = self.lat_convs[2](c5)
        m4 = self.lat_convs[1](c4) + F.interpolate(m5, size=c4.shape[-2:], mode="bilinear", align_corners=False)
        m3 = self.lat_convs[0](c3) + F.interpolate(m4, size=c3.shape[-2:], mode="bilinear", align_corners=False)

        p3 = self.fpn_convs[0](m3)
        p4 = self.fpn_convs[1](m4)
        p5 = self.fpn_convs[2](m5)

        b3 = p3
        b4 = self.pan_down[0](b3) + p4
        b5 = self.pan_down[1](b4) + p5

        out[self.out_stages[0]] = self.pan_smooth[0](b3)
        out[self.out_stages[1]] = self.pan_smooth[1](b4)
        out[self.out_stages[2]] = self.pan_smooth[2](b5)
        return out


@NECKS.register("UMobileViTDecoderNeck")
class UMobileViTDecoderNeck(BaseBackboneNeck):
    """U-MobileViT cross-attention + additive skip decoder (s64 -> s32 -> s16 -> dec_s8)."""

    def __init__(
        self,
        in_channels: dict[str, int],
        in_strides: dict[str, int],
        expansion_factor: float = 3.0,
        patch_size: tuple[int, int] = (2, 2),
        dropout_p: float = 0.1,
        norm_groups: int = 4,
        bias: bool = True,
        num_transformer_block: int = 2,
        out_stage: str = "dec_s8",
    ) -> None:
        super().__init__(in_channels, in_strides)
        for req in ("s8", "s16", "s32", "s64"):
            if req not in in_channels:
                raise ValueError(f"UMobileViTDecoderNeck missing stage '{req}'")
        d_model = in_channels["s64"]
        self.out_stage = out_stage

        dec_kw = dict(
            in_channels=d_model,
            expansion_factor=expansion_factor,
            patch_size=patch_size,
            dropout_p=dropout_p,
            norm_groups=min(norm_groups, d_model),
            bias=bias,
            num_transformer_block=num_transformer_block,
        )
        self.up_32 = get_upsample_block(d_model, bias=bias)
        self.dec_32 = nn.ModuleList([UMobileViTDecoderLayer(**dec_kw), UMobileViTDecoderLayer(**dec_kw)])

        self.up_16 = get_upsample_block(d_model, bias=bias)
        self.dec_16 = nn.ModuleList([UMobileViTDecoderLayer(**dec_kw)])

        self.up_8 = get_upsample_block(d_model, bias=bias)
        self.dec_8 = UMobileViTDecoderConcatLayer(
            in_channels=d_model,
            dropout_p=dropout_p,
            norm_groups=min(norm_groups, d_model),
            bias=bias,
        )

        self._out_channels = {**in_channels, out_stage: d_model}
        self._out_strides = {**in_strides, out_stage: 8}

    @property
    def out_channels(self) -> dict[str, int]:
        return dict(self._out_channels)

    @property
    def out_strides(self) -> dict[str, int]:
        return dict(self._out_strides)

    def forward(self, features: FeaturePyramid) -> FeaturePyramid:
        out = dict(features)
        z = self.up_32(features["s64"])
        for blk in self.dec_32:
            z = blk(z, features["s32"])

        z = self.up_16(z)
        for blk in self.dec_16:
            z = blk(z, features["s16"])

        z = self.dec_8(self.up_8(z), features["s8"])
        out[self.out_stage] = z
        return out
