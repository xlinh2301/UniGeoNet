"""ESPNet-based (TwinLiteNet+, TriLiteNet) and ShuffleEPM-based (TwinMixing) backbones."""

from __future__ import annotations

import torch
import torch.nn as nn

from core.registry import BACKBONES
from core.types import FeaturePyramid
from models.layers import (
    AvgDownsampler,
    ConvBatchnormPReLU,
    DepthwiseESP,
    EPM,
    ShuffleUnitBR,
    StrideEPM,
    StrideESP,
)

from .base import BaseBackbone

_TWL_VARIANTS: dict[str, dict[str, object]] = {
    "nano": {"p": 1, "q": 1, "channels": (4, 8, 16, 32, 64)},
    "small": {"p": 2, "q": 3, "channels": (8, 16, 32, 64, 128)},
    "medium": {"p": 3, "q": 5, "channels": (16, 32, 64, 128, 256)},
    "large": {"p": 5, "q": 7, "channels": (32, 64, 128, 256, 512)},
}

_TRILITE_VARIANTS: dict[str, dict[str, object]] = {
    "tiny": {"p": 1, "q": 1, "channels": (4, 8, 16, 32, 64)},
    "small": {"p": 2, "q": 3, "channels": (8, 16, 32, 64, 128)},
    "base": {"p": 3, "q": 5, "channels": (16, 32, 64, 128, 256)},
}

_TWINMIX_VARIANTS: dict[str, dict[str, int]] = {
    "nano": {"p": 2, "q": 3, "planes": 8},
    "tiny": {"p": 3, "q": 5, "planes": 16},
    "base": {"p": 5, "q": 7, "planes": 32},
    "large": {"p": 7, "q": 9, "planes": 64},
}


@BACKBONES.register("ESPEncoderBackbone")
class ESPEncoderBackbone(BaseBackbone):
    """Shared ESP / DepthwiseESP encoder for TwinLiteNet+ and TriLiteNet."""

    def __init__(
        self,
        variant: str = "large",
        family: str = "twinliteplus",
        in_channels: int = 3,
        include_b3: bool = True,
        expose_feats: bool = False,
    ) -> None:
        super().__init__()
        self.expose_feats = bool(expose_feats)
        table = _TWL_VARIANTS if family == "twinliteplus" else _TRILITE_VARIANTS
        if variant not in table:
            raise ValueError(f"Unknown variant '{variant}' for family '{family}': {sorted(table)}")
        cfg = table[variant]
        p = int(cfg["p"])  # type: ignore[arg-type]
        q = int(cfg["q"])  # type: ignore[arg-type]
        ch: tuple[int, ...] = cfg["channels"]  # type: ignore[assignment]

        self.level1 = ConvBatchnormPReLU(in_channels, ch[0], stride=2)
        self.sample1 = AvgDownsampler(1)
        self.sample2 = AvgDownsampler(2)

        self.b1 = ConvBatchnormPReLU(ch[0] + in_channels, ch[1])
        self.level2_0 = StrideESP(ch[1], ch[2])
        self.level2 = nn.ModuleList([DepthwiseESP(ch[2], ch[2]) for _ in range(p)])

        self.b2 = ConvBatchnormPReLU(ch[3] + in_channels, ch[3] + in_channels)
        self.level3_0 = StrideESP(ch[3] + in_channels, ch[3])
        self.level3 = nn.ModuleList([DepthwiseESP(ch[3], ch[3]) for _ in range(q)])

        self.b3 = ConvBatchnormPReLU(ch[4], ch[2]) if include_b3 else None
        s8_out = ch[2] if include_b3 else ch[4]

        self._out_channels = {"s8": s8_out, "img_s2": in_channels, "img_s4": in_channels}
        self._out_strides = {"s8": 8, "img_s2": 2, "img_s4": 4}
        if self.expose_feats:
            # real encoder features as decoder skips (SubLane); the default keeps paper behaviour
            self._out_channels.update({"feat_s2": ch[0], "feat_s4": ch[2]})
            self._out_strides.update({"feat_s2": 2, "feat_s4": 4})

    @property
    def out_channels(self) -> dict[str, int]:
        return dict(self._out_channels)

    @property
    def out_strides(self) -> dict[str, int]:
        return dict(self._out_strides)

    def forward(self, x: torch.Tensor) -> FeaturePyramid:
        out0 = self.level1(x)
        inp1 = self.sample1(x)
        inp2 = self.sample2(x)

        out1_0 = self.level2_0(self.b1(torch.cat([out0, inp1], dim=1)))
        out1 = out1_0
        for layer in self.level2:
            out1 = layer(out1)

        out2_0 = self.level3_0(self.b2(torch.cat([out1, out1_0, inp2], dim=1)))
        out2 = out2_0
        for layer in self.level3:
            out2 = layer(out2)

        s8 = torch.cat([out2_0, out2], dim=1)
        if self.b3 is not None:
            s8 = self.b3(s8)
        out = {"s8": s8, "img_s2": inp1, "img_s4": inp2}
        if self.expose_feats:
            out["feat_s2"] = out0
            out["feat_s4"] = out1
        return out


@BACKBONES.register("TwinMixingBackbone")
class TwinMixingBackbone(BaseBackbone):
    """ShuffleUnitBR + EPM / StrideEPM encoder for TwinMixing (2026)."""

    def __init__(self, variant: str = "base", in_channels: int = 3) -> None:
        super().__init__()
        if variant not in _TWINMIX_VARIANTS:
            raise ValueError(f"Unknown TwinMixing variant '{variant}': {sorted(_TWINMIX_VARIANTS)}")
        spec = _TWINMIX_VARIANTS[variant]
        planes, p, q = spec["planes"], spec["p"], spec["q"]

        self.level1 = ShuffleUnitBR(in_channels, planes, kernel_size=3, stride=2)
        self.sample1 = AvgDownsampler(1)
        self.sample2 = AvgDownsampler(2)

        self.b1 = ShuffleUnitBR(planes + in_channels * 2, planes * 2, kernel_size=3)
        self.level2_0 = StrideEPM(planes * 2, planes * 4)
        self.level2 = nn.ModuleList([EPM(planes * 4, planes * 4) for _ in range(p)])

        b2_ch = planes * 8 + in_channels
        self.b2 = ShuffleUnitBR(b2_ch, b2_ch, kernel_size=3)
        self.level3_0 = StrideEPM(b2_ch, planes * 8)
        self.level3 = nn.ModuleList([EPM(planes * 8, planes * 8) for _ in range(q)])
        self.b3 = ShuffleUnitBR(planes * 16, planes * 4, kernel_size=3)

        self._out_channels = {"s8": planes * 4, "img_s2": in_channels, "img_s4": in_channels}
        self._out_strides = {"s8": 8, "img_s2": 2, "img_s4": 4}

    @property
    def out_channels(self) -> dict[str, int]:
        return dict(self._out_channels)

    @property
    def out_strides(self) -> dict[str, int]:
        return dict(self._out_strides)

    def forward(self, x: torch.Tensor) -> FeaturePyramid:
        out0 = self.level1(x)
        inp1 = self.sample1(x)
        inp2 = self.sample2(x)

        out1_0 = self.level2_0(self.b1(torch.cat([out0, inp1], dim=1)))
        out1 = out1_0
        for layer in self.level2:
            out1 = layer(out1)

        out2_0 = self.level3_0(self.b2(torch.cat([out1, out1_0, inp2], dim=1)))
        out2 = out2_0
        for layer in self.level3:
            out2 = layer(out2)

        s8 = self.b3(torch.cat([out2_0, out2], dim=1))
        return {"s8": s8, "img_s2": inp1, "img_s4": inp2}
