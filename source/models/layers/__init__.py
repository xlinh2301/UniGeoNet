"""Shared architectural building blocks across perception papers."""

from .attention import CAAM, ChannelAttention, SpatialAttention
from .esp_blocks import (
    AvgDownsampler,
    ConvBatchnormPReLU,
    DepthwiseESP,
    DepthwiseSeparableConv,
    DilatedConv,
    DualBranchUpConvBlock,
    EPM,
    ShuffleUnit,
    ShuffleUnitBR,
    StrideEPM,
    StrideESP,
    UpConvBlock,
    UpSimpleBlock,
)
from .mobilevit_blocks import (
    SeparableAttention,
    UMobileViTDecoderConcatLayer,
    UMobileViTDecoderLayer,
    UMobileViTEncoderLayer,
    get_downsample_block,
    get_upsample_block,
)
from .swin_blocks import HSCMBlock

__all__ = [
    "ChannelAttention",
    "SpatialAttention",
    "CAAM",
    "AvgDownsampler",
    "ConvBatchnormPReLU",
    "DepthwiseSeparableConv",
    "DilatedConv",
    "StrideESP",
    "DepthwiseESP",
    "UpSimpleBlock",
    "UpConvBlock",
    "ShuffleUnit",
    "ShuffleUnitBR",
    "StrideEPM",
    "EPM",
    "DualBranchUpConvBlock",
    "HSCMBlock",
    "SeparableAttention",
    "UMobileViTEncoderLayer",
    "UMobileViTDecoderLayer",
    "UMobileViTDecoderConcatLayer",
    "get_downsample_block",
    "get_upsample_block",
]
