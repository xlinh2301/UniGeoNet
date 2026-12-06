"""ESP, DESP, EPM, ShuffleUnit, and upsampling blocks for TwinLiteNet+, TriLiteNet, TwinMixing."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def channel_shuffle(x: torch.Tensor, groups: int) -> torch.Tensor:
    b, c, h, w = x.shape
    if groups <= 1 or c % groups != 0:
        return x
    return x.view(b, groups, c // groups, h, w).transpose(1, 2).contiguous().view(b, c, h, w)


def _hff_merge(branches: list[torch.Tensor]) -> torch.Tensor:
    """Hierarchical Feature Fusion (de-gridding) across parallel dilated branches."""
    merged = [branches[0]]
    running = branches[1]
    merged.append(running)
    for branch in branches[2:]:
        running = running + branch
        merged.append(running)
    return torch.cat(merged, dim=1)


class ConvBatchnormPReLU(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1,
        bn_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size,
            stride=stride,
            padding=(kernel_size - 1) // 2,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_ch, eps=bn_eps)
        self.act = nn.PReLU(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class BatchnormPReLU(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-3) -> None:
        super().__init__()
        self.bn = nn.BatchNorm2d(channels, eps=eps)
        self.act = nn.PReLU(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(x))


class DilatedConv(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
    ) -> None:
        super().__init__()
        padding = ((kernel_size - 1) // 2) * dilation
        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class DepthwiseSeparableConv(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        padding = ((kernel_size - 1) // 2) * dilation
        self.depthwise = nn.Conv2d(
            in_ch,
            in_ch,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=in_ch,
            bias=False,
        )
        self.pointwise = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


class StrideESP(nn.Module):
    """ESP downsampling module replacing 1x1 reduction with 3x3 stride-2 conv."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        n = max(1, out_ch // 5)
        n1 = out_ch - 4 * n
        self.c1 = DilatedConv(in_ch, n, kernel_size=3, stride=2)
        self.branches = nn.ModuleList(
            [
                DilatedConv(n, n1, kernel_size=3, dilation=1),
                DilatedConv(n, n, kernel_size=3, dilation=2),
                DilatedConv(n, n, kernel_size=3, dilation=4),
                DilatedConv(n, n, kernel_size=3, dilation=8),
                DilatedConv(n, n, kernel_size=3, dilation=16),
            ]
        )
        self.norm = BatchnormPReLU(out_ch, eps=1e-3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        reduced = self.c1(x)
        return self.norm(_hff_merge([b(reduced) for b in self.branches]))


class DepthwiseESP(nn.Module):
    """Depthwise dilated separable ESP block (TwinLiteNet+ / TriLiteNet)."""

    def __init__(self, in_ch: int, out_ch: int, add: bool = True) -> None:
        super().__init__()
        n = max(1, out_ch // 5)
        n1 = max(1, out_ch - 4 * n)
        self.c1 = DepthwiseSeparableConv(in_ch, n, kernel_size=1)
        self.branches = nn.ModuleList(
            [
                DepthwiseSeparableConv(n, n1, kernel_size=3, dilation=1),
                DepthwiseSeparableConv(n, n, kernel_size=3, dilation=2),
                DepthwiseSeparableConv(n, n, kernel_size=3, dilation=4),
                DepthwiseSeparableConv(n, n, kernel_size=3, dilation=8),
                DepthwiseSeparableConv(n, n, kernel_size=3, dilation=16),
            ]
        )
        self.norm = BatchnormPReLU(out_ch, eps=1e-3)
        self.add = add and (in_ch == out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        reduced = self.c1(x)
        merged = _hff_merge([b(reduced) for b in self.branches])
        if self.add:
            merged = x + merged
        return self.norm(merged)


class ShuffleUnit(nn.Module):
    """Lightweight grouped 1x1 + channel shuffle + depthwise dilated conv unit (TwinMixing)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
        with_norm: bool = False,
    ) -> None:
        super().__init__()
        padding = ((kernel_size - 1) // 2) * dilation
        mid = max(1, out_ch // 2)
        self.groups = math.gcd(math.gcd(in_ch, mid), math.gcd(mid, out_ch))
        self.with_norm = with_norm
        self.conv1 = nn.Conv2d(in_ch, mid, kernel_size=1, groups=self.groups, bias=False)
        self.conv2 = nn.Conv2d(
            mid,
            mid,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=mid,
            bias=False,
        )
        self.conv3 = nn.Conv2d(mid, out_ch, kernel_size=1, groups=self.groups, bias=False)
        self.avg_pool = (
            nn.AvgPool2d(kernel_size=kernel_size, stride=stride, padding=(kernel_size - 1) // 2)
            if stride == 2
            else None
        )
        if with_norm:
            self.bn1 = nn.BatchNorm2d(mid)
            self.act1 = nn.PReLU(mid)
            self.bn2 = nn.BatchNorm2d(mid)
            self.bn3 = nn.BatchNorm2d(out_ch)
            self.act2 = nn.PReLU(out_ch + in_ch if stride == 2 else out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = self.avg_pool(x) if self.avg_pool is not None else None
        out = self.conv1(x)
        if self.with_norm:
            out = self.act1(self.bn1(out))
        out = channel_shuffle(out, self.groups)
        out = self.conv2(out)
        if self.with_norm:
            out = self.bn2(out)
        out = self.conv3(out)
        if self.with_norm:
            out = self.bn3(out)

        if shortcut is not None:
            out = torch.cat([out, shortcut], dim=1)
        elif x.shape == out.shape:
            out = out + x
        return self.act2(out) if self.with_norm else out


class ShuffleUnitBR(ShuffleUnit):
    """Normalized ShuffleUnit with BN + PReLU (TwinMixing)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
    ) -> None:
        super().__init__(
            in_ch, out_ch, kernel_size=kernel_size, stride=stride, dilation=dilation, with_norm=True
        )


class StrideEPM(nn.Module):
    """Downsampling Efficient Pyramid Mixing block (TwinMixing)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        n = max(1, out_ch // 5)
        n1 = out_ch - 4 * n
        self.c1 = ShuffleUnit(in_ch, n, kernel_size=3, stride=2, dilation=1)
        red_ch = n + in_ch
        self.branches = nn.ModuleList(
            [
                ShuffleUnit(red_ch, n1, kernel_size=3, dilation=1),
                ShuffleUnit(red_ch, n, kernel_size=3, dilation=2),
                ShuffleUnit(red_ch, n, kernel_size=3, dilation=4),
                ShuffleUnit(red_ch, n, kernel_size=3, dilation=8),
                ShuffleUnit(red_ch, n, kernel_size=3, dilation=16),
            ]
        )
        self.norm = BatchnormPReLU(out_ch, eps=1e-3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        reduced = self.c1(x)
        return self.norm(_hff_merge([b(reduced) for b in self.branches]))


class EPM(nn.Module):
    """Efficient Pyramid Mixing block (TwinMixing)."""

    def __init__(self, in_ch: int, out_ch: int, add: bool = True) -> None:
        super().__init__()
        n = max(1, out_ch // 5)
        n1 = max(1, out_ch - 4 * n)
        self.c1 = ShuffleUnit(in_ch, n, kernel_size=1, stride=1, dilation=1)
        # When n == in_ch, ShuffleUnit residual keeps channel count n; otherwise out_ch=n.
        self.branches = nn.ModuleList(
            [
                ShuffleUnit(n, n1, kernel_size=3, dilation=1),
                ShuffleUnit(n, n, kernel_size=3, dilation=2),
                ShuffleUnit(n, n, kernel_size=3, dilation=4),
                ShuffleUnit(n, n, kernel_size=3, dilation=8),
                ShuffleUnit(n, n, kernel_size=3, dilation=16),
            ]
        )
        self.norm = BatchnormPReLU(out_ch, eps=1e-3)
        self.add = add and (in_ch == out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        reduced = self.c1(x)
        merged = _hff_merge([b(reduced) for b in self.branches])
        if self.add:
            merged = x + merged
        return self.norm(merged)


class AvgDownsampler(nn.Module):
    """Pyramid average pooling producing downsampled input image shortcuts."""

    def __init__(self, num_downsamples: int) -> None:
        super().__init__()
        self.pools = nn.ModuleList(
            [nn.AvgPool2d(3, stride=2, padding=1) for _ in range(num_downsamples)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for pool in self.pools:
            x = pool(x)
        return x


class UpSimpleBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.deconv = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2, bias=False)
        self.norm = BatchnormPReLU(out_ch, eps=1e-3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.deconv(x))


class UpConvBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        skip_ch: int = 3,
        last: bool = False,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        self.last = last
        self.up_conv = UpSimpleBlock(in_ch, out_ch)
        if not last:
            self.conv1 = ConvBatchnormPReLU(out_ch + skip_ch, out_ch, kernel_size)
        self.conv2 = ConvBatchnormPReLU(out_ch, out_ch, kernel_size)

    def forward(self, x: torch.Tensor, skip_img: torch.Tensor | None = None) -> torch.Tensor:
        x = self.up_conv(x)
        if not self.last and skip_img is not None:
            x = self.conv1(torch.cat([x, skip_img], dim=1))
        return self.conv2(x)


class DualBranchUpConvBlock(nn.Module):
    """Dual Branch Upsampling (DBU) block combining fine transposed-conv and coarse bilinear paths."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        skip_ch: int = 3,
        last: bool = False,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        self.last = last
        self.up_conv = UpSimpleBlock(in_ch, out_ch)
        self.cg_branch = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.PReLU(out_ch),
        )
        if not last:
            self.conv1 = ConvBatchnormPReLU(out_ch + skip_ch, out_ch, kernel_size)

    def forward(self, x: torch.Tensor, skip_img: torch.Tensor | None = None) -> torch.Tensor:
        fd = self.up_conv(x)
        if not self.last and skip_img is not None:
            fd = self.conv1(torch.cat([fd, skip_img], dim=1))
        return fd + self.cg_branch(x)
