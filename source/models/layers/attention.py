"""Attention modules: SE (ChannelAttention), SAM (SpatialAttention), and CAAM/PCAA."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """Dual-pooling Squeeze-and-Excitation channel attention (UniPercepNet-S Eqs. 1-6)."""

    def __init__(self, channels: int, reduction_rate: int = 16) -> None:
        super().__init__()
        mid = max(1, channels // reduction_rate)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.excitation = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.excitation(self.avg_pool(x))
        max_out = self.excitation(self.max_pool(x))
        attention = self.sigmoid(avg_out + max_out)
        return attention * x


class SpatialAttention(nn.Module):
    """Spatial Attention Module (SAM) with channel avg/max pooling + 7x7 conv (UniPercepNet-S Eqs. 24-28)."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=True
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_feat = torch.mean(x, dim=1, keepdim=True)
        max_feat, _ = torch.max(x, dim=1, keepdim=True)
        attn = self.sigmoid(self.conv(torch.cat([avg_feat, max_feat], dim=1)))
        return attn * x


def _patch_split(x: torch.Tensor, bin_size: tuple[int, int]) -> torch.Tensor:
    b, c, h, w = x.shape
    bh, bw = bin_size
    rh, rw = h // bh, w // bw
    out = x.view(b, c, bh, rh, bw, rw).permute(0, 2, 4, 3, 5, 1).contiguous()
    return out.view(b, bh * bw, rh, rw, c)


def _patch_recover(x: torch.Tensor, bin_size: tuple[int, int]) -> torch.Tensor:
    b, _, rh, rw, c = x.shape
    bh, bw = bin_size
    out = x.view(b, bh, bw, rh, rw, c).permute(0, 5, 1, 3, 2, 4).contiguous()
    return out.view(b, c, bh * rh, bw * rw)


class _CAAMGCN(nn.Module):
    def __init__(self, num_nodes: int, num_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(num_nodes, num_nodes, kernel_size=1, bias=False)
        self.relu = nn.PReLU(num_nodes)
        self.conv2 = nn.Linear(num_channels, num_channels, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.relu(self.conv1(x) + x))


class CAAM(nn.Module):
    """Class Activation Attention / PCAA module shared by TwinLiteNet+, TriLiteNet, TwinMixing."""

    def __init__(
        self,
        feat_in: int,
        num_classes: int | None = None,
        bin_size: tuple[int, int] = (2, 4),
    ) -> None:
        super().__init__()
        k = num_classes if num_classes is not None else feat_in
        feat_inner = max(1, feat_in // 2)
        self.bin_size = bin_size
        self.conv_cam = nn.Conv2d(feat_in, k, kernel_size=1)
        self.pool_cam = nn.AdaptiveAvgPool2d(bin_size)
        self.sigmoid = nn.Sigmoid()

        bin_num = bin_size[0] * bin_size[1]
        self.gcn = _CAAMGCN(bin_num, feat_in)
        self.fuse = nn.Conv2d(bin_num, 1, kernel_size=1)
        self.proj_query = nn.Linear(feat_in, feat_inner)
        self.proj_key = nn.Linear(feat_in, feat_inner)
        self.proj_value = nn.Linear(feat_in, feat_inner)
        self.conv_out = nn.Sequential(
            nn.Conv2d(feat_inner, feat_in, kernel_size=1, bias=False),
            nn.BatchNorm2d(feat_in),
            nn.PReLU(feat_in),
        )
        self.relu = nn.PReLU(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bh, bw = self.bin_size
        h, w = x.shape[-2:]
        # Pad gracefully if arbitrary test resolution is not divisible by bin_size.
        pad_h = (bh - h % bh) % bh
        pad_w = (bw - w % bw) % bw
        work = F.pad(x, (0, pad_w, 0, pad_h)) if (pad_h or pad_w) else x

        cam = self.conv_cam(work)
        cls_score = self.sigmoid(self.pool_cam(cam))
        cam_p = _patch_split(cam, self.bin_size)
        x_p = _patch_split(work, self.bin_size)

        b, n_bins, rh, rw, k = cam_p.shape
        c = x_p.shape[-1]
        cam_flat = cam_p.view(b, n_bins, rh * rw, k)
        x_flat = x_p.view(b, n_bins, rh * rw, c)

        bin_conf = cls_score.view(b, k, -1).transpose(1, 2).unsqueeze(3)
        pix_conf = F.softmax(cam_flat, dim=2)
        local_feats = self.gcn(torch.matmul(pix_conf.transpose(2, 3), x_flat) * bin_conf)
        global_feats = self.relu(self.fuse(local_feats)).repeat(1, n_bins, 1, 1)

        q = self.proj_query(x_flat)
        k_proj = self.proj_key(local_feats)
        v_proj = self.proj_value(global_feats)
        aff = F.softmax(torch.matmul(q, k_proj.transpose(2, 3)), dim=-1)
        out = torch.matmul(aff, v_proj).view(b, n_bins, rh, rw, -1)
        out = _patch_recover(out, self.bin_size)
        if pad_h or pad_w:
            out = out[..., :h, :w]
        return x + self.conv_out(out)
