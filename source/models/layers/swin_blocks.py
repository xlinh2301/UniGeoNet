"""2D Swin W-MSA / SW-MSA Hierarchical Spatial Context Module (HSCM-Lane Eqs. 4-8)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    b, h, w, c = x.shape
    x = x.view(b, h // window_size, window_size, w // window_size, window_size, c)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size * window_size, c)


def _window_reverse(
    windows: torch.Tensor, window_size: int, h: int, w: int
) -> torch.Tensor:
    b = int(windows.shape[0] // ((h // window_size) * (w // window_size)))
    x = windows.view(b, h // window_size, w // window_size, window_size, window_size, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)


class _WindowAttentionBlock(nn.Module):
    """Single W-MSA or SW-MSA Swin block with normalized-space residual + whole-map shortcut."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int = 8,
        shift_size: int = 0,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.window_size = window_size
        self.shift_size = shift_size

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, dim),
        )

    def _compute_attn_mask(
        self, h: int, w: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor | None:
        if self.shift_size == 0:
            return None
        img_mask = torch.zeros((1, h, w, 1), device=device, dtype=dtype)
        m = self.window_size
        s = self.shift_size
        h_slices = (slice(0, -m), slice(-m, -s), slice(-s, None))
        w_slices = (slice(0, -m), slice(-m, -s), slice(-s, None))
        cnt = 0
        for hs in h_slices:
            for ws in w_slices:
                img_mask[:, hs, ws, :] = cnt
                cnt += 1
        mask_windows = _window_partition(img_mask, m).squeeze(-1)  # (nW, M*M)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        return attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(attn_mask == 0, 0.0)

    def forward(self, x_nchw: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x_nchw.shape
        m = self.window_size
        pad_b = (m - h % m) % m
        pad_r = (m - w % m) % m
        work = F.pad(x_nchw, (0, pad_r, 0, pad_b)) if (pad_b or pad_r) else x_nchw
        hp, wp = work.shape[-2:]

        x_hwc = work.permute(0, 2, 3, 1).contiguous()
        if self.shift_size > 0:
            shifted = torch.roll(x_hwc, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted = x_hwc

        x_win = _window_partition(shifted, m)  # (B*nW, M*M, C)
        n_win = x_win.shape[0]
        n_tok = m * m

        # Eqs. 5-7: normalize per window, attend, add residual to normalized tensor, then MLP.
        nw = self.norm1(x_win)
        qkv = (
            self.qkv(nw)
            .view(n_win, n_tok, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        attn_mask = self._compute_attn_mask(hp, wp, x_win.device, x_win.dtype)
        if attn_mask is not None:
            num_w = attn_mask.shape[0]
            attn_scores = attn_scores.view(b, num_w, self.num_heads, n_tok, n_tok)
            attn_scores = attn_scores + attn_mask.unsqueeze(1).unsqueeze(0)
            attn_scores = attn_scores.view(-1, self.num_heads, n_tok, n_tok)

        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_out = torch.matmul(attn_probs, v).transpose(1, 2).reshape(n_win, n_tok, c)
        attn_out = self.proj(attn_out)

        bw = nw + attn_out
        yw = bw + self.mlp(self.norm2(bw))

        merged = _window_reverse(yw, m, hp, wp)
        if self.shift_size > 0:
            merged = torch.roll(merged, shifts=(self.shift_size, self.shift_size), dims=(1, 2))

        out_nchw = merged.permute(0, 3, 1, 2).contiguous()
        if pad_b or pad_r:
            out_nchw = out_nchw[..., :h, :w]
        # Eq. 8: unnormalized whole-map shortcut.
        return out_nchw + x_nchw


class HSCMBlock(nn.Module):
    """Two-layer Swin block (W-MSA followed by SW-MSA) for a single feature scale."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int = 8,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.w_msa = _WindowAttentionBlock(
            dim=dim,
            num_heads=num_heads,
            window_size=window_size,
            shift_size=0,
            mlp_ratio=mlp_ratio,
        )
        self.sw_msa = _WindowAttentionBlock(
            dim=dim,
            num_heads=num_heads,
            window_size=window_size,
            shift_size=window_size // 2,
            mlp_ratio=mlp_ratio,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.sw_msa(self.w_msa(x))
