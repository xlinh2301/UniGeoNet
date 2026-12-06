"""Pure-PyTorch Mamba-2 (SSD) core, 2D scan orders and hybrid token-mixer blocks (DirScan-Mamba).

No mamba-ssm / Triton / custom CUDA: the SSD is the chunked matmul ("minimal discrete") form of
Dao & Gu 2024, Listing 1, specialised to ngroups=1.  Everything runs in FP32 (autocast disabled),
so the module exports to ONNX with standard ops (CumSum, Einsum/MatMul, Exp, Gather).

Deviation from the 1D Mamba-2 layer: the causal conv1d over the sequence is replaced by a 2D
depthwise conv applied before flattening (VMamba-style), because the scan order is a permutation
of the 2D grid and the same pre-conv must serve every scan.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------------------------
# SSD core
# --------------------------------------------------------------------------------------------
_TRIL_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def _tril(t: int, device: torch.device) -> torch.Tensor:
    key = (t, str(device))
    m = _TRIL_CACHE.get(key)
    if m is None:
        m = torch.tril(torch.ones(t, t, dtype=torch.bool, device=device))
        _TRIL_CACHE[key] = m
    return m


def segsum(x: torch.Tensor) -> torch.Tensor:
    """(..., T) -> (..., T, T) with out[..., i, j] = sum_{k=j+1..i} x[k] (i >= j), -inf above diag.
    Reference (stable) form of Dao & Gu; the fast path below uses cumsum differences."""
    t = x.size(-1)
    xe = x.unsqueeze(-1).expand(*x.shape, t)
    strict = torch.tril(torch.ones(t, t, dtype=torch.bool, device=x.device), diagonal=-1)
    xe = xe.masked_fill(~strict, 0.0)
    xs = torch.cumsum(xe, dim=-2)
    incl = torch.tril(torch.ones(t, t, dtype=torch.bool, device=x.device), diagonal=0)
    return xs.masked_fill(~incl, float("-inf"))


def _decay_matrix(a_cs: torch.Tensor) -> torch.Tensor:
    """exp(segsum) from the inclusive cumsum: exp(a_cs[i] - a_cs[j]) for i >= j else 0 (FP32)."""
    t = a_cs.size(-1)
    d = (a_cs.unsqueeze(-1) - a_cs.unsqueeze(-2)).masked_fill(~_tril(t, a_cs.device), float("-inf"))
    return torch.exp(d)


def infer_chunk(n_seq: int, nheads: int, length: int, chunk: int, single_budget: int = 4 * 2 ** 20) -> int:
    """Inference chunk: one chunk (quadratic form, fewest kernels) if the (n_seq*H*L^2) decay matrix
    is small, otherwise the training chunk (L-matrix traffic grows with chunk size)."""
    n_seq, nheads, length = int(n_seq), int(nheads), int(length)
    return length if n_seq * nheads * length * length <= single_budget else int(chunk)


def ssd_chunked(
    x: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, chunk: int = 64
) -> torch.Tensor:
    """Chunked SSD scan.

    x: (B, L, H, P) inputs (already multiplied by dt), a: (B, L, H) log-decay (A*dt <= 0),
    b, c: (B, L, N) shared over heads (ngroups=1).  Returns y: (B, L, H, P) with
    h_t = exp(a_t) h_{t-1} + x_t b_t^T,  y_t = h_t c_t.  Exact for any chunk size.
    """
    bsz, length, nh, p = x.shape
    if chunk >= length:  # single chunk: quadratic (masked-attention) form only
        a_cs = torch.cumsum(a.transpose(1, 2), dim=-1)  # (B, H, L)
        lmat = _decay_matrix(a_cs)  # (B, H, L, S)
        cb = torch.einsum("bln,bsn->bls", c, b)
        return torch.einsum("bhls,bshp->blhp", cb.unsqueeze(1) * lmat, x)
    pad = (-length) % chunk
    if pad:
        # Zero input and zero log-decay at the tail: causal, so earlier outputs are unaffected.
        x = F.pad(x, (0, 0, 0, 0, 0, pad))
        a = F.pad(a, (0, 0, 0, pad))
        b = F.pad(b, (0, 0, 0, pad))
        c = F.pad(c, (0, 0, 0, pad))
    nc = (length + pad) // chunk
    n = b.shape[-1]
    x = x.reshape(bsz, nc, chunk, nh, p)
    b = b.reshape(bsz, nc, chunk, n)
    c = c.reshape(bsz, nc, chunk, n)
    a = a.reshape(bsz, nc, chunk, nh).permute(0, 3, 1, 2)  # (B, H, c, l)
    a_cs = torch.cumsum(a, dim=-1)

    # 1) intra-chunk (diagonal blocks)
    lmat = _decay_matrix(a_cs)  # (B, H, c, l, s)
    cb = torch.einsum("bcln,bcsn->bcls", c, b)  # (B, c, l, s)
    y_diag = torch.einsum("bhcls,bcshp->bclhp", cb.unsqueeze(1) * lmat, x)

    # 2) per-chunk final states
    decay_states = torch.exp(a_cs[..., -1:] - a_cs)  # (B, H, c, l)
    xb = x * decay_states.permute(0, 2, 3, 1).unsqueeze(-1)  # (B, c, l, H, P)
    states = torch.einsum("bcln,bclhp->bchpn", b, xb)  # (B, c, H, P, N)

    # 3) inter-chunk recurrence on chunk states
    states = torch.cat([torch.zeros_like(states[:, :1]), states], dim=1)  # (B, c+1, H, P, N)
    decay_chunk = _decay_matrix(F.pad(torch.cumsum(a_cs[..., -1], dim=-1), (1, 0)))  # (B, H, c+1, c+1)
    new_states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)
    states = new_states[:, :-1]  # state entering each chunk

    # 4) state -> output
    out_decay = torch.exp(a_cs).permute(0, 2, 3, 1).unsqueeze(-1)  # (B, c, l, H, 1)
    y_off = torch.einsum("bcln,bchpn->bclhp", c, states) * out_decay

    y = (y_diag + y_off).reshape(bsz, nc * chunk, nh, p)
    return y[:, :length]


def ssd_naive(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Sequential reference recurrence (tests only)."""
    bsz, length, nh, p = x.shape
    n = b.shape[-1]
    h = x.new_zeros(bsz, nh, p, n)
    ys = []
    for t in range(length):
        h = h * torch.exp(a[:, t])[:, :, None, None] + x[:, t, :, :, None] * b[:, t, None, None, :]
        ys.append(torch.einsum("bhpn,bn->bhp", h, c[:, t]))
    return torch.stack(ys, dim=1)


# --------------------------------------------------------------------------------------------
# Scan orders (permutations of the flattened H*W grid, row-major index i*W + j)
# --------------------------------------------------------------------------------------------
def _grid(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    ii, jj = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    return ii.ravel(), jj.ravel()


def order_row_b2t(h: int, w: int) -> np.ndarray:
    """Rows bottom-to-top, each row left-to-right (raster)."""
    ii, jj = _grid(h, w)
    return np.lexsort((jj, -ii))


def order_orientation(h: int, w: int, phi_deg: float) -> np.ndarray:
    """Scan along direction (cos phi, sin phi) in image coords (x right, y down).

    Tokens on the same line parallel to the direction are contiguous; lines are visited in
    increasing order of the perpendicular coordinate.  phi in {0, 45, 90, 135}.
    """
    ii, jj = _grid(h, w)
    x, y = jj.astype(np.int64), ii.astype(np.int64)
    if phi_deg == 0:  # lines y=const, along +x
        return np.lexsort((x, y))
    if phi_deg == 90:  # lines x=const, along +y
        return np.lexsort((y, x))
    if phi_deg == 45:  # direction (1,1): lines x-y=const, along +x
        return np.lexsort((x, x - y))
    if phi_deg == 135:  # direction (-1,1): lines x+y=const, along +y
        return np.lexsort((y, x + y))
    raise ValueError(f"unsupported orientation {phi_deg}")


def order_ray(h: int, w: int, vp: Sequence[float], tokens_per_ray: int | None = None) -> np.ndarray:
    """Rays around the vanishing point: tokens sorted by angle, grouped into equal-size rays
    (``tokens_per_ray`` default = h, i.e. w rays), and inside each ray by radius (VP outwards).

    vp = (vx, vy) normalised to the network input frame; angles use pixel-aspect geometry.
    """
    ii, jj = _grid(h, w)
    xc = (jj + 0.5) / w - float(vp[0])
    yc = (ii + 0.5) / h - float(vp[1])
    dx, dy = xc * w, yc * h  # grid-cell units (square cells)
    ang = np.arctan2(dy, dx)
    rad = np.hypot(dx, dy)
    k = int(tokens_per_ray or h)
    by_ang = np.argsort(ang, kind="stable")
    ray_id = np.empty(h * w, dtype=np.int64)
    ray_id[by_ang] = np.arange(h * w) // k
    return np.lexsort((rad, ray_id))


def build_scan_set(h: int, w: int, scans: Sequence[str], vp: Sequence[float] = (0.5, 0.42)) -> tuple[np.ndarray, list[int]]:
    """Return (perms (S, N), group_of_scan list).  Scan names:
    row_b2t, ray, dir0/dir45/dir90/dir135 (bidirectional: forward + reversed in the same group).
    """
    perms: list[np.ndarray] = []
    groups: list[int] = []
    for g, name in enumerate(scans):
        if name == "row_b2t":
            perms.append(order_row_b2t(h, w))
            groups.append(g)
        elif name == "ray":
            perms.append(order_ray(h, w, vp))
            groups.append(g)
        elif name.startswith("dir"):
            p = order_orientation(h, w, float(name[3:]))
            perms += [p, p[::-1].copy()]
            groups += [g, g]
        else:
            raise ValueError(f"unknown scan '{name}'")
    sizes = [groups.count(g) for g in range(len(scans))]
    if len(set(sizes)) != 1:
        raise ValueError(f"scan groups must have equal size (got {dict(zip(scans, sizes))})")
    return np.stack(perms, 0), groups


class ScanCache:
    """Device-side cache of gather indices for a scan set, keyed by (H, W, device)."""

    def __init__(self, scans: Sequence[str], vp: Sequence[float] = (0.5, 0.42)) -> None:
        self.scans = tuple(scans)
        self.vp = tuple(float(v) for v in vp)
        self._cache: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor, list[int]]] = {}

    @property
    def num_groups(self) -> int:
        return len(self.scans)

    def get(self, h: int, w: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        key = (h, w, str(device))
        if key not in self._cache:
            perms, groups = build_scan_set(h, w, self.scans, self.vp)
            s, n = perms.shape
            inv = np.argsort(perms, axis=1)
            fwd = torch.as_tensor(perms.reshape(-1), dtype=torch.long, device=device)
            bwd = torch.as_tensor((inv + np.arange(s)[:, None] * n).reshape(-1), dtype=torch.long, device=device)
            self._cache[key] = (fwd, bwd, groups)
        return self._cache[key]


# --------------------------------------------------------------------------------------------
# Mamba-2 mixer over 2D scan sets
# --------------------------------------------------------------------------------------------
class Mamba2Mixer2D(nn.Module):
    """Mamba-2 SSD token mixer on a (B, C, H, W) map over S scan orders grouped into G groups.

    Group output = mean of its scans (fwd/bwd); groups combined with per-pixel weights
    (B, G, H, W) or uniformly.  Gated RMSNorm (y * silu(z)) as in Mamba-2.
    """

    def __init__(
        self,
        dim: int,
        d_state: int = 16,
        headdim: int = 16,
        expand: float = 2.0,
        d_conv: int = 3,
        chunk: int = 64,
        dt_min: float = 1e-3,
        dt_max: float = 1e-1,
    ) -> None:
        super().__init__()
        self.d_inner = int(round(expand * dim))
        if self.d_inner % headdim != 0:
            raise ValueError(f"d_inner {self.d_inner} not divisible by headdim {headdim}")
        self.headdim, self.d_state, self.chunk = headdim, d_state, int(chunk)
        self.nheads = self.d_inner // headdim
        c_xbc = self.d_inner + 2 * d_state
        self.in_proj = nn.Conv2d(dim, self.d_inner + c_xbc + self.nheads, 1, bias=False)
        self.conv = nn.Conv2d(c_xbc, c_xbc, d_conv, padding=d_conv // 2, groups=c_xbc, bias=True)
        dt = torch.exp(torch.rand(self.nheads) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))  # inverse softplus
        self.A_log = nn.Parameter(torch.log(torch.empty(self.nheads).uniform_(1.0, 16.0)))
        self.D = nn.Parameter(torch.ones(self.nheads))
        self.norm_weight = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Conv2d(self.d_inner, dim, 1, bias=False)

    def forward(self, x: torch.Tensor, scan: ScanCache, weights: torch.Tensor | None = None) -> torch.Tensor:
        bsz, _, h, w = x.shape
        n_tok = h * w
        zxbcdt = self.in_proj(x)
        z, xbc, dt = torch.split(zxbcdt, [self.d_inner, self.d_inner + 2 * self.d_state, self.nheads], dim=1)
        xbc = F.silu(self.conv(xbc))
        xbc = xbc.flatten(2).transpose(1, 2)  # (B, N, Cxbc)
        dt = F.softplus(dt.flatten(2).transpose(1, 2) + self.dt_bias)  # (B, N, H)

        fwd, bwd, groups = scan.get(h, w, x.device)
        s = len(groups)
        seq = torch.cat([xbc, dt], dim=-1)[:, fwd].reshape(bsz * s, n_tok, -1)  # (B*S, N, C)
        xs, bs, cs, dts = torch.split(seq, [self.d_inner, self.d_state, self.d_state, self.nheads], dim=-1)
        a_neg = -torch.exp(self.A_log)
        xs = xs.reshape(bsz * s, n_tok, self.nheads, self.headdim)
        chunk = self.chunk if self.training else infer_chunk(bsz * s, self.nheads, n_tok, self.chunk)
        y = ssd_chunked(xs * dts.unsqueeze(-1), dts * a_neg, bs, cs, chunk=chunk)
        y = y.reshape(bsz, s * n_tok, self.d_inner)[:, bwd].reshape(bsz, s, n_tok, self.d_inner)

        n_groups = max(groups) + 1  # groups are contiguous and equal-size (checked in build_scan_set)
        yg = y if s == n_groups else y.reshape(bsz, n_groups, s // n_groups, n_tok, self.d_inner).mean(dim=2)
        if weights is None:
            y = yg[:, 0] if n_groups == 1 else yg.mean(dim=1)
        else:
            wt = weights.flatten(2).unsqueeze(-1)  # (B, G, N, 1)
            y = (yg * wt).sum(dim=1)

        x_skip = xbc[..., : self.d_inner].reshape(bsz, n_tok, self.nheads, self.headdim)
        y = y + (x_skip * self.D[:, None]).reshape(bsz, n_tok, self.d_inner)
        zt = z.flatten(2).transpose(1, 2)
        y = y * F.silu(zt)
        if torch.onnx.is_in_onnx_export():
            y = y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.norm_weight
        else:
            y = F.rms_norm(y, (self.d_inner,), self.norm_weight, 1e-6)
        return self.out_proj(y.transpose(1, 2).reshape(bsz, self.d_inner, h, w))


class HybridMambaBlock(nn.Module):
    """Pre-norm hybrid block: ssm_ratio of channels -> Mamba-2 SSD over scans, rest -> DW kxk conv;
    1x1 fuse, LayerScale; then the same DW-FFN as UniGeo's _LinearGlobalBlock.  FP32 inside."""

    def __init__(
        self,
        dim: int,
        mlp_ratio: float = 1.5,
        ssm_ratio: float = 0.5,
        d_state: int = 16,
        headdim: int = 16,
        expand: float = 2.0,
        d_conv: int = 3,
        conv_kernel: int = 5,
        chunk: int = 64,
        layer_scale: float = 0.1,
    ) -> None:
        super().__init__()
        self.c_ssm = int(dim * ssm_ratio)
        self.c_conv = dim - self.c_ssm
        self.norm1 = nn.GroupNorm(1, dim)
        self.ssm = Mamba2Mixer2D(self.c_ssm, d_state=d_state, headdim=headdim, expand=expand, d_conv=d_conv, chunk=chunk)
        self.local = nn.Sequential(
            nn.Conv2d(self.c_conv, self.c_conv, conv_kernel, padding=conv_kernel // 2, groups=self.c_conv, bias=False),
            nn.SiLU(),
        )
        self.fuse = nn.Conv2d(dim, dim, 1, bias=False)
        self.gamma1 = nn.Parameter(torch.full((1, dim, 1, 1), float(layer_scale)))
        self.norm2 = nn.GroupNorm(1, dim)
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Conv2d(dim, hidden, 1, bias=False)
        self.dw = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False)
        self.act = nn.SiLU()
        self.fc2 = nn.Conv2d(hidden, dim, 1, bias=False)
        self.gamma2 = nn.Parameter(torch.full((1, dim, 1, 1), float(layer_scale)))

    def forward(self, x: torch.Tensor, scan: ScanCache, weights: torch.Tensor | None = None) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            xf = x.float()
            hn = self.norm1(xf)
            hs, hc = torch.split(hn, [self.c_ssm, self.c_conv], dim=1)
            wf = weights.float() if weights is not None else None
            mix = self.fuse(torch.cat([self.ssm(hs, scan, wf), self.local(hc)], dim=1))
            xf = xf + self.gamma1 * mix
            xf = xf + self.gamma2 * self.fc2(self.act(self.dw(self.fc1(self.norm2(xf)))))
            return xf.to(dtype=x.dtype)


class GatedCNNBlock(nn.Module):
    """MambaOut-style Gated CNN block (Yu & Wang 2024): fc1 -> (g, i, c); c -> DW kxk;
    fc2(act(g) * [i, c]); LayerScale residual.  No separate FFN (the block is mixer + MLP)."""

    def __init__(self, dim: int, expansion_ratio: float = 8 / 3, kernel_size: int = 7,
                 conv_ratio: float = 1.0, layer_scale: float = 0.1) -> None:
        super().__init__()
        hidden = int(expansion_ratio * dim)
        self.hidden = hidden
        self.conv_ch = int(conv_ratio * dim)
        self.norm = nn.GroupNorm(1, dim)
        self.fc1 = nn.Conv2d(dim, 2 * hidden, 1)
        self.conv = nn.Conv2d(self.conv_ch, self.conv_ch, kernel_size, padding=kernel_size // 2, groups=self.conv_ch)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(hidden, dim, 1)
        self.gamma = nn.Parameter(torch.full((1, dim, 1, 1), float(layer_scale)))

    def forward(self, x: torch.Tensor, scan: ScanCache | None = None, weights: torch.Tensor | None = None) -> torch.Tensor:
        g, i, c = torch.split(self.fc1(self.norm(x)), [self.hidden, self.hidden - self.conv_ch, self.conv_ch], dim=1)
        c = self.conv(c)
        return x + self.gamma * self.fc2(self.act(g) * torch.cat([i, c], dim=1))
