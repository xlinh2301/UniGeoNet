"""SubLane head: stride-s centre heatmap + continuous sub-pixel offset + direction, width-at-decode.

Training targets come from continuous BDD polylines (``datasets/sublane_targets.py``), so the
offset branch learns real sub-pixel positions (unlike ``CenterlineOffsetLaneHead`` whose offset
targets are integer distances to the nearest pixel of a rasterised mask).

Decode (all on GPU, no sequential polyline linking):
  1. peak cells: heat >= thr and >= both neighbours along the lane normal (from direction);
  2. sub-pixel centre = cell centre + offset;
  3. render each centre as a short segment along its tangent with width ``w`` at full input res.
One trained model therefore serves any evaluation width (2px, 8px, ...).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.registry import HEADS
from core.types import FeaturePyramid
from models.layers import ConvBatchnormPReLU, UpConvBlock

from .base import BaseTaskHead


def _sample(map_: torch.Tensor, xy_cells: torch.Tensor) -> torch.Tensor:
    """Bilinear sample (B, C, h, w) at continuous cell coords (B, h, w, 2) [x, y] -> (B, C, h, w)."""
    h, w = map_.shape[-2:]
    gx = xy_cells[..., 0] / w * 2.0 - 1.0
    gy = xy_cells[..., 1] / h * 2.0 - 1.0
    grid = torch.stack([gx, gy], dim=-1)
    return F.grid_sample(map_, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


@torch.no_grad()
def sublane_peaks(
    heat: torch.Tensor,
    offset: torch.Tensor,
    direction: torch.Tensor | None,
    stride: int,
    thr: float = 0.3,
    nms: str = "normal",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (batch_idx (N,), centres_px (N, 2) xy in input px, tangents (N, 2), scores (N,))."""
    b, _, h, w = heat.shape
    dev = heat.device
    heat = heat.float()
    ys, xs = torch.meshgrid(
        torch.arange(h, device=dev, dtype=torch.float32) + 0.5,
        torch.arange(w, device=dev, dtype=torch.float32) + 0.5,
        indexing="ij",
    )
    if direction is not None:
        ang = 0.5 * torch.atan2(direction[:, 1].float(), direction[:, 0].float())  # (B, h, w)
    else:
        ang = torch.full((b, h, w), math.pi / 2, device=dev)
    tx, ty = torch.cos(ang), torch.sin(ang)

    keep = heat[:, 0] >= thr
    if nms == "normal":
        nx, ny = -ty, tx
        base = torch.stack([xs.expand(b, h, w), ys.expand(b, h, w)], dim=-1)
        nvec = torch.stack([nx, ny], dim=-1)
        p_plus = _sample(heat, base + nvec)[:, 0]
        p_minus = _sample(heat, base - nvec)[:, 0]
        keep &= (heat[:, 0] >= p_plus) & (heat[:, 0] >= p_minus)
    elif nms == "max3":
        keep &= heat[:, 0] >= F.max_pool2d(heat, 3, 1, 1)[:, 0]
    # nms == "none": plain threshold

    bi, ii, jj = keep.nonzero(as_tuple=True)
    cx = (jj.float() + 0.5 + offset[bi, 0, ii, jj].float()) * stride
    cy = (ii.float() + 0.5 + offset[bi, 1, ii, jj].float()) * stride
    centres = torch.stack([cx, cy], dim=1)
    tangents = torch.stack([tx[bi, ii, jj], ty[bi, ii, jj]], dim=1)
    return bi, centres, tangents, heat[bi, 0, ii, jj]


@torch.no_grad()
def render_segments(
    batch_idx: torch.Tensor,
    centres: torch.Tensor,
    tangents: torch.Tensor,
    out_shape: tuple[int, int, int],
    width: float,
    seg_len: float,
) -> torch.Tensor:
    """Rasterise short segments (centre +- tangent*seg_len/2) with thickness ``width`` -> (B,1,H,W) bool.

    A pixel (centre at +0.5) is on if its distance to the segment is <= width / 2.
    """
    b, H, W = out_shape
    out = torch.zeros((b, H * W), dtype=torch.bool, device=centres.device)
    if centres.numel() == 0:
        return out.view(b, 1, H, W)
    r = width / 2.0 + seg_len / 2.0
    k = int(math.ceil(r)) + 1
    d = torch.arange(-k, k + 1, device=centres.device, dtype=torch.float32)
    dy, dx = torch.meshgrid(d, d, indexing="ij")
    px = (centres[:, 0].floor()[:, None] + dx.reshape(1, -1))  # (N, K)
    py = (centres[:, 1].floor()[:, None] + dy.reshape(1, -1))
    a = centres - tangents * (seg_len / 2.0)
    bvec = tangents * seg_len
    rel_x = px + 0.5 - a[:, 0:1]
    rel_y = py + 0.5 - a[:, 1:2]
    denom = (bvec * bvec).sum(1, keepdim=True).clamp_min(1e-6)
    t = ((rel_x * bvec[:, 0:1] + rel_y * bvec[:, 1:2]) / denom).clamp(0.0, 1.0)
    ex = rel_x - t * bvec[:, 0:1]
    ey = rel_y - t * bvec[:, 1:2]
    on = (ex * ex + ey * ey) <= (width / 2.0) ** 2
    on &= (px >= 0) & (px < W) & (py >= 0) & (py < H)
    n_idx, k_idx = on.nonzero(as_tuple=True)
    flat = py[n_idx, k_idx].long() * W + px[n_idx, k_idx].long()
    out[batch_idx[n_idx], flat] = True
    return out.view(b, 1, H, W)


def decode_sublane(
    heat: torch.Tensor,
    offset: torch.Tensor,
    direction: torch.Tensor | None,
    stride: int,
    image_size: tuple[int, int],
    widths: Sequence[float],
    thr: float = 0.3,
    nms: str = "normal",
    seg_len: float | None = None,
    render_shift: Sequence[float] = (0.25, 0.25),
) -> dict[float, torch.Tensor]:
    bi, c, t, _ = sublane_peaks(heat, offset, direction, stride, thr=thr, nms=nms)
    # Calibrated label-raster shift (input px): BDD GT masks are drawn with cv2 thickness=2 at
    # 1280x720 then nearest-downsampled, which places them ~+0.25px (x, y) from the geometric
    # curve at 640x360 (measured by tools/sublane_s0_oracle.py). Applied at render time only.
    if len(render_shift) == 2 and c.numel():
        c = c + torch.tensor([float(render_shift[0]), float(render_shift[1])], device=c.device)
    sl = float(seg_len) if seg_len is not None else 1.5 * stride
    return {
        float(wd): render_segments(bi, c, t, (heat.shape[0], *image_size), float(wd), sl)
        for wd in widths
    }


def _mask_to_logits(mask: torch.Tensor) -> torch.Tensor:
    return mask.float() * 20.0 - 10.0


@HEADS.register("UniGeoHead")
@HEADS.register("SubLaneHead")
class SubLaneHead(BaseTaskHead):
    """s8 -> s4 -> s2 decoder with skips; outputs heat(1) + offset(2) + direction(2) at ``stride``."""

    def __init__(
        self,
        task_name: str,
        in_channels: dict[str, int],
        in_strides: dict[str, int],
        in_stage: str = "s8_seg",
        skip_s4: str = "feat_s4",
        skip_s2: str = "feat_s2",
        stage_channels: tuple[int, int] = (32, 16),
        stride: int = 2,
        use_direction: bool = True,
        max_offset_cells: float = 2.5,
        decode_widths: Sequence[float] = (1.0, 4.0),
        decode_thr: float = 0.3,
        decode_nms: str = "normal",
        decode_seg_len: float | None = None,
        decode_render_shift: Sequence[float] = (0.25, 0.25),
    ) -> None:
        if stride not in (2, 4):
            raise ValueError("SubLaneHead supports stride 2 or 4")
        stages = (in_stage, skip_s4) + ((skip_s2,) if stride == 2 else ())
        super().__init__(task_name, in_channels, in_strides, in_stages=stages)
        self.in_stage, self.skip_s4, self.skip_s2 = in_stage, skip_s4, skip_s2
        self.stride = int(stride)
        self.use_direction = bool(use_direction)
        self.max_offset = float(max_offset_cells)
        self.decode_widths = tuple(float(w) for w in decode_widths)
        self.decode_thr = float(decode_thr)
        self.decode_nms = decode_nms
        self.decode_seg_len = decode_seg_len
        self.decode_render_shift = tuple(float(v) for v in decode_render_shift)

        c1, c2 = stage_channels
        self.up1 = UpConvBlock(in_channels[in_stage], c1, skip_ch=in_channels[skip_s4])
        c_out = c1
        if self.stride == 2:
            self.up2 = UpConvBlock(c1, c2, skip_ch=in_channels[skip_s2])
            c_out = c2
        self.refine = ConvBatchnormPReLU(c_out, c_out, 3)
        self.heat_head = nn.Conv2d(c_out, 1, 1)
        self.offset_head = nn.Conv2d(c_out, 2, 1)
        self.dir_head = nn.Conv2d(c_out, 2, 1) if self.use_direction else None
        nn.init.constant_(self.heat_head.bias, -2.19)  # CenterNet prior p=0.1
        nn.init.zeros_(self.offset_head.weight)
        nn.init.zeros_(self.offset_head.bias)

    def forward(
        self,
        features: FeaturePyramid,
        image_size: tuple[int, int],
        targets: Any = None,
        aux_inputs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        x = self.up1(features[self.in_stage], features[self.skip_s4])
        if self.stride == 2:
            x = self.up2(x, features[self.skip_s2])
        x = self.refine(x)
        exp_hw = (image_size[0] // self.stride, image_size[1] // self.stride)
        if x.shape[-2:] != exp_hw:
            x = F.interpolate(x, size=exp_hw, mode="bilinear", align_corners=False)
        heat_logits = self.heat_head(x)
        offset = torch.tanh(self.offset_head(x)) * self.max_offset
        direction = torch.tanh(self.dir_head(x)) if self.dir_head is not None else None
        out: dict[str, Any] = {"heat_logits": heat_logits, "offset": offset, "direction": direction}
        if not self.training:
            masks = decode_sublane(
                torch.sigmoid(heat_logits), offset, direction, self.stride, image_size,
                self.decode_widths, thr=self.decode_thr, nms=self.decode_nms,
                seg_len=self.decode_seg_len, render_shift=self.decode_render_shift,
            )
            ws = self.decode_widths
            out["logits"] = _mask_to_logits(masks[ws[0]])
            for wd in ws[1:]:
                out[f"logits_w{wd:g}"] = _mask_to_logits(masks[wd])
        return out
