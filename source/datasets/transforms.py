"""Shared image/box/mask preprocessing and letterbox padding for detection & instance seg."""

from __future__ import annotations

import random
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F


def resize_and_pad_sample(
    image_rgb: np.ndarray,
    boxes: np.ndarray,
    masks: np.ndarray | None,
    target_size: tuple[int, int] = (480, 800),
    mean: Sequence[float] = (123.675, 116.28, 103.53),
    std: Sequence[float] = (58.395, 57.12, 57.375),
    bgr_order: bool = True,
    flip_prob: float = 0.0,
    rng: random.Random | None = None,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray | None, dict[str, object]]:
    """Keep-aspect resize + bottom-right pad to ``target_size`` (divisible by 32).

    Returns ``(image_tensor, scaled_boxes, scaled_masks, meta)``.
    """
    ori_h, ori_w = image_rgb.shape[:2]
    dst_h, dst_w = int(target_size[0]), int(target_size[1])
    scale = min(dst_h / max(1, ori_h), dst_w / max(1, ori_w))
    new_h = max(1, int(round(ori_h * scale)))
    new_w = max(1, int(round(ori_w * scale)))

    # Convert RGB -> tensor (1, 3, H, W) and resize via PyTorch bilinear/nearest.
    img_t = torch.from_numpy(np.array(image_rgb, copy=True)).permute(2, 0, 1).unsqueeze(0).float()
    if (new_h, new_w) != (ori_h, ori_w):
        img_t = F.interpolate(img_t, size=(new_h, new_w), mode="bilinear", align_corners=False)

    boxes_out = boxes.astype(np.float32, copy=True)
    if len(boxes_out) > 0:
        boxes_out[:, [0, 2]] *= new_w / float(ori_w)
        boxes_out[:, [1, 3]] *= new_h / float(ori_h)

    masks_t: torch.Tensor | None = None
    if masks is not None and len(masks) > 0:
        m = torch.from_numpy(np.ascontiguousarray(masks)).unsqueeze(1).float()
        if (new_h, new_w) != (ori_h, ori_w):
            m = F.interpolate(m, size=(new_h, new_w), mode="nearest")
        masks_t = m.squeeze(1)

    flipped = False
    if flip_prob > 0.0 and (rng.random() if rng else random.random()) < flip_prob:
        flipped = True
        img_t = torch.flip(img_t, dims=[3])
        if len(boxes_out) > 0:
            x1 = new_w - boxes_out[:, 2]
            x2 = new_w - boxes_out[:, 0]
            boxes_out[:, 0] = x1
            boxes_out[:, 2] = x2
        if masks_t is not None:
            masks_t = torch.flip(masks_t, dims=[2])

    # Pad bottom/right with 114.0 (YOLOF/UniPercepNet convention) BEFORE normalization.
    pad_h = dst_h - new_h
    pad_w = dst_w - new_w
    if pad_h > 0 or pad_w > 0:
        img_t = F.pad(img_t, (0, pad_w, 0, pad_h), value=114.0)
        if masks_t is not None:
            masks_t = F.pad(masks_t, (0, pad_w, 0, pad_h), value=0.0)

    if bgr_order:
        img_t = img_t[:, [2, 1, 0], :, :]
        mean_vals = [mean[2], mean[1], mean[0]]
        std_vals = [std[2], std[1], std[0]]
    else:
        mean_vals = list(mean)
        std_vals = list(std)

    mean_t = torch.tensor(mean_vals, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(std_vals, dtype=torch.float32).view(1, 3, 1, 1)
    img_t = ((img_t - mean_t) / std_t).squeeze(0)

    masks_np = masks_t.to(torch.uint8).numpy() if masks_t is not None else masks
    meta = {
        "ori_shape": (ori_h, ori_w),
        "img_shape": (new_h, new_w),
        "pad_shape": (dst_h, dst_w),
        "scale_xy": (new_w / float(ori_w), new_h / float(ori_h)),
        "flipped": flipped,
    }
    return img_t, boxes_out, masks_np, meta
