"""UniGeoLaneLoss: SubLaneLoss + ego-only negative down-weighting + cosine instance embedding loss."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from core.registry import LOSSES

from .base import BaseTaskLoss
from .sublane_loss import SubLaneLoss, _crop


@LOSSES.register("UniGeoLaneLoss")
class UniGeoLaneLoss(BaseTaskLoss):
    """Combines SubLaneLoss with pull-push cosine embedding loss and ego-dataset neg weighting."""

    def __init__(
        self,
        heat_weight: float = 1.0,
        offset_weight: float = 1.0,
        dir_weight: float = 0.5,
        embed_weight: float = 0.25,
        ego_neg_weight: float = 1.0,
        pull_margin: float = 0.85,
        push_margin: float = 0.3,
        stride: int = 2,
        crop_tb: tuple[int, int] | None = (12, 12),
    ) -> None:
        super().__init__()
        self.sublane = SubLaneLoss(
            heat_weight=heat_weight,
            offset_weight=offset_weight,
            dir_weight=dir_weight,
            stride=stride,
            crop_tb=crop_tb,
        )
        self.heat_weight = float(heat_weight)
        self.offset_weight = float(offset_weight)
        self.dir_weight = float(dir_weight)
        self.embed_weight = float(embed_weight)
        self.ego_neg_weight = float(ego_neg_weight)
        self.pull_margin = float(pull_margin)
        self.push_margin = float(push_margin)
        ct = tuple(crop_tb) if crop_tb else (0, 0)
        self.crop_cells = (int(ct[0]) // int(stride), int(ct[1]) // int(stride))

    def _embed_loss(self, embed: torch.Tensor, inst_map: torch.Tensor) -> torch.Tensor:
        embed_c = _crop(embed.float(), self.crop_cells)
        inst_c = _crop(inst_map, self.crop_cells)
        bsz = embed_c.shape[0]
        losses = []
        for b in range(bsz):
            e_b = embed_c[b].permute(1, 2, 0)
            id_b = inst_c[b, 0] if inst_c.ndim == 4 else inst_c[b]
            unique_ids = torch.unique(id_b)
            unique_ids = unique_ids[unique_ids > 0]
            if unique_ids.numel() == 0:
                continue
            means = []
            pull_terms = []
            for uid in unique_ids:
                mask = id_b == uid
                pts = e_b[mask]
                mu = F.normalize(pts.mean(dim=0), dim=0, eps=1e-6)
                means.append(mu)
                sim = (pts * mu.unsqueeze(0)).sum(dim=-1)
                pull_terms.append(F.relu(self.pull_margin - sim).mean())
            l_pull = torch.stack(pull_terms).mean()
            if len(means) > 1:
                m_stack = torch.stack(means, dim=0)
                sim_mat = m_stack @ m_stack.t()
                eye = torch.eye(len(means), device=sim_mat.device, dtype=torch.bool)
                l_push = F.relu(sim_mat[~eye] - self.push_margin).mean()
            else:
                l_push = l_pull * 0.0
            losses.append(l_pull + l_push)
        if not losses:
            return embed.sum() * 0.0
        return torch.stack(losses).mean()

    def _sublane_weighted(self, preds: dict[str, Any], targets: dict[str, Any]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        inst = targets.get("instance_map")
        if self.ego_neg_weight >= 0.999 or inst is None:
            return self.sublane(preds, targets)

        with torch.amp.autocast("cuda", enabled=False):
            c = self.crop_cells
            logit = _crop(preds["heat_logits"].float(), c)
            gt = _crop(targets["heat"].float(), c)
            p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
            pos = gt.eq(1.0).float()
            neg = 1.0 - pos
            # Per-sample negative weight: ego_neg_weight for ego-only (instance_map > 0), 1.0 for BDD100K
            inst_d = inst.to(logit.device)
            is_ego = (inst_d.reshape(inst_d.shape[0], -1) > 0).any(dim=1).float().view(-1, 1, 1, 1)
            neg_w = 1.0 - is_ego * (1.0 - self.ego_neg_weight)

            log_p = F.logsigmoid(logit)
            log_1p = F.logsigmoid(-logit)
            pos_loss = -(log_p * (1 - p) ** self.sublane.alpha * pos).sum()
            neg_loss = -(log_1p * p ** self.sublane.alpha * (1 - gt) ** self.sublane.beta * neg * neg_w).sum()
            n_pos = pos.sum().clamp_min(1.0)
            l_heat = (pos_loss + neg_loss) / n_pos

            m = _crop(targets["reg_mask"].float(), c)
            n_reg = m.sum().clamp_min(1.0)
            off = _crop(preds["offset"].float(), c)
            l_off = (F.smooth_l1_loss(off, _crop(targets["offset"].float(), c), beta=0.1, reduction="none") * m).sum() / (2 * n_reg)
            if preds.get("direction") is not None and self.dir_weight > 0:
                dr = _crop(preds["direction"].float(), c)
                l_dir = ((dr - _crop(targets["direction"].float(), c)).abs() * m).sum() / (2 * n_reg)
            else:
                l_dir = off.sum() * 0.0
            total = self.heat_weight * l_heat + self.offset_weight * l_off + self.dir_weight * l_dir
        return total, {"heat": l_heat.detach(), "offset": l_off.detach(), "dir": l_dir.detach()}

    def forward(self, preds: dict[str, Any], targets: Any) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        total, details = self._sublane_weighted(preds, targets)
        if (
            self.embed_weight > 0
            and preds.get("embed") is not None
            and isinstance(targets, dict)
            and targets.get("instance_map") is not None
        ):
            with torch.amp.autocast("cuda", enabled=False):
                l_emb = self._embed_loss(preds["embed"], targets["instance_map"].to(preds["embed"].device))
            total = total + self.embed_weight * l_emb
            details["embed"] = l_emb.detach()
        return total, details
