"""Config-driven training entrypoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import datasets  # noqa: F401 - register built-in datasets
import losses  # noqa: F401 - register built-in losses
import models  # noqa: F401 - register built-in backbones/necks/heads
from core.config import load_config
from datasets import build_dataloader
from engine import Trainer, build_evaluators
from losses import build_loss
from models import build_model
from models.paper_checkpoints import load_paper_checkpoint


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a configured model")
    parser.add_argument("--config", required=True, help="Path to YAML model config")
    parser.add_argument(
        "--init-from",
        default=None,
        help="Optional warm-start checkpoint (.pt) loading shape-matched tensors (strict=False)",
    )
    parser.add_argument("--resume", default=None, help="Continue training from an output_dir last.pt")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="Dotlist overrides, e.g. --set train.epochs=5 --set device=cpu",
    )
    return parser.parse_args(argv)


def _load_partial_weights(model: torch.nn.Module, ckpt_path: str | Path) -> tuple[int, int]:
    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"Init checkpoint not found: {p}")
    raw = torch.load(p, map_location="cpu", weights_only=True)
    sd = raw.get("model", raw) if isinstance(raw, dict) else raw
    own = model.state_dict()
    matched = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    for dst_h in ("heads.lane.heat_all_head.", "heads.lane.heat_ego_head."):
        for suf in ("weight", "bias"):
            dk, sk = f"{dst_h}{suf}", f"heads.lane.heat_head.{suf}"
            if dk in own and dk not in matched and sk in sd and own[dk].shape == sd[sk].shape:
                matched[dk] = sd[sk]
    if not matched:
        raise RuntimeError(f"0 matching tensors in init checkpoint {p}")
    model.load_state_dict(matched, strict=False)
    return len(matched), len(own)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = load_config(args.config, overrides=args.overrides)
    expected_tasks = tuple(cfg.model.heads.keys())

    model = build_model(cfg.model)
    init_from = args.init_from or cfg.train.init_from
    if init_from:
        n_match, n_own = _load_partial_weights(model, init_from)
        print(f"[train] Warm-started {n_match}/{n_own} tensors from {init_from}", flush=True)
    paper_ckpt = cfg.train.init_paper_checkpoint
    if paper_ckpt:
        n_match, n_own = load_paper_checkpoint(model, paper_ckpt, family="trilitenet", strict=False)
        print(f"[train] Paper-checkpoint initialized {n_match}/{n_own} tensors from {paper_ckpt}", flush=True)
    loss_fn = build_loss(cfg.loss)
    train_loader = build_dataloader(cfg.dataset, split="train", expected_tasks=expected_tasks,
                                    seed=cfg.seed, max_steps=cfg.train.max_steps_per_epoch)
    val_loader = (
        build_dataloader(
            cfg.dataset,
            split="val",
            expected_tasks=expected_tasks,
            batch_size_override=cfg.eval.batch_size,
        )
        if cfg.dataset.val is not None
        else None
    )
    test_loader = (
        build_dataloader(
            cfg.dataset,
            split="test",
            expected_tasks=expected_tasks,
            batch_size_override=cfg.eval.batch_size,
        )
        if cfg.dataset.test is not None
        else None
    )
    evaluators = build_evaluators(cfg.eval)

    trainer = Trainer(
        cfg=cfg,
        model=model,
        loss_fn=loss_fn,
        train_loader=train_loader,
        val_loader=val_loader,
        evaluators=evaluators,
        test_loader=test_loader,
    )
    if args.resume:
        done = trainer.resume(args.resume)
        print(f"[train] Resumed from {args.resume} after epoch {done}", flush=True)
    summary = trainer.fit()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
