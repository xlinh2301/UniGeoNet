"""Config-driven training and validation loop."""

from __future__ import annotations

import json
import math
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from core.config import ExperimentConfig
from core.seed import get_device, set_seed

from .metrics import BaseEvaluator, benchmark_model, evaluate_batch, upsert_results_csv


def build_optimizer(
    cfg: ExperimentConfig,
    model: nn.Module,
    loss_fn: nn.Module,
) -> torch.optim.Optimizer:
    """Create optimizer over trainable model and loss parameters (e.g. uncertainty log_vars)."""
    params = [
        p
        for p in list(model.parameters()) + list(loss_fn.parameters())
        if p.requires_grad
    ]
    if not params:
        raise ValueError("No trainable parameters found in model or loss")

    opt_type = cfg.train.optimizer.type
    opt_cls = getattr(torch.optim, opt_type, None)
    if opt_cls is None:
        raise ValueError(f"Unknown torch.optim optimizer '{opt_type}'")
    return opt_cls(params, **cfg.train.optimizer.params)


class Trainer:
    """Config-driven trainer with grad accumulation, LR warmup/milestones, best/last ckpts, and CSV logging."""

    def __init__(
        self,
        cfg: ExperimentConfig,
        model: nn.Module,
        loss_fn: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
        evaluators: dict[str, BaseEvaluator] | None = None,
        test_loader: DataLoader | None = None,
    ) -> None:
        self.cfg = cfg
        set_seed(cfg.seed, deterministic=cfg.deterministic)
        self.device = get_device(cfg.device)
        self.model = model.to(self.device)
        self.loss_fn = loss_fn.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.evaluators = evaluators or {}
        self.optimizer = build_optimizer(cfg, self.model, self.loss_fn)
        self.base_lrs = [float(pg["lr"]) for pg in self.optimizer.param_groups]
        self.opt_steps = 0

        use_amp = cfg.train.amp and self.device.type == "cuda"
        self.use_amp = use_amp
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        self.output_dir = Path(cfg.train.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.output_dir / "metrics.jsonl"
        self.best_score: float | None = None
        self.best_epoch: int | None = None
        self._sample_shape: tuple[int, int, int, int] | None = None
        self.ema_state: dict[str, torch.Tensor] | None = (
            {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            if cfg.train.ema_decay is not None
            else None
        )

    def _update_ema(self) -> None:
        if self.ema_state is None or self.cfg.train.ema_decay is None:
            return
        d = min(float(self.cfg.train.ema_decay), float(1 + self.opt_steps) / float(10 + self.opt_steps))
        with torch.no_grad():
            cur_sd = self.model.state_dict()
            for k, v_ema in self.ema_state.items():
                v_cur = cur_sd[k]
                if v_ema.is_floating_point():
                    v_ema.mul_(d).add_(v_cur.detach(), alpha=1.0 - d)
                else:
                    v_ema.copy_(v_cur)

    @contextmanager
    def _using_ema_weights(self) -> Iterator[None]:
        if self.ema_state is None:
            yield
            return
        backup = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        self.model.load_state_dict(self.ema_state, strict=True)
        try:
            yield
        finally:
            self.model.load_state_dict(backup, strict=True)

    def _apply_lr(self, epoch: int) -> float:
        sched = self.cfg.train.lr_scheduler
        if sched == "cosine":
            w_ep = self.cfg.train.warmup_epochs
            rho = self.cfg.train.min_lr_ratio
            if w_ep > 0 and epoch <= w_ep:
                scale = rho + (1.0 - rho) * (float(epoch) / float(w_ep))
            else:
                progress = float(epoch - w_ep) / float(max(1, self.cfg.train.epochs - w_ep))
                scale = rho + (1.0 - rho) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        elif sched == "poly":
            w_ep = self.cfg.train.warmup_epochs
            rho = max(0.1, self.cfg.train.min_lr_ratio)
            if w_ep > 0 and epoch <= w_ep:
                scale = rho + (1.0 - rho) * (float(epoch) / float(w_ep))
            else:
                progress = float(epoch - w_ep - 1) / float(max(1, self.cfg.train.epochs - w_ep))
                scale = max(1e-4, (max(0.0, 1.0 - progress)) ** self.cfg.train.poly_power)
        else:
            milestone_factor = self.cfg.train.lr_gamma ** sum(
                1 for m in self.cfg.train.lr_milestones if epoch > m
            )
            warmup_iters = self.cfg.train.warmup_iters
            if warmup_iters > 0 and self.opt_steps < warmup_iters:
                warmup_factor = float(self.opt_steps + 1) / float(warmup_iters)
            else:
                warmup_factor = 1.0
            scale = milestone_factor * warmup_factor
        for base_lr, pg in zip(self.base_lrs, self.optimizer.param_groups):
            pg["lr"] = base_lr * scale
        return float(self.optimizer.param_groups[0]["lr"])

    def _step_optimizer(self, epoch: int) -> float:
        lr_now = self._apply_lr(epoch)
        if self.cfg.train.grad_clip_norm is not None:
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(
                list(self.model.parameters()) + list(self.loss_fn.parameters()),
                self.cfg.train.grad_clip_norm,
            )
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        self.opt_steps += 1
        self._update_ema()
        return lr_now

    def train_one_epoch(self, epoch: int) -> dict[str, float]:
        self.model.train()
        self.loss_fn.train()
        if hasattr(self.loss_fn, "set_epoch"):
            self.loss_fn.set_epoch(epoch)
        if hasattr(getattr(self.train_loader, "batch_sampler", None), "set_epoch"):
            self.train_loader.batch_sampler.set_epoch(epoch)

        running_total = 0.0
        steps = 0
        accum = max(1, int(self.cfg.train.grad_accum_steps))
        max_steps = self.cfg.train.max_steps_per_epoch
        t0 = time.perf_counter()

        self.optimizer.zero_grad(set_to_none=True)
        pending_grads = False
        micro_count = 0
        lr_now = float(self.optimizer.param_groups[0]["lr"])

        for step, batch in enumerate(self.train_loader, start=1):
            batch = batch.to(self.device)
            if self._sample_shape is None:
                _, c, h, w = batch.images.shape
                self._sample_shape = (1, int(c), int(h), int(w))

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                preds = self.model(batch.images, targets=batch.targets)
                loss, loss_metrics = self.loss_fn(
                    preds, batch.targets, task_masks=batch.task_masks
                )

            if loss.requires_grad:
                self.scaler.scale(loss / float(accum)).backward()
                pending_grads = True
                micro_count += 1
                if micro_count >= accum:
                    lr_now = self._step_optimizer(epoch)
                    pending_grads = False
                    micro_count = 0

            loss_val = float(loss_metrics.get("loss/total", loss.detach().item()))
            running_total += loss_val
            steps += 1

            if step % self.cfg.train.log_interval == 0:
                print(
                    f"[{self.cfg.name}] ep={epoch}/{self.cfg.train.epochs} "
                    f"step={step} loss={loss_val:.4f} lr={lr_now:.6g}",
                    flush=True,
                )

            if max_steps is not None and step >= max_steps:
                break

        if pending_grads:
            lr_now = self._step_optimizer(epoch)

        return {
            "epoch": float(epoch),
            "train/loss_total": running_total / max(1, steps),
            "train/steps": float(steps),
            "train/lr": lr_now,
            "train/epoch_sec": time.perf_counter() - t0,
        }

    @torch.no_grad()
    def evaluate(self, loader: DataLoader | None, prefix: str = "val") -> dict[str, float]:
        if loader is None:
            return {}

        self.model.eval()
        self.loss_fn.eval()
        for evaluator in self.evaluators.values():
            evaluator.reset()

        eval_loss = 0.0
        steps = 0
        for batch in loader:
            batch = batch.to(self.device)
            if self._sample_shape is None:
                _, c, h, w = batch.images.shape
                self._sample_shape = (1, int(c), int(h), int(w))
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                preds = self.model(batch.images, targets=batch.targets)
                loss, _ = self.loss_fn(preds, batch.targets, task_masks=batch.task_masks)
            eval_loss += float(loss.item())
            steps += 1
            evaluate_batch(self.evaluators, preds, batch)

        results: dict[str, float] = {f"{prefix}/loss_total": eval_loss / max(1, steps)}
        for task_name, evaluator in self.evaluators.items():
            for k, v in evaluator.compute().items():
                results[f"{prefix}/{task_name}/{k}"] = v
        return results

    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        return self.evaluate(self.val_loader, prefix="val")

    @staticmethod
    def _atomic_save(payload: dict[str, Any], path: Path) -> None:
        tmp = path.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        tmp.replace(path)

    def _is_better(self, score: float) -> bool:
        if self.best_score is None:
            return True
        if self.cfg.train.best_mode == "max":
            return score > self.best_score
        return score < self.best_score

    def resume(self, last_path: str | Path) -> int:
        """Continue from a last.pt (model, loss_fn, optimizer, epoch); best score from best.pt."""
        last = torch.load(last_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(last["model"])
        if "loss_fn" in last:
            self.loss_fn.load_state_dict(last["loss_fn"])
        if "optimizer" in last:
            self.optimizer.load_state_dict(last["optimizer"])
        done = int(last["epoch"])
        self.start_epoch = done + 1
        self.opt_steps = done * len(self.train_loader) // max(1, self.cfg.train.grad_accum_steps)
        best_path = Path(last_path).with_name("best.pt")
        if best_path.is_file():
            best = torch.load(best_path, map_location="cpu", weights_only=False)
            val = (best.get("metrics") or {}).get(self.cfg.train.best_metric)
            if val is not None:
                self.best_score, self.best_epoch = float(val), int(best.get("epoch", done))
        return done

    def fit(self) -> dict[str, Any]:
        """Run epochs, retain only best.pt + last.pt, run locked test eval once, update CSV."""
        history: list[dict[str, float]] = []
        last_ckpt_path = self.output_dir / "last.pt"
        best_ckpt_path = self.output_dir / "best.pt"
        metric_name = self.cfg.train.best_metric

        for epoch in range(getattr(self, "start_epoch", 1), self.cfg.train.epochs + 1):
            record = self.train_one_epoch(epoch)
            with self._using_ema_weights():
                if self.val_loader is not None:
                    record.update(self.validate())
                # multi-task checkpoint score (TriLoop): mean of det AP50, drivable IoU and lane IoU when present
                parts = [record[k] for k in ("val/det/box_AP50", "val/drivable/iou", "val/lane/iou") if k in record]
                if len(parts) >= 2:
                    record["val/composite"] = float(sum(parts) / len(parts))
                history.append(record)
                with self.metrics_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record) + "\n")

                monitored = record.get(metric_name)
                fallback_name = metric_name
                if monitored is None:
                    fallback_name = "train/loss_total"
                    monitored = record.get(fallback_name)

                if monitored is not None and (
                    self.best_score is None
                    or (
                        float(monitored) > self.best_score
                        if (self.cfg.train.best_mode == "max" and fallback_name == metric_name)
                        else float(monitored) < self.best_score
                    )
                ):
                    self.best_score = float(monitored)
                    self.best_epoch = epoch
                    self._atomic_save(
                        {
                            "model": self.model.state_dict(),
                            "loss_fn": self.loss_fn.state_dict(),
                            "epoch": epoch,
                            "metrics": record,
                            "config": self.cfg.model_dump(),
                        },
                        best_ckpt_path,
                    )

            self._atomic_save(
                {
                    "model": self.model.state_dict(),
                    "loss_fn": self.loss_fn.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "epoch": epoch,
                    "metrics": record,
                    "config": self.cfg.model_dump(),
                },
                last_ckpt_path,
            )
            if self.cfg.train.save_every_epoch:
                self._atomic_save(
                    {
                        "model": self.model.state_dict(),
                        "epoch": epoch,
                        "metrics": record,
                    },
                    self.output_dir / f"epoch_{epoch:02d}.pt",
                )

        test_metrics: dict[str, float] = {}
        if self.test_loader is not None:
            if best_ckpt_path.is_file():
                state = torch.load(best_ckpt_path, map_location=self.device, weights_only=True)
                self.model.load_state_dict(state["model"])
            test_metrics = self.evaluate(self.test_loader, prefix="test")
            with self.metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"stage": "locked_test_best", **test_metrics}) + "\n")

        params_total = sum(p.numel() for p in self.model.parameters())
        bench: dict[str, float] = {}
        if self._sample_shape is not None and self.device.type == "cuda":
            bench = benchmark_model(
                self.model, input_shape=self._sample_shape, device=self.device, warmup=3, iters=10
            )

        summary: dict[str, Any] = {
            "name": self.cfg.name,
            "best_epoch": self.best_epoch,
            "best_metric_name": metric_name,
            "best_metric_value": self.best_score,
            "last_metrics": history[-1] if history else {},
            "test_metrics": test_metrics,
            "best_checkpoint": str(best_ckpt_path) if best_ckpt_path.is_file() else str(last_ckpt_path),
            "last_checkpoint": str(last_ckpt_path),
            "checkpoint": str(last_ckpt_path),
            "metrics_file": str(self.metrics_path),
        }

        if self.cfg.train.results_csv:
            row: dict[str, Any] = {
                "name": self.cfg.name,
                "dataset": self.cfg.tags.get("dataset", self.cfg.dataset.train.type),
                "split": "train+val+test" if self.test_loader is not None else "train+val",
                "status": "completed",
                "epochs": self.cfg.train.epochs,
                "best_epoch": self.best_epoch or self.cfg.train.epochs,
                "best_metric_name": metric_name,
                "best_metric_value": self.best_score if self.best_score is not None else "",
                "params_M": params_total / 1e6,
                "latency_ms": bench.get("latency_ms", ""),
                "fps": bench.get("fps", ""),
                "best_checkpoint": summary["best_checkpoint"],
                "last_checkpoint": summary["last_checkpoint"],
            }
            if history:
                for k, v in history[-1].items():
                    row[k] = v
            for k, v in test_metrics.items():
                row[k] = v
            csv_written = upsert_results_csv(self.cfg.train.results_csv, row)
            summary["results_csv"] = str(csv_written)

        return summary
