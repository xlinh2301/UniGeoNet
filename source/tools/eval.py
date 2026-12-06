"""Config-driven evaluation and profiling entrypoint."""

from __future__ import annotations

import argparse
import json

import torch

import datasets  # noqa: F401
import losses  # noqa: F401
import models  # noqa: F401
from core.config import load_config
from core.seed import get_device, set_seed
from datasets import build_dataloader
from engine import benchmark_model, build_evaluators, upsert_results_csv
from engine.metrics import evaluate_batch
from models import build_model
from models.paper_checkpoints import load_paper_checkpoint


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate and benchmark a configured model")
    parser.add_argument("--config", required=True, help="Path to YAML model config")
    parser.add_argument("--checkpoint", default=None, help="Optional checkpoint .pt path")
    parser.add_argument(
        "--paper-checkpoint",
        default=None,
        help="Optional official published checkpoint path (TwinLiteNet+/TriLiteNet/TwinMixing)",
    )
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--results-csv", default=None, help="Optional CSV path to record results")
    parser.add_argument("--dataset-label", default=None, help="Optional dataset name for CSV row")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--benchmark", action="store_true", help="Also run params/FPS benchmark")
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=800)
    return parser.parse_args(argv)


@torch.no_grad()
def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = load_config(args.config, overrides=args.overrides)
    set_seed(cfg.seed, deterministic=cfg.deterministic)
    device = get_device(cfg.device)

    model = build_model(cfg.model).to(device)
    if args.paper_checkpoint:
        load_paper_checkpoint(model, args.paper_checkpoint, strict=True)
    elif args.checkpoint:
        state = torch.load(args.checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
    model.eval()

    report: dict[str, object] = {"name": cfg.name, "device": str(device), "split": args.split}
    split_cfg = cfg.dataset.val if args.split == "val" else cfg.dataset.test
    flat_metrics: dict[str, float] = {}
    if split_cfg is not None:
        expected_tasks = tuple(cfg.model.heads.keys())
        loader = build_dataloader(
            cfg.dataset,
            split=args.split,
            expected_tasks=expected_tasks,
            batch_size_override=cfg.eval.batch_size,
            seed=cfg.seed,
        )
        evaluators = build_evaluators(cfg.eval)
        use_amp = bool(cfg.train.amp and device.type == "cuda")
        for batch in loader:
            batch = batch.to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(batch.images, targets=batch.targets)
            evaluate_batch(evaluators, outputs, batch)
        metrics_by_task = {task: ev.compute() for task, ev in evaluators.items()}
        report["metrics"] = metrics_by_task
        for task, task_vals in metrics_by_task.items():
            for k, v in task_vals.items():
                flat_metrics[f"{args.split}/{task}/{k}"] = v

    if args.benchmark:
        bench = benchmark_model(
            model, input_shape=(1, 3, args.height, args.width), device=device
        )
        report["benchmark"] = bench
    else:
        bench = {}

    if args.results_csv:
        row: dict[str, object] = {
            "name": cfg.name,
            "dataset": args.dataset_label or cfg.tags.get("dataset", split_cfg.type if split_cfg else ""),
            "split": args.split,
            "status": "evaluated",
            "params_M": sum(p.numel() for p in model.parameters()) / 1e6,
            "latency_ms": bench.get("latency_ms", ""),
            "fps": bench.get("fps", ""),
            "best_checkpoint": args.paper_checkpoint or args.checkpoint or "",
            **flat_metrics,
        }
        csv_p = upsert_results_csv(args.results_csv, row)
        report["results_csv"] = str(csv_p)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
