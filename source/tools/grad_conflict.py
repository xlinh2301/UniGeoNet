"""Measure raw per-task gradient conflict on shared parameters, using CPU only."""

from __future__ import annotations

import os
import sys

# Set these before importing torch or any project modules.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

import argparse
import itertools
import json
import math
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from core.config import load_config
from datasets import build_dataloader
from losses import build_loss, slice_valid_predictions, slice_valid_targets
from models import build_model


REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = REPO_ROOT / "runs/unigeonet/grad_conflict"
DEFAULT_CKPT = str(REPO_ROOT / "runs/unigeonet/best.pt")


def parameter_groups(model):
    """Return disjoint module groups and an overlapping overall shared group."""
    modules = {f"backbone.{name}": child for name, child in model.backbone.named_children()}
    if isinstance(model.neck, (torch.nn.ModuleList, torch.nn.Sequential)):
        modules.update({f"neck.{name}": child for name, child in model.neck.named_children()})
    elif model.neck is not None:
        modules["neck"] = model.neck
    params = list(model.backbone.parameters())
    if model.neck is not None:
        params += list(model.neck.parameters())
    params = list({id(p): p for p in params if p.requires_grad}.values())
    if not params:
        raise RuntimeError("No trainable shared parameters")
    indices = {id(p): i for i, p in enumerate(params)}
    groups = {
        name: [indices[id(p)] for p in module.parameters() if id(p) in indices]
        for name, module in modules.items()
    }
    groups = {name: idx for name, idx in groups.items() if idx}
    groups["shared"] = list(range(len(params)))
    return params, groups


def summarize(values, cosine=False):
    result = {
        "n": len(values),
        "mean": statistics.fmean(values) if values else None,
        "std": statistics.pstdev(values) if values else None,
    }
    if cosine:
        result["negative_fraction"] = sum(x < 0 for x in values) / len(values) if values else None
    return result


def markdown(report):
    tasks = report["tasks"]
    pairs = list(report["groups"]["shared"]["cosine"])
    lines = [
        f"# Gradient conflict: {report['tag'] or 'unigeonet'}",
        "",
        f"Checkpoint: `{report['checkpoint']}`",
        "",
        f"CPU; {report['n_batches']} batches; batch size 4; workers 2; seed {report['seed']}. "
        "Raw task losses; BatchNorm in eval mode. Std is population std.",
        "Cosine cells: mean ± std (negative fraction). Norm cells: mean ± std. "
        "Undefined cosines (zero gradient norm) are excluded; JSON records counts and each batch.",
        "",
        "| Group | " + " | ".join([f"cos {p}" for p in pairs] + [f"norm {t}" for t in tasks]) + " |",
        "| --- | " + " | ".join(["---"] * (len(pairs) + len(tasks))) + " |",
    ]
    for name, group in report["groups"].items():
        cells = []
        for pair in pairs:
            item = group["cosine"][pair]
            cells.append(
                f"{item['mean']:.4f} ± {item['std']:.4f} ({item['negative_fraction']:.1%})"
                if item["n"] else "N/A"
            )
        for task in tasks:
            item = group["norm"][task]
            cells.append(f"{item['mean']:.4g} ± {item['std']:.4g}" if item["n"] else "N/A")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/hyp_e1_stageB_v2_nobox.yaml")
    parser.add_argument("--ckpt", default=DEFAULT_CKPT)
    parser.add_argument("--n-batches", type=int, default=16)
    parser.add_argument("--tag", default="")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.n_batches < 1 or args.threads < 1:
        parser.error("--n-batches and --threads must be positive")
    if args.tag and any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in args.tag):
        parser.error("--tag must contain only letters, numbers, underscores, or hyphens")
    torch.set_num_threads(args.threads)
    torch.set_default_device("cpu")
    cfg = load_config(args.config, overrides=[
        "device=cpu", "dataset.batch_size=4", "dataset.num_workers=2", "dataset.pin_memory=false",
    ])
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    # Seed CPU directly, avoiding torch.manual_seed's CUDA seed hook.
    torch.random.default_generator.manual_seed(cfg.seed)
    model = build_model(cfg.model).to("cpu")
    raw = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    state = raw["model"]
    own = model.state_dict()
    matched = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    if not matched:
        raise RuntimeError(f"No shape-matched checkpoint tensors: {args.ckpt}")
    incompatible = model.load_state_dict(matched, strict=False)
    load_info = {
        "matched": len(matched), "model_tensors": len(own),
        "missing_keys": incompatible.missing_keys,
        "skipped_checkpoint_keys": [k for k in state if k not in matched],
    }
    del raw, state, own, matched
    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()
    loss_fn = build_loss(cfg.loss).to("cpu").train()
    tasks = list(loss_fn.task_losses)
    pairs = list(itertools.combinations(tasks, 2))
    params, groups = parameter_groups(model)
    loader = build_dataloader(cfg.dataset, split="train", expected_tasks=tuple(cfg.model.heads),
                              seed=cfg.seed, max_steps=args.n_batches)
    bsampler = loader.batch_sampler
    counts_info = getattr(bsampler, "counts", None)
    print(f"CPU only; loaded {load_info['matched']}/{load_info['model_tensors']} tensors; "
          f"groups={list(groups)}; tasks={tasks}; sampler={bsampler.__class__.__name__}", flush=True)
    batches = []
    started = time.monotonic()
    for batch_index, batch in enumerate(loader):
        predictions = model(batch.images.to("cpu"), targets=batch.targets)
        task_loss = {}
        valid_counts = {}
        for task in tasks:
            preds_t, targets_t = predictions[task], batch.targets[task]
            mask = batch.task_masks.get(task)
            valid_counts[task] = int(mask.sum()) if mask is not None else len(batch.images)
            if mask is not None:
                valid_idx = mask.to(device="cpu", dtype=torch.bool).nonzero(as_tuple=True)[0]
                if not valid_idx.numel():
                    continue
                if valid_idx.numel() < mask.numel():
                    preds_t = slice_valid_predictions(preds_t, valid_idx)
                    targets_t = slice_valid_targets(targets_t, valid_idx)
            value, _ = loss_fn.task_losses[task](preds_t, targets_t)
            if not torch.isfinite(value):
                raise RuntimeError(f"Nonfinite loss for {task}, batch {batch_index}")
            task_loss[task] = value
        gradients = {}
        for index, (task, value) in enumerate(task_loss.items()):
            gradients[task] = torch.autograd.grad(
                value, params, retain_graph=index < len(task_loss) - 1, allow_unused=True,
            ) if value.requires_grad else (None,) * len(params)
        record = {"batch": batch_index, "valid_samples": valid_counts,
                  "loss": {t: float(v.detach()) for t, v in task_loss.items()}, "groups": {}}
        for name, indices in groups.items():
            norms = {}
            for task, grad in gradients.items():
                squared = sum(float((grad[i] * grad[i]).sum(dtype=torch.float64))
                              for i in indices if grad[i] is not None)
                norms[task] = math.sqrt(squared)
                if not math.isfinite(norms[task]):
                    raise RuntimeError(f"Nonfinite gradient for {task}/{name}, batch {batch_index}")
            cosines = {}
            for a, b in pairs:
                key = f"{a}/{b}"
                if a not in norms or b not in norms or norms[a] == 0 or norms[b] == 0:
                    cosines[key] = None
                    continue
                dot = sum(float((gradients[a][i] * gradients[b][i]).sum(dtype=torch.float64))
                          for i in indices if gradients[a][i] is not None and gradients[b][i] is not None)
                cosines[key] = max(-1.0, min(1.0, dot / (norms[a] * norms[b])))
            record["groups"][name] = {"norm": norms, "cosine": cosines}
        batches.append(record)
        loss_fn.set_step(loss_fn.step + 1)
        del predictions, task_loss, gradients, value, preds_t, targets_t
        print(f"Batch {batch_index + 1}/{args.n_batches}: valid={valid_counts}; "
              f"elapsed={time.monotonic() - started:.1f}s", flush=True)
        if len(batches) >= args.n_batches:
            break
    if len(batches) != args.n_batches:
        raise RuntimeError(f"Expected {args.n_batches} batches, got {len(batches)}")
    summary = {}
    for name, indices in groups.items():
        summary[name] = {"parameter_count": sum(params[i].numel() for i in indices)}
        for metric, keys in (("norm", tasks), ("cosine", [f"{a}/{b}" for a, b in pairs])):
            summary[name][metric] = {
                key: summarize([b["groups"][name][metric][key] for b in batches
                                if b["groups"][name][metric].get(key) is not None], metric == "cosine")
                for key in keys
            }
    report = {"checkpoint": args.ckpt, "config": args.config, "tag": args.tag,
              "device": "cpu", "seed": cfg.seed, "n_batches": len(batches),
              "batch_size": 4, "num_workers": 2, "threads": args.threads,
              "sampler": {"type": type(loader.batch_sampler).__name__, "counts": counts_info},
              "loss_weighting": "raw task losses; no composer task/uncertainty weighting",
              "std_definition": "population", "checkpoint_load": load_info,
              "tasks": tasks, "groups": summary, "batches": batches,
              "elapsed_seconds": time.monotonic() - started}
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    json_path = OUTPUT_DIR / f"grad_conflict{suffix}.json"
    md_path = OUTPUT_DIR / f"grad_conflict{suffix}.md"
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    table = markdown(report)
    md_path.write_text(table)
    print(f"\nWrote {json_path}\nWrote {md_path}\n\n{table}", flush=True)


if __name__ == "__main__":
    main()
