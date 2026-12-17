"""Train one explore_10.12 cell.

    python explore_10.12/train.py --config explore_10.12/configs/rr_stancevault.yaml \
        --set data.corpus=x data.sequence=s1 seed=12

Custom orders (``rNN``, ``mx2d``, ``md2x``) are resolved from ``data.orders_file``.
Outputs go to ``explore_10.12/outputs/`` only; a completed cell is never
overwritten unless ``run.overwrite=true``.
"""
# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import logging
import platform
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sv1012.paths import HERE, ROOT, bootstrap

bootstrap()

import torch
import transformers

from bird_stance.data.catalog import TaskFiles, discover_tasks
from bird_stance.data.loaders import build_bundles
from bird_stance.models.factory import build_tokenizer
from bird_stance.training.common import write_json
from bird_stance.utils.config import apply_overrides, dump_config, load_config, resolve_project_paths
from bird_stance.utils.reproducibility import resolve_device, seed_everything
from explore.train import config_fingerprint, git_context, method_config_fingerprint, sha256
from sv1012 import orders as order_tools
from sv1012.engine import Model1012, Trainer1012, validate_1012

BENCHMARK = {"s1", "s2", "s3"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    parser.add_argument("--allow-cpu", action="store_true", help="Permit full CPU training")
    parser.add_argument("--keep-final-checkpoint", action="store_true",
                        help="Keep the last target checkpoint (~0.4 GB for full-update models)")
    return parser.parse_args()


def resolve_tasks(config: dict[str, Any]) -> list[TaskFiles]:
    data = config["data"]
    if data["sequence"] in BENCHMARK:
        return discover_tasks(data["root"], data["sequence"], data["corpus"])
    orders_file = data.get("orders_file")
    if not orders_file:
        raise ValueError(f"Custom sequence {data['sequence']} requires data.orders_file")
    path = Path(orders_file)
    path = path if path.is_absolute() else ROOT / path
    tasks = order_tools.resolve(Path(data["root"]), path, data["sequence"], data["corpus"])
    return [TaskFiles(task_index=task["task_index"], slot=task["slot"], target=task["target"],
                      train=Path(task["train"]), dev=Path(task["dev"]), test=Path(task["test"]))
            for task in tasks]


def run_one(config: dict[str, Any], allow_cpu: bool = False, keep_checkpoint: bool = False) -> dict[str, Any]:
    validate_1012(config)
    config = resolve_project_paths(config, ROOT)
    if config["protocol"]["mode"] != "paper_target_aware":
        raise ValueError("Revision experiments require the paper_target_aware protocol")
    output_root = Path(config["run"]["output_root"]).resolve()
    if not output_root.is_relative_to(HERE.resolve()):
        raise ValueError("explore_10.12 outputs must stay under explore_10.12/")
    name = str(config["run"]["name"])
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise ValueError("Experiment name must contain only letters, digits, dots, hyphens, underscores")
    seed_everything(int(config["seed"]), bool(config["run"].get("deterministic", True)))
    device = resolve_device(str(config["run"].get("device", "auto")))
    smoke = bool(config["explore"].get("smoke", False))
    if device.type == "cpu" and not smoke and not allow_cpu:
        raise RuntimeError("Full CPU training requires --allow-cpu")
    if not smoke and (config["explore"].get("max_tasks") is not None
                      or config["training"].get("max_train_batches") is not None
                      or config["evaluation"].get("max_eval_batches") is not None):
        raise ValueError("Truncation is allowed only for explicit smoke runs")
    run_id = f"{name}__{config['data']['corpus']}__{config['data']['sequence']}__seed{config['seed']}"
    run_dir = output_root / run_id
    fingerprint = config_fingerprint(config)
    if (run_dir / "metrics.json").exists() and not bool(config["run"].get("overwrite", False)):
        raise FileExistsError(f"Completed run already exists: {run_dir}")
    previous = run_dir / "provenance.json"
    if previous.exists() and not bool(config["run"].get("overwrite", False)):
        prior = json.loads(previous.read_text(encoding="utf-8"))
        if prior.get("config_sha256") != fingerprint:
            raise FileExistsError(f"Incomplete run has a different config: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(run_dir / "run.log", encoding="utf-8")], force=True)
    dump_config(config, run_dir / "resolved_config.yaml")
    tasks = resolve_tasks(config)
    if smoke and config["explore"].get("max_tasks") is not None:
        tasks = tasks[:int(config["explore"]["max_tasks"])]
    split_hashes = [{"task_index": task.task_index, "slot": task.slot, "target": task.target,
                     **{f"{split}_sha256": sha256(getattr(task, split)) for split in ("train", "dev", "test")}}
                    for task in tasks]
    sources = sorted(path for folder in (ROOT / "src", ROOT / "explore", HERE / "sv1012")
                     for path in folder.rglob("*.py") if "outputs" not in path.parts)
    write_json(run_dir / "provenance.json", {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": fingerprint, "method_config_sha256": method_config_fingerprint(config),
        "git": git_context(), "split_hashes": split_hashes,
        "source_hashes": {path.relative_to(ROOT).as_posix(): sha256(path) for path in sources},
        "selection_policy": "Checkpoints: current-target dev Macro-F1; operating points: dev only.",
    })
    write_json(run_dir / "environment.json", {
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "cuda_available": torch.cuda.is_available(), "cuda_version": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "smoke": smoke,
    })
    logging.info("Building model for %s on %s", run_id, device)
    tokenizer = build_tokenizer(config)
    bundles = build_bundles(tasks, tokenizer, config)
    model = Model1012(config)
    trainer = Trainer1012(model, bundles, config, device, run_dir, tokenizer.mask_token_id)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    result = trainer.run()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall = time.perf_counter() - started
    result.update(status="complete", smoke=smoke, config_sha256=fingerprint,
                  method_config_sha256=method_config_fingerprint(config),
                  manifest_config_sha256=config["explore"].get("manifest_config_sha256"),
                  base_method=config["explore"].get("base_method"),
                  efficiency={
                      "training_wall_time_seconds": wall, "training_wall_time_minutes": wall / 60.0,
                      "training_update_seconds": sum(row["training_update_seconds"] for row in trainer.task_resources),
                      "dev_seen_evaluation_seconds": sum(snapshot.get("seconds", 0.0)
                                                         for snapshot in trainer.dev_snapshots.values()),
                      "includes": "Training, checkpointing, dev/test evaluation, probes and diagnostics",
                      "excludes": "Tokenizer/model download and initial bundle/model construction",
                      "peak_gpu_memory_allocated_gb": (torch.cuda.max_memory_allocated(device) / 1024**3
                                                       if device.type == "cuda" else None),
                      "peak_gpu_memory_reserved_gb": (torch.cuda.max_memory_reserved(device) / 1024**3
                                                      if device.type == "cuda" else None),
                  })
    write_json(run_dir / "metrics.final.tmp.json", result)
    (run_dir / "metrics.final.tmp.json").replace(run_dir / "metrics.json")
    if not keep_checkpoint and (run_dir / "checkpoints").is_dir():
        shutil.rmtree(run_dir / "checkpoints")  # sizes are already recorded in result["storage"]
    logging.info("Completed %s: F1=%.2f", run_id, result["summary"]["final_pooled_macro_f1_pct"])
    return result


def main() -> None:
    args = parse_args()
    config = apply_overrides(load_config(args.config), args.set)
    run_one(config, args.allow_cpu, args.keep_final_checkpoint)


if __name__ == "__main__":
    main()
