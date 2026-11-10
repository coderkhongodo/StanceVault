"""Run one isolated revision cell. Use ``python -m explore.train --help``."""
# ruff: noqa: E402
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

import torch
import transformers

from bird_stance.data.catalog import discover_tasks
from bird_stance.data.loaders import build_bundles
from bird_stance.models.factory import build_tokenizer
from bird_stance.training.common import write_json
from bird_stance.utils.config import apply_overrides, dump_config, load_config, resolve_project_paths
from bird_stance.utils.reproducibility import resolve_device, seed_everything
from explore.engine import RevisionModel, RevisionTrainer, validate_revision_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="One StanceVault reviewer-response training cell")
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    parser.add_argument("--allow-cpu", action="store_true", help="Explicitly permit full CPU training")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def config_fingerprint(config: dict[str, Any]) -> str:
    canonical = json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def method_config_fingerprint(config: dict[str, Any]) -> str:
    """Identify a recipe across its corpus/order/seed cells and host paths."""
    normalized = json.loads(json.dumps(config))
    normalized.pop("seed", None)
    for key in ("corpus", "sequence", "root"):
        normalized.get("data", {}).pop(key, None)
    for key in ("name", "output_root", "device", "overwrite"):
        normalized.get("run", {}).pop(key, None)
    return config_fingerprint(normalized)


def git_context() -> dict[str, Any]:
    def read(*args: str) -> str | None:
        try:
            process = subprocess.run(
                ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=False,
            )
            return process.stdout.strip() if process.returncode == 0 else None
        except OSError:
            return None
    return {"commit": read("rev-parse", "HEAD"), "status_short": read("status", "--short")}


def run_one(config: dict[str, Any], allow_cpu: bool = False) -> dict[str, Any]:
    validate_revision_config(config)
    config = resolve_project_paths(config, PROJECT_ROOT)
    if config["protocol"]["mode"] != "paper_target_aware":
        raise ValueError("Revision experiments require paper_target_aware protocol")
    output_root = Path(config["run"]["output_root"]).resolve()
    if not output_root.is_relative_to((PROJECT_ROOT / "explore").resolve()):
        raise ValueError("Supplemental training outputs must stay under explore/")
    name = str(config["run"]["name"])
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise ValueError("Experiment name must contain only letters, digits, dots, hyphens, underscores")
    seed_everything(int(config["seed"]), bool(config["run"].get("deterministic", True)))
    device = resolve_device(str(config["run"].get("device", "auto")))
    smoke = bool(config["explore"].get("smoke", False))
    if device.type == "cpu" and not smoke and not allow_cpu:
        raise RuntimeError("Full CPU training requires --allow-cpu; use the Vast CUDA environment")
    if config["explore"].get("max_tasks") is not None and not smoke:
        raise ValueError("explore.max_tasks truncation is allowed only for an explicit smoke run")
    if not smoke and (
        config["training"].get("max_train_batches") is not None
        or config["evaluation"].get("max_eval_batches") is not None
    ):
        raise ValueError("Batch truncation is allowed only for explicit smoke runs")
    run_id = f"{name}__{config['data']['corpus']}__{config['data']['sequence']}__seed{config['seed']}"
    run_dir = output_root / run_id
    fingerprint = config_fingerprint(config)
    method_fingerprint = method_config_fingerprint(config)
    if (run_dir / "metrics.json").exists() and not bool(config["run"].get("overwrite", False)):
        raise FileExistsError(f"Completed run already exists: {run_dir}")
    previous = run_dir / "provenance.json"
    if previous.exists() and not bool(config["run"].get("overwrite", False)):
        prior = json.loads(previous.read_text(encoding="utf-8"))
        if prior.get("config_sha256") != fingerprint:
            raise FileExistsError(f"Incomplete run has a different config: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(run_dir / "run.log", encoding="utf-8")], force=True,
    )
    dump_config(config, run_dir / "resolved_config.yaml")
    tasks = discover_tasks(config["data"]["root"], config["data"]["sequence"], config["data"]["corpus"])
    if smoke and config["explore"].get("max_tasks") is not None:
        count = int(config["explore"]["max_tasks"])
        if count < 1:
            raise ValueError("explore.max_tasks must be positive")
        tasks = tasks[:count]
    split_hashes = [{
        "task_index": task.task_index, "target": task.target,
        **{f"{split}_sha256": sha256(getattr(task, split)) for split in ("train", "dev", "test")},
    } for task in tasks]
    provenance = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": fingerprint, "method_config_sha256": method_fingerprint,
        "git": git_context(), "split_hashes": split_hashes,
        "source_hashes": {
            str(path.relative_to(PROJECT_ROOT)): sha256(path)
            for path in sorted(it for root in (PROJECT_ROOT / "src", PROJECT_ROOT / "explore")
                               for it in root.rglob("*.py") if "outputs" not in it.parts)
        },
        "hyperparameter_provenance": config["explore"].get("hyperparameter_provenance", {
            "status": "Paper-inherited values or reviewer-proposed controls; original tuning history unknown",
            "selection_split": "Only current-target dev checkpointing is implemented",
            "test_tuning": "No automatic test-based selection is performed by this runner",
        }),
    }
    write_json(run_dir / "provenance.json", provenance)
    environment = {
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "cuda_available": torch.cuda.is_available(), "cuda_version": torch.version.cuda,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "smoke": smoke,
    }
    write_json(run_dir / "environment.json", environment)
    logging.info("Building model for %s on %s", run_id, device)
    tokenizer = build_tokenizer(config)
    bundles = build_bundles(tasks, tokenizer, config)
    model = RevisionModel(config)
    trainer = RevisionTrainer(model, bundles, config, device, run_dir, tokenizer.mask_token_id)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    result = trainer.run()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall = time.perf_counter() - started
    result["status"] = "complete"
    result["smoke"] = smoke
    result["config_sha256"] = fingerprint
    result["method_config_sha256"] = method_fingerprint
    result["manifest_config_sha256"] = config["explore"].get("manifest_config_sha256")
    result["efficiency"] = {
        "training_wall_time_seconds": wall, "training_wall_time_minutes": wall / 60.0,
        "training_update_seconds": sum(row["training_update_seconds"] for row in trainer.task_resources),
        "includes": "Target training, checkpointing, dev/test evaluation and diagnostic inference",
        "excludes": "Tokenizer/model download and initial bundle/model construction",
        "peak_gpu_memory_allocated_gb": (
            torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else None
        ),
        "peak_gpu_memory_reserved_gb": (
            torch.cuda.max_memory_reserved(device) / 1024**3 if device.type == "cuda" else None
        ),
    }
    # Final metrics are committed only after diagnostics and accounting complete.
    write_json(run_dir / "metrics.final.tmp.json", result)
    (run_dir / "metrics.final.tmp.json").replace(run_dir / "metrics.json")
    logging.info("Completed %s: %s", run_id, result["summary"])
    return result


def main() -> None:
    args = parse_args()
    config = apply_overrides(load_config(args.config), args.set)
    run_one(config, args.allow_cpu)


if __name__ == "__main__":
    main()
