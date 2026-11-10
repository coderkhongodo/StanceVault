from __future__ import annotations

import argparse
import logging
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers

from bird_stance.data.catalog import discover_tasks
from bird_stance.data.loaders import build_bundles
from bird_stance.models.factory import build_model, build_tokenizer
from bird_stance.training.common import write_json
from bird_stance.training.continual import ContinualStanceTrainer
from bird_stance.utils.config import (
    apply_overrides,
    dump_config,
    load_config,
    resolve_project_paths,
    validate_config,
)
from bird_stance.utils.reproducibility import resolve_device, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train StanceVault continual ablations")
    parser.add_argument("--config", required=True, help="YAML experiment configuration")
    parser.add_argument(
        "--set",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="Dotted configuration overrides",
    )
    return parser.parse_args()


def configure_logging(run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(run_dir / "run.log", encoding="utf-8"),
    ]
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[3]
    config = load_config(args.config)
    config = apply_overrides(config, args.set)
    config = resolve_project_paths(config, project_root)
    validate_config(config)
    seed_everything(int(config["seed"]), bool(config["run"].get("deterministic", True)))
    device = resolve_device(str(config["run"].get("device", "auto")))
    run_name = str(config["run"]["name"])
    run_id = f"{run_name}__{config['data']['corpus']}__{config['data']['sequence']}__seed{config['seed']}"
    run_dir = Path(config["run"]["output_root"]) / run_id
    if (run_dir / "metrics.json").exists() and not bool(config["run"].get("overwrite", False)):
        raise FileExistsError(
            f"Completed run already exists: {run_dir}. Set run.overwrite=true to replace outputs."
        )
    configure_logging(run_dir)
    logger = logging.getLogger(__name__)
    dump_config(config, run_dir / "resolved_config.yaml")
    write_json(
        run_dir / "environment.json",
        {
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        },
    )
    logger.info("run_dir=%s device=%s", run_dir, device)
    tasks = discover_tasks(
        config["data"]["root"], config["data"]["sequence"], config["data"]["corpus"]
    )
    tokenizer = build_tokenizer(config)
    bundles = build_bundles(tasks, tokenizer, config)
    model = build_model(config, num_tasks=len(tasks))
    trainer = ContinualStanceTrainer(model, bundles, config, device, run_dir)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    result = trainer.run()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_time = time.perf_counter() - started
    result["efficiency"] = {
        "training_wall_time_seconds": wall_time,
        "training_wall_time_minutes": wall_time / 60.0,
        "peak_gpu_memory_allocated_gb": (
            torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else None
        ),
        "peak_gpu_memory_reserved_gb": (
            torch.cuda.max_memory_reserved(device) / (1024**3) if device.type == "cuda" else None
        ),
    }
    write_json(run_dir / "metrics.json", result)
    logger.info("completed summary=%s", result["summary"])
    logger.info("efficiency=%s", result["efficiency"])


if __name__ == "__main__":
    main()
