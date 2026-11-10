from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from bird_stance.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a controlled experiment matrix")
    parser.add_argument("--config", required=True)
    parser.add_argument("--corpora", nargs="+", choices=["doc", "x"], default=["doc", "x"])
    parser.add_argument(
        "--sequences", nargs="+", choices=["s1", "s2", "s3"], default=["s1", "s2", "s3"]
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[12, 13, 14])
    parser.add_argument(
        "--skip-completed",
        action="store_true",
        help="Skip a run when its final metrics.json already exists",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without starting training",
    )
    parser.add_argument("--continue-on-error", action="store_true")
    return parser.parse_args()


def result_path(
    project_root: Path,
    config: dict,
    corpus: str,
    sequence: str,
    seed: int,
) -> Path:
    output_root = Path(config["run"]["output_root"])
    if not output_root.is_absolute():
        output_root = project_root / output_root
    run_id = f"{config['run']['name']}__{corpus}__{sequence}__seed{seed}"
    return output_root / run_id / "metrics.json"


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = project_root / config_path
    config = load_config(config_path)

    planned = len(args.corpora) * len(args.sequences) * len(args.seeds)
    completed = 0
    skipped = 0
    print(f"Planned runs: {planned}")
    for corpus in args.corpora:
        for sequence in args.sequences:
            for seed in args.seeds:
                metrics_path = result_path(project_root, config, corpus, sequence, seed)
                run_label = f"{config['run']['name']} {corpus}/{sequence}/seed{seed}"
                if args.skip_completed and metrics_path.is_file():
                    skipped += 1
                    print(f"[skip completed] {run_label}")
                    continue

                command = [
                    sys.executable,
                    "-m",
                    "bird_stance.cli.train",
                    "--config",
                    str(config_path),
                    "--set",
                    f"data.corpus={corpus}",
                    f"data.sequence={sequence}",
                    f"seed={seed}",
                ]
                print(f"[run] {run_label}")
                print(f"$ {shlex.join(command)}")
                if args.dry_run:
                    continue
                result = subprocess.run(command, cwd=project_root, check=False)
                if result.returncode == 0:
                    completed += 1
                elif not args.continue_on_error:
                    raise SystemExit(result.returncode)

    if args.dry_run:
        print(f"Dry run complete: {planned - skipped} command(s), {skipped} skipped")
    else:
        print(f"Matrix complete: {completed} run(s), {skipped} skipped")


if __name__ == "__main__":
    main()
