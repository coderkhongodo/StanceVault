#!/usr/bin/env python3
"""Plan the seven-stage primary matrix; train only with --execute."""

from __future__ import annotations
import argparse
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGES = [
    "stage1_seqft.yaml",
    "stage2_target_fusion.yaml",
    "stage3_class_balance.yaml",
    "stage4_lora.yaml",
    "stage5_balanced_replay.yaml",
    "stage6_derpp.yaml",
    "stage7_contrastive_replay.yaml",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-completed", action="store_true")
    parser.add_argument("--stages", type=int, nargs="+", choices=range(1, 8), default=range(1, 8))
    parser.add_argument("--corpora", nargs="+", choices=["doc", "x"], default=["doc", "x"])
    parser.add_argument(
        "--orders", nargs="+", choices=["s1", "s2", "s3"], default=["s1", "s2", "s3"]
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[12, 13, 14])
    args = parser.parse_args()
    if args.execute and args.dry_run:
        parser.error("--execute and --dry-run cannot be combined")
    jobs = len(args.stages) * len(args.corpora) * len(args.orders) * len(args.seeds)
    print(f'{"Executing" if args.execute else "Planning"} {jobs} primary runs', flush=True)
    for stage in args.stages:
        command = [
            sys.executable,
            str(ROOT / "scripts/run_matrix.py"),
            "--config",
            "configs/stages/" + STAGES[stage - 1],
            "--corpora",
            *args.corpora,
            "--sequences",
            *args.orders,
            "--seeds",
            *(str(s) for s in args.seeds),
        ]
        if args.skip_completed:
            command.append("--skip-completed")
        if not args.execute:
            command.append("--dry-run")
        print(shlex.join(command), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
