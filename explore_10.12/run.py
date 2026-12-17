"""Plan or execute explore_10.12 runs (default: plan only).

Examples (repository root):

    python explore_10.12/run.py --phase P1 --priority must            # list commands
    python explore_10.12/run.py --phase P1 --priority must --execute --skip-completed
    python explore_10.12/run.py --only anchor_current_amp --corpora x --orders s1 --seeds 12 --execute
    python explore_10.12/run.py --phase P1 --execute --shards 2 --shard-index 0   # GPU 0
    python explore_10.12/run.py --reviewer R1.4 --estimate

Jobs are ordered so that every corpus/order/seed cell of an experiment finishes
before the next experiment (paired contrasts become available early).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sv1012.paths import HERE, MANIFEST, ROOT  # noqa: E402

PRIORITY = {"must": 0, "should": 1, "optional": 2}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase", nargs="+", choices=["P1", "P2", "P3"])
    parser.add_argument("--priority", nargs="+", choices=list(PRIORITY))
    parser.add_argument("--reviewer", nargs="+", help="e.g. R1.4 R3.6 (prefix match)")
    parser.add_argument("--only", nargs="+", help="Explicit experiment ids")
    parser.add_argument("--corpora", nargs="+")
    parser.add_argument("--orders", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    parser.add_argument("--tag", default="", help="Required with --set; isolates override runs")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--skip-completed", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--keep-final-checkpoint", action="store_true")
    parser.add_argument("--estimate", action="store_true", help="Print GPU-hour estimate and exit")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    return parser.parse_args()


def load_run_manifest() -> dict:
    # A code-only checkout carries the launch grid for completed runs.
    source = MANIFEST if MANIFEST.is_file() else HERE / "run_manifest.json"
    return json.loads(source.read_text(encoding="utf-8"))


def select(manifest: dict, args: argparse.Namespace) -> list[dict]:
    entries = manifest["experiments"]
    if args.only:
        unknown = set(args.only) - {entry["id"] for entry in entries}
        if unknown:
            raise SystemExit(f"Unknown experiment ids: {sorted(unknown)}")
        return [entry for entry in entries if entry["id"] in args.only]
    chosen = []
    for entry in entries:
        if args.phase and entry["phase"] not in args.phase:
            continue
        if args.priority and entry["priority"] not in args.priority:
            continue
        if args.reviewer and not any(code.startswith(prefix) for code in entry["reviewers"]
                                     for prefix in args.reviewer):
            continue
        chosen.append(entry)
    return sorted(chosen, key=lambda entry: (entry["phase"], PRIORITY[entry["priority"]]))


def main() -> None:
    args = parse_args()
    if args.shards < 1 or not 0 <= args.shard_index < args.shards:
        raise SystemExit("Require 0 <= shard-index < shards")
    if args.set and not args.tag:
        raise SystemExit("Use --tag with --set so override runs never mix with planned runs")
    if args.tag and not all(char.isalnum() or char in "_-" for char in args.tag):
        raise SystemExit("--tag accepts letters, digits, '_' and '-'")
    protected = ("run.name=", "run.output_root=", "data.corpus=", "data.sequence=", "seed=", "run.overwrite=")
    if any(item.startswith(protected) for item in args.set):
        raise SystemExit("The runner owns run identity, output root, overwrite and the paired cell")
    manifest = load_run_manifest()
    selected = select(manifest, args)
    if args.estimate:
        hours = sum(entry["est_gpu_hours_rtx4090"] for entry in selected)
        runs = sum(entry["n_runs"] for entry in selected)
        print(f"{len(selected)} experiments, {runs} runs, ~{hours:.1f} GPU-hours on one RTX 4090")
        for entry in selected:
            print(f"  {entry['id']:<32} {entry['phase']} {entry['priority']:<8} {entry['n_runs']:>3} runs "
                  f"~{entry['est_gpu_hours_rtx4090']:>5.1f} h  {', '.join(entry['reviewers'])}")
        return
    jobs = []
    for entry in selected:
        config = ROOT / entry["config"]
        digest = hashlib.sha256(config.read_bytes()).hexdigest()
        if digest != entry["sha256"]:
            raise SystemExit(f"{config} does not match the launch manifest")
        cells = entry["cells"]
        for corpus in args.corpora or cells["corpora"]:
            if corpus not in cells["corpora"]:
                continue
            for order in args.orders or cells["orders"]:
                if order not in cells["orders"]:
                    continue
                for seed in args.seeds or cells["seeds"]:
                    name = "v1012_" + entry["id"] + ("_" + args.tag if args.tag else "")
                    output_root = HERE / "outputs" / ("runs_" + args.tag if args.tag else "runs")
                    run_id = f"{name}__{corpus}__{order}__seed{seed}"
                    overrides = [f"data.corpus={corpus}", f"data.sequence={order}", f"seed={seed}",
                                 f"run.name={name}",
                                 "run.output_root=" + output_root.relative_to(ROOT).as_posix(),
                                 f"explore.manifest_config_sha256={digest}", *args.set]
                    command = [sys.executable, str(HERE / "train.py"), "--config", entry["config"],
                               "--set", *overrides]
                    if args.keep_final_checkpoint:
                        command.append("--keep-final-checkpoint")
                    jobs.append(dict(experiment=entry["id"], corpus=corpus, order=order, seed=seed,
                                     command=command,
                                     complete=(output_root / run_id / "metrics.json").is_file()))
    jobs = [job for index, job in enumerate(jobs) if index % args.shards == args.shard_index]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    plan_dir = HERE / "outputs" / "plans"
    plan_dir.mkdir(parents=True, exist_ok=True)
    plan_path = plan_dir / f"plan_{stamp}_shard{args.shard_index}.json"
    payload = dict(created_at_utc=stamp, execute=args.execute, args=vars(args), jobs=jobs)
    plan_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Planned {len(jobs)} runs ({sum(job['complete'] for job in jobs)} already complete); {plan_path}")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT), env.get("PYTHONPATH", "")])
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    statuses = []
    for job in jobs:
        label = f"{job['experiment']} {job['corpus']}/{job['order']}/seed{job['seed']}"
        if args.skip_completed and job["complete"]:
            print(f"[skip] {label}")
            continue
        print(("[run] " if args.execute else "[plan] ") + label)
        if not args.execute:
            print("  " + shlex.join(job["command"]))
            continue
        result = subprocess.run(job["command"], cwd=ROOT, env=env, check=False)
        statuses.append(dict(run=label, returncode=result.returncode))
        payload["statuses"] = statuses
        plan_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        if result.returncode and not args.continue_on_error:
            raise SystemExit(result.returncode)
    if any(status["returncode"] for status in statuses):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
