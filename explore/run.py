"""Plan or execute supplemental runs without overwriting completed results."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime, timezone

from explore.plan import CORPORA, HERE, ORDERS, ROOT, SEEDS


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", nargs="+", choices=["core", "sensitivity", "mechanism",
                        "compute", "robustness", "extended", "all"], default=["core"])
    parser.add_argument("--only", nargs="+", help="Explicit experiment IDs instead of tier selection")
    parser.add_argument("--corpora", nargs="+", choices=CORPORA, default=CORPORA)
    parser.add_argument("--orders", nargs="+", choices=ORDERS, default=ORDERS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    parser.add_argument("--execute", action="store_true", help="Default is plan only")
    parser.add_argument("--skip-completed", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--tag", default="", help="Suffix to isolate screening or override runs")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    return parser.parse_args()


def select_experiments(manifest: dict, tiers: list[str], only: list[str] | None) -> list[dict]:
    entries = manifest["experiments"]
    if only:
        missing = set(only) - {entry["id"] for entry in entries}
        if missing:
            raise ValueError(f"Unknown experiment IDs: {sorted(missing)}")
        return [entry for entry in entries if entry["id"] in only]
    return [entry for entry in entries if "all" in tiers or entry["tier"] in tiers]


def main():
    args = parse_args()
    if args.shards < 1 or not 0 <= args.shard_index < args.shards:
        raise SystemExit("Require 0 <= shard-index < shards and shards >= 1")
    if args.tag and not all(char.isalnum() or char in "_-" for char in args.tag):
        raise SystemExit("--tag accepts only letters, digits, underscores, hyphens")
    if args.set and not args.tag:
        raise SystemExit("Use --tag to isolate any --set overrides from confirmatory runs")
    protected = ("run.name=", "run.output_root=", "data.corpus=", "data.sequence=", "seed=",
                 "run.overwrite=")
    if any(item.startswith(protected) for item in args.set):
        raise SystemExit("Runner owns run identity, output root, overwrite flag and paired cell")
    manifest_path = HERE / "manifest.json"
    if not manifest_path.is_file():
        raise SystemExit("Generate configurations first: python -m explore.plan")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if args.execute:
        from explore.preflight import main as preflight
        preflight()
    selected = select_experiments(manifest, args.tier, args.only)
    jobs = []
    for entry in selected:
        config_path = ROOT / entry["config"]
        actual_hash = hashlib.sha256(config_path.read_bytes()).hexdigest()
        if actual_hash != entry["sha256"]:
            raise SystemExit(f"Config changed since manifest: {config_path}; regenerate plan")
        for corpus in dict.fromkeys(args.corpora):
            for order in dict.fromkeys(args.orders):
                for seed in dict.fromkeys(args.seeds):
                    name = "revision_" + entry["id"] + ("_" + args.tag if args.tag else "")
                    output_root = HERE / "outputs" / ("runs_" + args.tag if args.tag else "runs")
                    run_id = f"{name}__{corpus}__{order}__seed{seed}"
                    metrics = output_root / run_id / "metrics.json"
                    overrides = [f"data.corpus={corpus}", f"data.sequence={order}",
                                 f"seed={seed}", f"run.name={name}",
                                 "run.output_root=" + output_root.relative_to(ROOT).as_posix(),
                                 f"explore.manifest_config_sha256={actual_hash}",
                                 *args.set]
                    command = [sys.executable, "-m", "explore.train", "--config",
                               entry["config"], "--set", *overrides]
                    jobs.append(dict(experiment=entry["id"], tier=entry["tier"], corpus=corpus,
                                     order=order, seed=seed, command=command,
                                     metrics=metrics.relative_to(ROOT).as_posix(),
                                     config_sha256=actual_hash,
                                     complete=metrics.is_file()))
    jobs = [job for i, job in enumerate(jobs) if i % args.shards == args.shard_index]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    plan_dir = HERE / "outputs" / "plans"
    plan_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(created_at_utc=stamp, execute=args.execute,
                   manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                   args=vars(args), jobs=jobs)
    plan_path = plan_dir / f"plan_{stamp}.json"
    plan_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Planned {len(jobs)} runs; plan: {plan_path}")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    statuses = []
    for job in jobs:
        label = f"{job['experiment']} {job['corpus']}/{job['order']}/seed{job['seed']}"
        if args.skip_completed and job["complete"]:
            print(f"[skip] {label}")
            statuses.append(dict(run=label, state="skipped_existing"))
            continue
        print(("[run] " if args.execute else "[plan] ") + label)
        if not args.execute:
            print(shlex.join(job["command"]))
            continue
        result = subprocess.run(job["command"], cwd=ROOT, env=env, check=False)
        statuses.append(dict(run=label, returncode=result.returncode,
                             state="complete" if result.returncode == 0 else "failed"))
        payload["statuses"] = statuses
        plan_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        if result.returncode and not args.continue_on_error:
            raise SystemExit(result.returncode)
    if any(row.get("returncode", 0) for row in statuses):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
