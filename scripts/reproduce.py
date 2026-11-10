#!/usr/bin/env python3
"""Verify and recompute the paper's archived numerical evidence, without training."""

from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def command(*args):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT), env.get("PYTHONPATH", "")])
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, env=env, check=True)


def check():
    manifest = json.loads((ROOT / "MANIFEST.json").read_text())
    for entry in manifest["files"]:
        p = ROOT / entry["path"]
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f'Artifact checksum mismatch: {entry["path"]}')
    design = json.loads((ROOT / "experiments.json").read_text())
    runs = read_csv(ROOT / "results/primary/runs.csv")
    expected = {
        (str(stage), c, o, str(s))
        for stage in range(1, 8)
        for c in design["corpora"]
        for o in design["orders"]
        for s in design["seeds"]
    }
    actual = {(r["stage"], r["corpus"], r["sequence"], r["seed"]) for r in runs}
    if len(runs) != 126 or actual != expected:
        raise ValueError("Primary 126-cell design mismatch")
    configs = json.loads((ROOT / "explore/manifest.json").read_text())
    if {e["id"] for e in configs["experiments"]} != set(design["supplementary_methods"]):
        raise ValueError("Supplementary configuration scope mismatch")
    for entry in configs["experiments"]:
        if hashlib.sha256((ROOT / entry["config"]).read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError("Configuration manifest hash mismatch: " + entry["config"])
    found = []
    for p in (ROOT / "results/supplementary/runs").glob("*/metrics.json"):
        m = json.loads(p.read_text())
        if m["status"] != "complete" or m["smoke"]:
            raise ValueError(f"Incomplete or smoke run: {p}")
        found.append((m["method"], m["corpus"], m["sequence"], m["seed"]))
    expected = {
        (m, c, o, s)
        for m in design["supplementary_methods"]
        for c in design["corpora"]
        for o in design["orders"]
        for s in design["seeds"]
    }
    if len(found) != 828 or set(found) != expected:
        raise ValueError("Supplementary 828-cell design mismatch")
    print(
        f'Verified {len(manifest["files"])} files, 126 primary cells, and 828 supplementary cells.',
        flush=True,
    )


def restore_published_families(path):
    """Recalculate original Holm adjustment from an anonymous family p-value ledger.

    Restricting distribution to reported configurations must not silently shrink
    the family used in the manuscript. This is for the archived cohort only.
    New training is aggregated independently by explore.collect.
    """
    rows = read_csv(path)
    ledger = json.loads((ROOT / "results/supplementary/multiplicity_families.json").read_text())[
        "families"
    ]
    reference = {
        tuple(r[k] for k in ("family", "before", "after", "corpus", "metric")): r
        for r in read_csv(ROOT / "results/supplementary/paired_summary.csv")
    }
    for r in rows:
        key = tuple(r[k] for k in ("family", "before", "after", "corpus", "metric"))
        ref = reference[key]
        family = ledger["|".join(r[k] for k in ("family", "corpus", "metric"))]
        for unit in ("cell", "seed", "order"):
            raw = unit + "_p_exact_sign_flip"
            if not math.isclose(float(r[raw]), float(ref[raw]), abs_tol=1e-12):
                raise ValueError("Archived paired p-value changed: " + str(key))
            p = float(r[raw])
            ps = family["units"][unit]
            adjusted = min(1.0, max((len(ps) - i) * v for i, v in enumerate(ps) if v <= p + 1e-15))
            r[unit + "_p_holm"] = adjusted
            if not math.isclose(adjusted, float(ref[unit + "_p_holm"]), abs_tol=1e-12):
                raise ValueError("Published Holm correction mismatch: " + str(key))
        r["planned_family_size"] = len(family["units"]["cell"])
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def primary(out):
    command(
        ROOT / "scripts/build_results.py",
        "--snapshots",
        ROOT / "results/primary",
        "--out",
        out / "primary",
    )
    command(
        "-m", "explore.analysis", "--results", ROOT / "results/primary", "--out", out / "primary"
    )
    assert_numeric_csv(
        out / "primary/paired_summary.csv",
        ROOT / "results/primary/paired_summary.csv",
        ("from_stage", "to_stage", "corpus", "metric"),
        ("cell_mean", "cell_ci_low", "cell_ci_high", "cell_p_holm"),
    )
    assert_numeric_csv(
        out / "primary/stage_summary.csv",
        ROOT / "results/primary/stage_summary.csv",
        ("stage", "corpus"),
        (
            "macro_f1_mean",
            "macro_f1_seed_sd",
            "forgetting_mean",
            "accuracy_mean",
            "favor_f1_mean",
            "against_f1_mean",
            "none_f1_mean",
        ),
    )


def supplementary(out):
    command(
        "-m",
        "explore.collect",
        "--runs",
        ROOT / "results/supplementary/runs",
        "--out",
        out / "supplementary",
    )
    restore_published_families(out / "supplementary/paired_summary.csv")
    assert_numeric_csv(
        out / "supplementary/method_summary.csv",
        ROOT / "results/supplementary/method_summary.csv",
        ("method", "corpus"),
        (
            "macro_f1_cell_mean",
            "macro_f1_cell_sd",
            "forgetting_cell_mean",
            "training_update_seconds_cell_mean",
            "accuracy_cell_mean",
            "favor_f1_cell_mean",
            "against_f1_cell_mean",
            "none_f1_cell_mean",
            "memory_payload_bytes_cell_mean",
            "peak_gpu_memory_allocated_gb_cell_mean",
        ),
    )


def assert_numeric_csv(actual, reference, keys, fields):
    a = {tuple(r[k] for k in keys): r for r in read_csv(actual)}
    b = {tuple(r[k] for k in keys): r for r in read_csv(reference)}
    if set(a) != set(b):
        raise ValueError("Recomputed row coverage mismatch: " + str(actual))
    for key in a:
        for field in fields:
            if not math.isclose(
                float(a[key][field]), float(b[key][field]), abs_tol=1e-9, rel_tol=1e-10
            ):
                raise ValueError(f"Recomputed result differs: {key} / {field}")
    print("Matched archived numerical results: " + actual.name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "step",
        choices=[
            "check",
            "primary-analysis",
            "supplementary-analysis",
            "diagnostics",
            "tables",
            "all",
        ],
    )
    parser.add_argument("--out", type=Path, default=ROOT / "reproduced")
    args = parser.parse_args()
    out = args.out.resolve()
    if args.step in ("check", "all"):
        check()
    if args.step in ("primary-analysis", "all"):
        primary(out)
    if args.step in ("supplementary-analysis", "all"):
        supplementary(out)
    if args.step in ("diagnostics", "all"):
        command(ROOT / "scripts/reproduce_diagnostics.py", "--out", out / "diagnostics")
    if args.step in ("tables", "all"):
        table_args = [ROOT / "scripts/reproduce_tables.py", "--out", out / "tables"]
        if args.step == "all":
            table_args.extend(["--analysis-root", out])
        command(*table_args)
    print("Completed: " + args.step, flush=True)


if __name__ == "__main__":
    main()
