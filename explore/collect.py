"""Collect NEW revision runs, keeping them separate from primary snapshots.

Default input: explore/outputs/runs only. Tagged screening directories require
explicit --runs arguments; marked smoke runs are always excluded. No training
is performed. Missing runs stay pending and never acquire invented metrics.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from explore.analysis import exact_sign_flip, holm_adjust, paired_stats, reconstruct_continual

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "explore"
METRICS = ("macro_f1", "forgetting", "bwt", "accuracy", "favor_f1", "against_f1", "none_f1")
RESOURCE_METRICS = ("training_minutes", "training_update_seconds", "memory_payload_bytes",
                    "retained_state_payload_bytes", "regularizer_state_payload_bytes",
                    "prototype_payload_bytes", "memory_size", "peak_gpu_memory_allocated_gb")
CURVE_FIELDS = ("samples_per_task", "batch_ratio", "distillation_weight", "classification_weight",
                "temperature", "selection", "logit_source", "train_fraction", "learning_rate",
                "max_epochs", "current_repeat")
KEY = ("method", "corpus", "sequence", "seed")


def contrasts() -> list[dict[str, str]]:
    """Prespecified method contrasts; each delta is after minus before.

    Comparisons between different backbones/recipes or reservoir/quota regimes
    are model comparisons, not claims of a one-factor intervention.
    """
    result = []

    def add(family: str, before: str, after: str, interpretation: str) -> None:
        result.append(dict(family=family, before=before, after=after,
                           interpretation=interpretation))

    for before, after, text in (
        ("seqft", "seqft_er_balanced", "Plain ER on the same SeqFT model"),
        ("seqft_er_balanced", "seqft_contrastive_replay", "Text SupCon variant, not canonical image SCR"),
        ("seqft_er_balanced", "stancevault", "Whole-model comparison; bundled representation changes"),
        ("derpp_reservoir", "stancevault", "Final-storage matched; reservoir may fill earlier"),
        ("seqft_contrastive_replay", "stancevault", "Whole-model comparison; bundled recipe changes"),
    ):
        add("replay_baselines", before, after, text)
    for before, after in (
        ("fullft_nomemory", "fullft_er"), ("fullft_er", "fullft_anchor"),
        ("fullft_anchor", "fullft_supcon"), ("lora_nomemory", "lora_er"),
        ("lora_er", "lora_anchor"), ("lora_anchor", "stancevault"),
    ):
        add("matched_component_paths", before, after, "Matched cumulative component transition")
    for before, after in (("seqft", "stancevault"), ("fusion_nomemory", "stancevault"),
                          ("fullft_nomemory", "stancevault")):
        add("headline_references", before, after, "Fixed no-memory reference, chosen before new results")
    for before, after, text in (
        ("seqft", "ewc_seqft", "Online empirical-Fisher EWC on the same SeqFT model"),
        ("ewc_seqft", "stancevault", "Whole-model comparison; different retained-state types"),
        ("seqft_contrastive_replay", "contrastive_ncm", "Nearest-class-mean versus linear test inference"),
        ("contrastive_ncm", "stancevault", "Whole-model comparison; text NCM is not canonical SCR"),
    ):
        add("extended_baselines", before, after, text)
    for before, after in (("fullft_er", "lora_er"), ("fullft_anchor", "lora_anchor"),
                          ("fullft_supcon", "stancevault")):
        add("fullft_vs_lora", before, after, "LoRA plus its learning-rate recipe; not isolated LoRA effect")
    for before, after in (("lora_nomemory", "lora_anchor_only"),
                          ("lora_anchor_only", "lora_anchor"),
                          ("lora_er", "lora_supcon_no_anchor"),
                          ("lora_supcon_no_anchor", "stancevault")):
        add("factorial", before, after, "CE/KD or SupCon control with the other factors held fixed")
    for budget in (16, 32, 128, 256):
        add("budget", "stancevault", f"budget_{budget}", f"B={budget} minus B=64")
    for variant in ("ratio_0p25", "ratio_0p5", "random_selection"):
        add("replay_policy", "stancevault", variant, "Replay exposure or selection sensitivity")
    for variant in ("kd_0p1", "kd_0p25", "kd_1p0", "kd_2p0", "anchor_kl_t2",
                    "anchor_kl_t4", "anchor_current"):
        add("anchoring_mechanism", "lora_anchor", variant, "Alternative minus historical MSE reference")
    for variant in ("er_ce_1p5", "er_label_smoothing"):
        add("anchoring_mechanism", "lora_er", variant, "Hard-label/soft-label control without history")
        add("anchoring_mechanism", variant, "lora_anchor", "Historical MSE versus alternative replay supervision")
    for before, after, text in (
        ("seqft_checkpoint_random", "seqft_trajectory_quota", "Historical writing time with architecture and quota fixed"),
        ("seqft_trajectory_quota", "derpp_reservoir", "Reservoir versus quota: admission, intermediate occupancy and replay-draw policy differ"),
        ("lora_anchor", "lora_trajectory_quota", "Writing time with the fusion-LoRA balanced-quota model fixed"),
    ):
        add("writing_time_and_admission", before, after, text)
    for before, after in (("fullft_nomemory", "lora_lr_2e5"),
                          ("fullft_lr_1e4", "lora_nomemory"),
                          ("fullft_nomemory", "fullft_lr_1e4"),
                          ("lora_lr_2e5", "lora_nomemory")):
        add("learning_rate_factorial", before, after, "Vary LoRA or LR while holding the other fixed")
    for variant in ("seqft_epochs22", "seqft_current_repeat"):
        add("compute", "seqft", variant, "Extra current-data training; measure actual compute")
        add("compute", variant, "stancevault", "Compute-control reference; not exact wall-time matching")
    for fraction in ("0p1", "0p25"):
        for before, after in (("seqft", "fullft_er"), ("seqft", "stancevault"),
                              ("fullft_er", "stancevault")):
            add("limited_data", f"fewshot_{fraction}_{before}", f"fewshot_{fraction}_{after}",
                "Same nested training fraction; original dev/test retained")
    return result


def dump_csv(path: Path, rows: list[dict[str, Any]], fields: tuple[str, ...] = ()) -> None:
    names = list(dict.fromkeys([*fields, *(key for row in rows for key in row)]))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def percent(record: dict[str, Any], key: str, required: bool = True) -> float | None:
    raw = record.get(key + "_pct")
    if raw is None and record.get(key) is not None:
        raw = float(record[key]) * 100
    if raw is None:
        if required:
            raise ValueError(f"Required metric missing: {key}")
        return None
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite {key}")
    return value


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def numerical(value: Any) -> float | None:
    if value is None:
        return None
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("Resource metrics must be finite or null")
    return parsed


def flatten_run(path: Path, result: dict[str, Any], entry: dict[str, Any]) -> dict[str, Any]:
    provenance = read_json(path.parent / "provenance.json")
    environment = read_json(path.parent / "environment.json")
    config_path = path.parent / "resolved_config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    summary = result["summary"]
    memory, efficiency = result.get("memory", {}), result.get("efficiency", {})
    row = {"method": result["method"], "corpus": result["corpus"],
           "sequence": result["sequence"], "seed": int(result["seed"]), "tier": entry["tier"],
           "source_metrics": str(path.resolve()),
           "metrics_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
           "config_sha256": result.get("config_sha256", provenance.get("config_sha256")),
           "method_config_sha256": result.get("method_config_sha256", provenance.get("method_config_sha256")),
           "gpu": environment.get("gpu"), "device": environment.get("device"),
           "source_cohort": "new_revision", "macro_f1": percent(summary, "final_pooled_macro_f1"),
           "accuracy": percent(summary, "final_pooled_accuracy"),
           "forgetting": percent(summary, "average_forgetting"),
           "bwt": percent(summary, "backward_transfer"),
           "mean_target_macro_f1": percent(summary, "final_mean_target_macro_f1"),
           "memory_size": numerical(memory.get("size")),
           "memory_payload_bytes": numerical(memory.get("payload_bytes")),
           "regularizer_state_payload_bytes": numerical(result.get("ewc", {}).get("cpu_state_payload_bytes", 0)),
           "prototype_payload_bytes": numerical(result.get("ncm", {}).get("payload_bytes", 0)),
           "training_minutes": numerical(efficiency.get("training_wall_time_minutes")),
           "training_update_seconds": numerical(efficiency.get("training_update_seconds")),
           "peak_gpu_memory_allocated_gb": numerical(efficiency.get("peak_gpu_memory_allocated_gb"))}
    if row["training_minutes"] is None and efficiency.get("training_wall_time_seconds") is not None:
        row["training_minutes"] = numerical(efficiency["training_wall_time_seconds"]) / 60
    row["retained_state_payload_bytes"] = (
        row["memory_payload_bytes"] + row["regularizer_state_payload_bytes"] + row["prototype_payload_bytes"]
        if all(row[key] is not None for key in
               ("memory_payload_bytes", "regularizer_state_payload_bytes", "prototype_payload_bytes")) else None
    )
    hashes = {key.replace("\\", "/"): value
              for key, value in provenance.get("source_hashes", {}).items()}
    scientific_prefixes = tuple("src/bird_stance/" + name + "/" for name in
                                ("models", "data", "training", "evaluation", "utils"))
    training_hashes = {key: value for key, value in hashes.items()
                       if key.startswith(scientific_prefixes) or key in
                       ("explore/engine.py", "explore/memory.py", "explore/train.py", "explore/baselines.py")}
    row["training_source_sha256"] = canonical_hash(training_hashes) if training_hashes else None
    classes = summary.get("final_pooled_per_class_f1_pct")
    if classes is None:
        classes = {label: float(value) * 100 for label, value in
                   summary.get("final_pooled_per_class_f1", {}).items()}
    for label in ("FAVOR", "AGAINST", "NONE"):
        if label not in classes or not math.isfinite(float(classes[label])):
            raise ValueError(f"Missing/nonfinite final pooled class F1: {label} in {path}")
        row[label.lower() + "_f1"] = float(classes[label])
    if not math.isclose(sum(row[label + "_f1"] for label in ("favor", "against", "none")) / 3,
                        row["macro_f1"], rel_tol=1e-8, abs_tol=1e-8):
        raise ValueError(f"Pooled Macro-F1 is inconsistent with three class F1s: {path}")
    replay, training = config.get("replay", {}), config.get("training", {})
    settings = entry.get("settings", {})
    defaults = {"samples_per_task": 64, "batch_ratio": 1.0, "distillation_weight": 0.5,
                "classification_weight": 1.0, "temperature": 1.0,
                "selection": "balanced", "logit_source": "checkpoint"}
    for key, default in defaults.items():
        row[key] = replay.get(key, settings.get("replay." + key, default))
    row["train_fraction"] = config.get("explore", {}).get("train_fraction", settings.get("explore.train_fraction", 1.0))
    for key, default in (("learning_rate", 1e-4 if entry.get("features", {}).get("lora") else 2e-5),
                         ("max_epochs", 15), ("current_repeat", 1)):
        row[key] = training.get(key, settings.get("training." + key, default))
    for key, value in memory.get("teacher_diagnostics", {}).items():
        row["teacher_" + key] = numerical(value)
    return row


def validate_matrix(result: dict[str, Any], manifest: dict[str, Any]) -> None:
    matrix = result.get("matrix")
    corpus = result["corpus"]
    expected_targets = manifest.get("target_counts", {"doc": 8, "x": 10}).get(corpus)
    if not matrix or (expected_targets is not None and len(matrix) != expected_targets):
        raise ValueError(f"Full non-smoke run has unexpected target count: {result['method']} {corpus}")
    rows = [{"after_task": k + 1, "evaluated_task": j + 1, "macro_f1": float(score) * 100}
            for k, values in enumerate(matrix) for j, score in enumerate(values) if score is not None]
    rebuilt = reconstruct_continual(rows)
    summary = result["summary"]
    for metric, key in (("forgetting", "average_forgetting"), ("bwt", "backward_transfer"),
                        ("mean_target_macro_f1", "final_mean_target_macro_f1")):
        if not math.isclose(rebuilt[metric], percent(summary, key), rel_tol=1e-8, abs_tol=1e-8):
            raise ValueError(f"Continual metric mismatch: {result['method']} {metric}")


def load_runs(roots: list[Path], manifest: dict[str, Any]) -> tuple[list[dict], list[dict], list[dict]]:
    entries = {entry["id"]: entry for entry in manifest["experiments"]}
    runs, excluded, tasks = [], [], []
    seen = set()
    recipes: dict[str, set[Any]] = defaultdict(set)
    sources: dict[str, set[Any]] = defaultdict(set)
    for root in dict.fromkeys(path.resolve() for path in roots):
        for path in sorted(root.rglob("metrics.json")) if root.is_dir() else []:
            result = read_json(path)
            environment = read_json(path.parent / "environment.json")
            if result.get("smoke") or environment.get("smoke"):
                excluded.append(dict(source=str(path), reason="smoke"))
                continue
            method = result.get("method")
            if method is None:
                excluded.append(dict(source=str(path), reason="legacy_or_missing_revision_method"))
                continue
            if method not in entries:
                raise ValueError(f"Unknown method outside manifest: {method} in {path}")
            if result.get("status") != "complete":
                raise ValueError(f"metrics.json lacks status=complete: {path}")
            if result.get("protocol") != "paper_target_aware":
                raise ValueError(f"Inconsistent evaluation protocol: {path}")
            for field, allowed in (("corpus", manifest["corpora"]), ("sequence", manifest["orders"]),
                                   ("seed", manifest["seeds"])):
                if result[field] not in allowed:
                    raise ValueError(f"Unexpected {field}={result[field]} outside manifest: {path}")
            validate_matrix(result, manifest)
            row = flatten_run(path, result, entries[method])
            key = tuple(row[field] for field in KEY)
            if key in seen:
                raise ValueError(f"Duplicate new-run cell: {key}")
            seen.add(key)
            recipes[method].add(row["method_config_sha256"])
            sources[method].add(row["training_source_sha256"])
            runs.append(row)
            resources = {item["task_index"] + 1: item for item in result.get("task_resources", [])}
            for history in result.get("history", []):
                after = int(history["after_task"])
                resource, memory = resources.get(after, {}), history.get("memory", {})
                tasks.append({
                    **{field: row[field] for field in KEY}, "after_task": after,
                    "pooled_macro_f1": percent(history, "macro_f1"),
                    "mean_old_target_macro_f1": percent(history, "mean_old_target_macro_f1", False),
                    "new_target_macro_f1": percent(history, "new_target_macro_f1", False),
                    "mean_unseen_macro_f1": percent(history, "mean_unseen_macro_f1", False),
                    "memory_size": memory.get("size"), "memory_payload_bytes": memory.get("payload_bytes"),
                    "training_update_seconds": resource.get("training_update_seconds"),
                    "optimizer_steps": resource.get("optimizer_steps"),
                    "current_example_forwards": resource.get("current_example_forwards"),
                    "replay_ce_example_forwards": resource.get("replay_ce_example_forwards"),
                    "replay_kd_example_forwards": resource.get("replay_kd_example_forwards"),
                })
    for label, values in (("method configuration", recipes), ("training source", sources)):
        for method, hashes in values.items():
            if len(hashes) > 1:
                raise ValueError(f"Mixed {label} hashes within method {method}: {hashes}")
    return sorted(runs, key=lambda row: tuple(row[field] for field in KEY)), excluded, tasks


def describe(differences: list[float]) -> dict[str, Any]:
    if len(differences) >= 2 and len(differences) <= 20:
        return paired_stats(differences)
    return dict(n=len(differences), mean=float(np.mean(differences)) if differences else None,
                sd=float(np.std(differences, ddof=1)) if len(differences) > 1 else None,
                ci_low=None, ci_high=None,
                p_exact_sign_flip=exact_sign_flip(differences) if differences and len(differences) <= 20 else None)


def paired_tables(runs: list[dict], manifest: dict) -> tuple[list[dict], list[dict], list[dict]]:
    index = {tuple(row[field] for field in KEY): row for row in runs}
    methods = {entry["id"] for entry in manifest["experiments"]}
    comparisons = [row for row in contrasts() if row["before"] in methods and row["after"] in methods]
    summaries, cells, coverage = [], [], []
    grid = list(itertools.product(manifest["orders"], manifest["seeds"]))
    for contrast in comparisons:
        for corpus in manifest["corpora"]:
            paired = []
            before_only = after_only = missing_both = 0
            for order, seed in grid:
                left = index.get((contrast["before"], corpus, order, seed))
                right = index.get((contrast["after"], corpus, order, seed))
                before_only += bool(left and not right)
                after_only += bool(right and not left)
                missing_both += bool(not left and not right)
                if left is None or right is None:
                    continue
                row = {**contrast, "corpus": corpus, "sequence": order, "seed": seed}
                for metric in (*METRICS, *RESOURCE_METRICS):
                    row["before_" + metric], row["after_" + metric] = left[metric], right[metric]
                    row["delta_" + metric] = right[metric] - left[metric] if left[metric] is not None and right[metric] is not None else None
                row["same_known_gpu"] = bool(left.get("gpu") and left["gpu"] == right.get("gpu"))
                paired.append(row)
                cells.append(row)
            complete = len(paired) == len(grid)
            coverage.append({**contrast, "corpus": corpus, "expected_pairs": len(grid),
                             "matched_pairs": len(paired), "before_only": before_only,
                             "after_only": after_only, "missing_both": missing_both,
                             "complete": complete})
            for metric in METRICS:
                row = {**contrast, "corpus": corpus, "metric": metric,
                       "unit": "percentage_points", "expected_pairs": len(grid),
                       "complete": complete, "status": "complete_grid" if complete else "partial_grid" if paired else "pending"}
                for unit, field in (("cell", None), ("seed", "seed"), ("order", "sequence")):
                    if field:
                        grouped: dict[Any, list[float]] = defaultdict(list)
                        for cell in paired:
                            grouped[cell[field]].append(cell["delta_" + metric])
                        differences = [float(np.mean(values)) for values in grouped.values()]
                    else:
                        differences = [cell["delta_" + metric] for cell in paired]
                    row.update({unit + "_" + name: value for name, value in describe(differences).items()})
                summaries.append(row)
    families: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in summaries:
        families[row["family"], row["corpus"], row["metric"]].append(row)
    for family in families.values():
        for unit in ("cell", "seed", "order"):
            adjusted = holm_adjust([row[unit + "_p_exact_sign_flip"] if row[unit + "_p_exact_sign_flip"] is not None else 1.0 for row in family])
            for row, value in zip(family, adjusted, strict=True):
                row[unit + "_p_holm"] = value if row[unit + "_p_exact_sign_flip"] is not None else None
                row["planned_family_size"] = len(family)
    return cells, summaries, coverage


def method_summaries(runs: list[dict], manifest: dict) -> list[dict]:
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in runs:
        groups[row["method"], row["corpus"]].append(row)
    result = []
    expected = len(manifest["orders"]) * len(manifest["seeds"])
    for (method, corpus), rows in sorted(groups.items()):
        summary = dict(method=method, corpus=corpus, n_cells=len(rows), expected_cells=expected,
                       complete=len(rows) == expected, tier=rows[0]["tier"],
                       method_config_sha256=rows[0]["method_config_sha256"],
                       training_source_sha256=rows[0]["training_source_sha256"],
                       known_gpu_models=";".join(sorted({row["gpu"] for row in rows if row["gpu"]})))
        summary.update({field: rows[0][field] for field in CURVE_FIELDS})
        for metric in (*METRICS, *RESOURCE_METRICS, "mean_target_macro_f1"):
            values = [row[metric] for row in rows if row[metric] is not None]
            summary[metric + "_n"] = len(values)
            summary[metric + "_cell_mean"] = float(np.mean(values)) if values else None
            summary[metric + "_cell_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        result.append(summary)
    return result


def collect(roots: list[Path], manifest_path: Path, out: Path) -> dict[str, Any]:
    manifest = read_json(manifest_path)
    runs, excluded, tasks = load_runs(roots, manifest)
    observed = {tuple(row[field] for field in KEY) for row in runs}
    coverage = []
    for entry in manifest["experiments"]:
        for corpus, order, seed in itertools.product(manifest["corpora"], manifest["orders"], manifest["seeds"]):
            key = entry["id"], corpus, order, seed
            coverage.append(dict(method=entry["id"], tier=entry["tier"], corpus=corpus,
                                 sequence=order, seed=seed, status="complete" if key in observed else "pending"))
    paired_cells, paired_summary, paired_coverage = paired_tables(runs, manifest)
    methods = method_summaries(runs, manifest)
    out.mkdir(parents=True, exist_ok=True)
    tables = {
        "runs.csv": (runs, (*KEY, *METRICS)),
        "coverage.csv": (coverage, ()),
        "paired_cells.csv": (paired_cells, ("family", "before", "after", "corpus", "sequence", "seed")),
        "paired_summary.csv": (paired_summary, ()),
        "paired_coverage.csv": (paired_coverage, ()),
        "method_summary.csv": (methods, ("method", "corpus", "n_cells", "complete")),
        "task_curves.csv": (tasks, (*KEY, "after_task", "pooled_macro_f1", "memory_payload_bytes")),
        "excluded.csv": (excluded, ("source", "reason")),
    }
    for name, (rows, fields) in tables.items():
        dump_csv(out / name, rows, fields)
    audit = dict(generated_at_utc=datetime.now(timezone.utc).isoformat(),
                 source_kind="new_revision_only_no_legacy_pooling",
                 input_roots=[str(root.resolve()) for root in roots],
                 manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                 expected_runs=len(coverage), completed_runs=len(runs), pending_runs=len(coverage) - len(runs),
                 excluded_runs=len(excluded), primary_metric="per-run final pooled Macro-F1, percentage points",
                 caveats=["No primary CSVs are pooled with these new training cells.",
                          "Smoke runs are excluded even if explicitly inside selected roots.",
                          "Order/seed cells share crossed factors. Cell t CIs and sign-flip tests are conditional exploratory summaries.",
                          "Seed/order aggregate sensitivity estimates use the available intersection; partial grids are flagged and are not confirmatory.",
                          "Holm adjustment includes all planned contrasts per (family, corpus, metric), including pending tests as p=1 placeholders.",
                          "Method means average per-run pooled metrics; they are not F1 recalculated from pooled predictions across runs.",
                          "Timing includes new diagnostic inference. Do not compare it directly with primary training times; inspect update seconds and hardware.",
                          "Memory curves separate replay tensors, CPU EWC Fisher/anchor state and NCM prototypes; retained_state_payload_bytes sums them and excludes model parameters, Python overhead and temporary/device-cache copies.",
                          "DER++ matches final capacity, not intermediate occupancy; textual SupCon is not a canonical SCR reproduction.",
                          "Missing method/source hashes are reported as unverified; mixtures with verified hashes within a method are refused."])
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    lines = ["# Supplemental training collection", "",
             f"Completed **{len(runs)}/{len(coverage)}** expected new runs; **{audit['pending_runs']} pending**. "
             f"Excluded {len(excluded)} smoke/primary inputs.", "",
             "No new model scores are available yet." if not runs else
             "Final pooled Macro-F1 is the primary metric. Class-wise NONE F1 and accuracy are retained alongside FAVOR/AGAINST and forgetting.", "",
             "`coverage.csv` lists every expected manifest cell. `paired_coverage.csv` lists missing matched controls. "
             "`runs.csv` preserves source paths and hashes. `method_summary.csv` contains budget, ratio, KD strength, F1, memory and time curve values. "
             "`task_curves.csv` records memory growth, new/old/unseen target metrics and example-forward counts after each target.", "",
             "| Corpus | Comparison | Matched | Mean F1 delta | Conditional 95% cell CI | Exact p | Holm p |",
             "|---|---|---:|---:|---|---:|---:|"]
    for row in paired_summary:
        if row["metric"] != "macro_f1" or not row["cell_n"]:
            continue
        ci = f"[{row['cell_ci_low']:+.3f}, {row['cell_ci_high']:+.3f}]" if row["cell_ci_low"] is not None else "unavailable"
        lines.append(f"| {row['corpus']} | {row['before']} -> {row['after']} | "
                     f"{row['cell_n']}/{row['expected_pairs']} | {row['cell_mean']:+.3f} | {ci} | "
                     f"{row['cell_p_exact_sign_flip']:.4f} | {row['cell_p_holm']:.4f} |")
    lines.extend(["", *[f"- {message}" for message in audit["caveats"]], ""])
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    return audit


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, default=[HERE / "outputs/runs"])
    parser.add_argument("--manifest", type=Path, default=HERE / "manifest.json")
    parser.add_argument("--out", type=Path, default=HERE / "outputs/supplemental")
    args = parser.parse_args(argv)
    audit = collect(args.runs, args.manifest, args.out)
    print(f"Collected {audit['completed_runs']}/{audit['expected_runs']} new runs; "
          f"pending={audit['pending_runs']}; excluded={audit['excluded_runs']}; output={args.out}")


if __name__ == "__main__":
    main()
