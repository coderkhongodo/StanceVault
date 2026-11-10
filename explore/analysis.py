"""Reanalyse the committed StanceVault CSV snapshots without retraining.

Run from the repository root: ``python -m explore.analysis``.  All metric values
and differences are in percentage points, as stored in ``results/*.csv``.
The nine order/seed cells form a crossed design; cell-level intervals and
sign-flip tests are conditional, exploratory summaries, not nine independent
draws of target order.  Seed- and order-aggregated sensitivity analyses are
reported alongside them.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.stats import t as student_t


REPO = Path(__file__).resolve().parents[1]
PAPER_STAGES = tuple(range(1, 8))
METRICS = (
    "macro_f1", "forgetting", "bwt", "accuracy", "weighted_f1",
    "mean_target_macro_f1", "favor_f1", "against_f1", "none_f1",
)
COMPARISONS = (
    *((stage, stage + 1) for stage in range(1, 7)),
    (1, 7), (2, 7), (3, 7), (4, 7), (5, 7),
)
KEY_FIELDS = ("stage", "corpus", "sequence", "seed")
RUN_FIELDS = ("corpus", "sequence", "seed")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def unique_index(
    rows: Iterable[dict[str, Any]], fields: tuple[str, ...]
) -> dict[tuple[Any, ...], dict[str, Any]]:
    result = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        if key in result:
            raise ValueError(f"Duplicate {fields}: {key}")
        result[key] = row
    return result


def normalize_run(row: dict[str, str]) -> dict[str, Any]:
    converted: dict[str, Any] = dict(row)
    for key in ("stage", "seed"):
        converted[key] = int(row[key])
    for key in METRICS:
        converted[key] = float(row[key])
        if not math.isfinite(converted[key]):
            raise ValueError(f"Nonfinite metric {key} in {row['run']}")
    return converted


def validate_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    if not runs:
        raise ValueError("No paper-stage runs found")
    unique_index(runs, KEY_FIELDS)
    corpora = sorted({row["corpus"] for row in runs})
    orders = sorted({row["sequence"] for row in runs})
    seeds = sorted({row["seed"] for row in runs})
    observed = {tuple(row[key] for key in KEY_FIELDS) for row in runs}
    expected = set(itertools.product(PAPER_STAGES, corpora, orders, seeds))
    if observed != expected:
        raise ValueError(
            "Incomplete crossed paper-stage design. "
            f"Missing={sorted(expected - observed)}; extra={sorted(observed - expected)}"
        )
    return {"corpora": corpora, "orders": orders, "seeds": seeds, "paper_runs": len(runs)}


def exact_sign_flip(differences: Iterable[float]) -> float:
    """Two-sided exact sign-flip p-value for a paired mean, including ties.

    This requires exchangeable signs under the null.  It does not turn a
    crossed order/seed grid into independent experimental replication.
    """
    delta = np.asarray(list(differences), dtype=np.float64)
    if not delta.size or not np.isfinite(delta).all():
        raise ValueError("Sign-flip differences must be finite and nonempty")
    if delta.size > 20:
        raise ValueError("Exact enumeration is limited to 20 paired differences")
    observed = abs(float(delta.sum()))
    tolerance = max(1.0, float(np.abs(delta).sum())) * 1e-12
    extreme = sum(
        abs(float(np.dot(signs, delta))) >= observed - tolerance
        for signs in itertools.product((-1, 1), repeat=len(delta))
    )
    return extreme / (2 ** len(delta))


def paired_stats(differences: Iterable[float], confidence: float = 0.95) -> dict[str, Any]:
    values = np.asarray(list(differences), dtype=np.float64)
    if values.size < 2 or not np.isfinite(values).all():
        raise ValueError("At least two finite paired differences are needed")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    half_width = float(student_t.ppf((1 + confidence) / 2, len(values) - 1))
    half_width *= sd / math.sqrt(len(values))
    return {
        "n": len(values), "mean": mean, "sd": sd,
        "ci_low": mean - half_width, "ci_high": mean + half_width,
        "p_exact_sign_flip": exact_sign_flip(values),
    }


def holm_adjust(pvalues: list[float]) -> list[float]:
    if any(not 0 <= value <= 1 for value in pvalues):
        raise ValueError("p-values must be in [0, 1]")
    order = sorted(range(len(pvalues)), key=pvalues.__getitem__)
    result = [0.0] * len(pvalues)
    previous = 0.0
    for rank, index in enumerate(order):
        previous = max(previous, min(1.0, (len(pvalues) - rank) * pvalues[index]))
        result[index] = previous
    return result


def build_pairs(
    runs: list[dict[str, Any]],
    comparisons: tuple[tuple[int, int], ...] = COMPARISONS,
    confidence: float = 0.95,
    metrics: tuple[str, ...] = METRICS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    index = unique_index(runs, KEY_FIELDS)
    corpora = sorted({row["corpus"] for row in runs})
    cells = []
    summaries = []
    for corpus in corpora:
        for before, after in comparisons:
            before_keys = {
                key[2:] for key in index if key[0] == before and key[1] == corpus
            }
            after_keys = {
                key[2:] for key in index if key[0] == after and key[1] == corpus
            }
            if before_keys != after_keys or not before_keys:
                raise ValueError(f"Unmatched pairs for {corpus}, {before}->{after}")
            paired = []
            for order, seed in sorted(before_keys):
                left, right = index[before, corpus, order, seed], index[after, corpus, order, seed]
                row = {
                    "corpus": corpus, "from_stage": before, "to_stage": after,
                    "sequence": order, "seed": seed,
                }
                for metric in metrics:
                    row[f"before_{metric}"] = left[metric]
                    row[f"after_{metric}"] = right[metric]
                    row[f"delta_{metric}"] = right[metric] - left[metric]
                cells.append(row)
                paired.append(row)
            for metric in metrics:
                row = {
                    "corpus": corpus, "from_stage": before, "to_stage": after,
                    "metric": metric, "unit": "percentage_points", "confidence": confidence,
                    "favorable_direction": "negative" if metric == "forgetting" else "positive",
                }
                for unit, field in (("cell", None), ("seed", "seed"), ("order", "sequence")):
                    if field:
                        grouped: dict[Any, list[float]] = defaultdict(list)
                        for cell in paired:
                            grouped[cell[field]].append(cell[f"delta_{metric}"])
                        differences = [float(np.mean(grouped[key])) for key in sorted(grouped)]
                    else:
                        differences = [cell[f"delta_{metric}"] for cell in paired]
                    for name, value in paired_stats(differences, confidence).items():
                        row[f"{unit}_{name}"] = value
                summaries.append(row)

    # A family is the 11 explicitly listed comparisons within one corpus and
    # metric. Adjustment is separate for the three units of sensitivity analysis.
    grouped_summary: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in summaries:
        grouped_summary[row["corpus"], row["metric"]].append(row)
    for rows in grouped_summary.values():
        for unit in ("cell", "seed", "order"):
            adjusted = holm_adjust([row[f"{unit}_p_exact_sign_flip"] for row in rows])
            for row, value in zip(rows, adjusted, strict=True):
                row[f"{unit}_p_holm"] = value
                row["holm_family_size"] = len(rows)
    return cells, summaries


def reconstruct_continual(
    matrix_rows: list[dict[str, Any]],
) -> dict[str, float]:
    """Use all learned targets; exclude the final task from forgetting/BWT.

    Forgetting = mean_j<T (max_{j<=k<T} R[k,j] - R[T,j]).
    The final row is excluded from the maximum; negative values are possible.
    BWT = mean_j<T (R[T,j] - R[j,j]). This matches the existing code.
    """
    matrix = unique_index(matrix_rows, ("after_task", "evaluated_task"))
    final = max(row["after_task"] for row in matrix_rows)
    expected = {(after, evaluated) for after in range(1, final + 1)
                for evaluated in range(1, after + 1)}
    if set(matrix) != expected:
        raise ValueError("Continual matrix is not complete lower-triangular")
    diagonal = [float(matrix[j, j]["macro_f1"]) for j in range(1, final + 1)]
    last = [float(matrix[final, j]["macro_f1"]) for j in range(1, final + 1)]
    forgetting = [
        max(float(matrix[k, j]["macro_f1"]) for k in range(j, final)) - last[j - 1]
        for j in range(1, final)
    ]
    backward = [last[j] - diagonal[j] for j in range(final - 1)]
    return {
        "n_targets": final,
        "mean_diagonal_f1": float(np.mean(diagonal)),
        "mean_diagonal_old_f1": float(np.mean(diagonal[:-1])) if final > 1 else math.nan,
        "mean_final_old_f1": float(np.mean(last[:-1])) if final > 1 else math.nan,
        "last_target_diagonal_f1": diagonal[-1],
        "mean_target_macro_f1": float(np.mean(last)),
        "forgetting": float(np.mean(forgetting)) if forgetting else 0.0,
        "bwt": float(np.mean(backward)) if backward else 0.0,
    }


def retention_analysis(
    matrix_rows: list[dict[str, str]], runs: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for raw in matrix_rows:
        row: dict[str, Any] = dict(raw)
        for key in ("stage", "seed", "after_task", "evaluated_task"):
            row[key] = int(raw[key])
        row["macro_f1"] = float(raw["macro_f1"])
        if row["stage"] in PAPER_STAGES:
            groups[tuple(row[key] for key in KEY_FIELDS)].append(row)
    runs_by_key = unique_index(runs, KEY_FIELDS)
    if set(groups) != set(runs_by_key):
        raise ValueError("Continual matrices and paper-stage runs do not have identical keys")
    cells = []
    checks = []
    for key, values in sorted(groups.items()):
        reconstructed = reconstruct_continual(values)
        row = dict(zip(KEY_FIELDS, key, strict=True))
        row.update(reconstructed)
        cells.append(row)
        for metric in ("mean_target_macro_f1", "forgetting", "bwt"):
            expected = runs_by_key[key][metric]
            discrepancy = reconstructed[metric] - expected
            checks.append({
                **dict(zip(KEY_FIELDS, key, strict=True)), "metric": metric,
                "snapshot_value": expected, "reconstructed_value": reconstructed[metric],
                "difference": discrepancy, "passed_1e_minus_8": abs(discrepancy) < 1e-8,
            })
    if not all(row["passed_1e_minus_8"] for row in checks):
        raise ValueError("Reconstructed continual metrics differ from results/runs.csv")
    summary = []
    grouped_cells: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in cells:
        grouped_cells[row["stage"], row["corpus"]].append(row)
    for (stage, corpus), values in sorted(grouped_cells.items()):
        row = {"stage": stage, "corpus": corpus, "n_cells": len(values)}
        for metric in cells[0]:
            if metric in KEY_FIELDS:
                continue
            numbers = [value[metric] for value in values]
            row[f"{metric}_mean"] = float(np.mean(numbers))
            row[f"{metric}_cell_sd"] = float(np.std(numbers, ddof=1))
        summary.append(row)
    return cells, summary, checks


def per_target_analysis(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    run_final: dict[tuple[Any, ...], int] = {}
    for raw in rows:
        if int(raw["stage"]) not in PAPER_STAGES:
            continue
        row: dict[str, Any] = dict(raw)
        for key in ("stage", "seed", "after_task", "task_index"):
            row[key] = int(raw[key])
        row["macro_f1"] = float(raw["macro_f1"])
        run_key = tuple(row[key] for key in KEY_FIELDS)
        run_final[run_key] = max(run_final.get(run_key, 0), row["after_task"])
        groups[tuple(row[key] for key in (*KEY_FIELDS, "task_index", "target"))].append(row)
    output = []
    for key, values in sorted(groups.items()):
        values.sort(key=lambda row: row["after_task"])
        unique_index(values, ("after_task",))
        initial = values[0]
        expected = set(range(initial["task_index"] + 1, run_final[key[:4]] + 1))
        if {value["after_task"] for value in values} != expected:
            raise ValueError(f"Incomplete target-learning-to-final history for {key}")
        final = values[-1]
        output.append({
            **dict(zip((*KEY_FIELDS, "task_index", "target"), key, strict=True)),
            "n_observations": len(values), "learning_f1": initial["macro_f1"],
            "final_f1": final["macro_f1"],
            "learning_to_final_delta": final["macro_f1"] - initial["macro_f1"],
            "peak_before_final_f1": max(v["macro_f1"] for v in values[:-1])
            if len(values) > 1 else None,
            "is_final_target": len(values) == 1,
        })
    return output


def class_supports(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    output = []
    for sequence, corpora in sorted(manifest["sequences"].items()):
        for corpus, tasks in sorted(corpora.items()):
            for split in ("train", "dev", "test"):
                counts: dict[str, int] = defaultdict(int)
                for task in tasks:
                    for label, count in task["splits"][split]["labels"].items():
                        counts[label] += int(count)
                total = sum(counts.values())
                for label, count in sorted(counts.items()):
                    output.append({
                        "sequence": sequence, "corpus": corpus, "split": split,
                        "class": label, "n_records": count, "total_records": total,
                        "class_share_pct": 100.0 * count / total,
                    })
    return output


def headline_baselines(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in runs:
        groups[row["corpus"], row["stage"]].append(row)
    output = []
    for corpus in sorted({row["corpus"] for row in runs}):
        # A post hoc descriptive choice. It must not be treated as a prespecified
        # comparator or used to select a production configuration on the test set.
        means = {stage: float(np.mean([row["macro_f1"] for row in groups[corpus, stage]]))
                 for stage in range(1, 5)}
        best_stage = max(means, key=means.__getitem__)
        full = float(np.mean([row["macro_f1"] for row in groups[corpus, 7]]))
        stage1 = groups[corpus, 1]
        stage7 = groups[corpus, 7]
        output.append({
            "corpus": corpus, "paper_model_stage": 7, "full_macro_f1": full,
            "best_observed_no_memory_stage": best_stage,
            "best_observed_no_memory_macro_f1": means[best_stage],
            "net_f1_vs_best_observed_no_memory": full - means[best_stage],
            "net_f1_vs_stage3": full - means[3],
            "net_f1_vs_seqft": full - means[1],
            "stage7_over_seqft_mean_training_time_ratio":
            float(np.mean([float(row["training_minutes"]) for row in stage7]))
            / float(np.mean([float(row["training_minutes"]) for row in stage1])),
            "stage7_over_seqft_mean_allocated_vram_ratio":
            float(np.mean([float(row["peak_gpu_memory_allocated_gb"]) for row in stage7]))
            / float(np.mean([float(row["peak_gpu_memory_allocated_gb"]) for row in stage1])),
            "best_comparator_selection": "post_hoc_descriptive_test_summary",
        })
    return output


def write_report(
    output: Path, summaries: list[dict[str, Any]],
    headlines: list[dict[str, Any]], audit: dict[str, Any],
    retention_summary: list[dict[str, Any]],
) -> None:
    lines = [
        "# Reanalysis of the existing StanceVault results", "",
        "These are analyses of committed CSV snapshots, not new training results. "
        "All F1, accuracy, forgetting and BWT values/differences are in percentage points.", "",
        f"The paper model is stage 7. Seeds in these snapshots: "
        f"{audit['design']['seeds']}; orders: {audit['design']['orders']}.", "",
        "## Paired final pooled Macro-F1", "",
        "Each difference is computed on exactly the same (corpus, order, seed) cell. "
        "CI = paired Student-t interval. Exact two-sided sign-flip p includes all 2^9 "
        "cell sign assignments. These cell-level quantities are conditional, exploratory "
        "summaries: the crossed grid shares orders and seeds, and the nine cells must "
        "not be described as nine independent order samples.", "",
        "| Corpus | Transition | Mean delta | Cell 95% CI | Cell exact p | Holm p | "
        "Seed-mean 95% CI (n=3) | Order-mean 95% CI (n=3) |",
        "|---|---|---:|---|---:|---:|---|---|",
    ]
    for row in summaries:
        if row["metric"] != "macro_f1":
            continue
        lines.append(
            f"| {row['corpus']} | {row['from_stage']} -> {row['to_stage']} | "
            f"{row['cell_mean']:+.3f} | [{row['cell_ci_low']:+.3f}, {row['cell_ci_high']:+.3f}] | "
            f"{row['cell_p_exact_sign_flip']:.4f} | {row['cell_p_holm']:.4f} | "
            f"[{row['seed_ci_low']:+.3f}, {row['seed_ci_high']:+.3f}] | "
            f"[{row['order_ci_low']:+.3f}, {row['order_ci_high']:+.3f}] |"
        )
    lines.extend([
        "", "Holm adjustment covers all 11 listed transitions separately within each "
        "(corpus, metric) family; intervals are unadjusted. No comparison was dropped "
        "after inspecting its p-value. These analyses are retrospective. With only "
        "three seed means or three order means, the minimum attainable two-sided exact "
        "sign-flip p is 0.25; absence of significance does not demonstrate equivalence. "
        "Neither aggregation alone captures all sources of crossed-design uncertainty. "
        "Additional seeds and orders are required for stronger generalization claims.", "",
        "## Comparator choice", "",
        "| Corpus | Full F1 | Best observed no-memory stage | Baseline F1 | Net gain |",
        "|---|---:|---:|---:|---:|",
    ])
    for row in headlines:
        lines.append(
            f"| {row['corpus']} | {row['full_macro_f1']:.3f} | "
            f"{row['best_observed_no_memory_stage']} | "
            f"{row['best_observed_no_memory_macro_f1']:.3f} | "
            f"{row['net_f1_vs_best_observed_no_memory']:+.3f} |"
        )
    lines.extend([
        "", "The strongest no-memory stage was identified from the existing test summaries. "
        "Its gap is descriptive and selection-biased; it is not a test-set tuning recommendation "
        "or a prespecified confirmatory comparison. Stage 3 must still be retained as a "
        "fixed comparator to isolate the full-fine-tuning path.", "",
        "## Retention and plasticity", "",
        "`retention_cells.csv` reconstructs each run from the entire lower-triangular "
        "F1 matrix. Mean diagonal F1 describes acquisition of each target when it is "
        "learned; final old-target mean F1 describes retention. These are test-target "
        "scores, not training-example memorization measures. `per_target_retention.csv` "
        "records initial and final F1 for every target. Generalization to unseen targets "
        "is not evaluated by these files.", "",
        "| Corpus | Stage | Mean acquisition F1 | Old targets at acquisition | "
        "Old targets at end | BWT | Forgetting |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in retention_summary:
        lines.append(
            f"| {row['corpus']} | {row['stage']} | "
            f"{row['mean_diagonal_f1_mean']:.3f} | "
            f"{row['mean_diagonal_old_f1_mean']:.3f} | "
            f"{row['mean_final_old_f1_mean']:.3f} | {row['bwt_mean']:+.3f} | "
            f"{row['forgetting_mean']:.3f} |"
        )
    lines.extend([
        "", "`retention_paired_summary.csv` gives the same paired cell/seed/order "
        "intervals and tests for changes in acquisition and old-target final F1. "
        "The corresponding exact differences are in `retention_paired_cells.csv`.", "",
        "For R[k,j] = target-j Macro-F1 after target k, forgetting is "
        "mean over j<T of (max over j<=k<T R[k,j] - R[T,j]); BWT is "
        "mean over j<T of (R[T,j] - R[j,j]). The maximum excludes the final row, "
        "matching the existing implementation; a negative forgetting term is possible. "
        "The last target is excluded from forgetting and BWT. The final pooled F1 "
        "is read from `runs.csv`; it cannot be reconstructed by averaging target F1s.", "",
        "## Class-wise interpretation and practical deployment", "",
        "| Corpus | Transition | Metric | Mean delta | Conditional cell 95% CI |",
        "|---|---|---|---:|---|",
    ])
    for row in summaries:
        if (row["from_stage"], row["to_stage"]) != (1, 7):
            continue
        if row["metric"] not in ("favor_f1", "against_f1", "none_f1", "accuracy"):
            continue
        lines.append(
            f"| {row['corpus']} | 1 -> 7 | {row['metric']} | {row['cell_mean']:+.3f} | "
            f"[{row['cell_ci_low']:+.3f}, {row['cell_ci_high']:+.3f}] |"
        )
    lines.extend([
        "",
        "`paired_summary.csv` also includes paired FAVOR, AGAINST, NONE and accuracy "
        "changes. `class_supports.csv` contains class counts from the supplied manifest, "
        "without copying text. Minority upweighting and balanced replay can shift "
        "decision boundaries away from the majority NONE class; pooled Macro-F1 then "
        "can rise while accuracy and NONE F1 fall. Historical logit matching constrains "
        "changes to old decisions and may interact with those shifts. This is an "
        "interpretation, not a causal mechanism established by the cumulative ablation. "
        "Deployments prioritizing minority stance recall and those prioritizing majority "
        "NONE throughput should inspect the relevant paired class metrics separately. "
        "No per-example predictions or confusion matrices are available in the snapshots "
        "to establish class-specific precision/recall or calibration changes.", "",
        "## Provenance limits", "",
        *[f"- {message}" for message in audit["limitations"]], "",
        "Input SHA-256 hashes, version information, coverage and metric-reconstruction "
        "checks are recorded in `audit.json` and `metric_checks.csv`. "
        "Nothing here establishes the entropy of stored logits or replaces a "
        "controlled replay baseline, budget sweep, compute control or independent replication.", "",
    ])
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=REPO / "results/primary")
    parser.add_argument("--out", type=Path, default=REPO / "explore/outputs/analysis")
    parser.add_argument("--manifest", type=Path, default=REPO / "data/manifest.json")
    args = parser.parse_args(argv)
    paths = {name: args.results / name for name in
             ("runs.csv", "continual_matrix.csv", "target_history.csv")}
    snapshots = {name: read_csv(path) for name, path in paths.items()}
    runs = [normalize_run(row) for row in snapshots["runs.csv"]
            if int(row["stage"]) in PAPER_STAGES]
    design = validate_runs(runs)
    paired_cells, paired_summary = build_pairs(runs)
    retention_cells, retention_summary, checks = retention_analysis(
        snapshots["continual_matrix.csv"], runs
    )
    retention_pair_cells, retention_pairs = build_pairs(
        retention_cells, metrics=(
            "mean_diagonal_f1", "mean_diagonal_old_f1", "mean_final_old_f1",
            "last_target_diagonal_f1",
        ),
    )
    per_target = per_target_analysis(snapshots["target_history.csv"])
    headlines = headline_baselines(runs)
    tables = {
        "paired_cells.csv": paired_cells,
        "paired_summary.csv": paired_summary,
        "retention_cells.csv": retention_cells,
        "retention_summary.csv": retention_summary,
        "retention_paired_cells.csv": retention_pair_cells,
        "retention_paired_summary.csv": retention_pairs,
        "per_target_retention.csv": per_target,
        "metric_checks.csv": checks,
        "headline_baselines.csv": headlines,
    }
    if args.manifest.is_file():
        tables["class_supports.csv"] = class_supports(json.loads(
            args.manifest.read_text(encoding="utf-8")
        ))
        paths["manifest.json"] = args.manifest
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO, check=True,
            capture_output=True, text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    import scipy

    audit = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_kind": "committed_csv_snapshots_not_new_training",
        "git_revision": revision, "numpy_version": np.__version__,
        "scipy_version": scipy.__version__, "metric_unit": "percentage_points",
        "paper_model_stage": 7, "design": design,
        "inputs": {name: {"path": str(path.resolve()),
                           "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                   for name, path in paths.items()},
        "metric_reconstruction_checks": len(checks),
        "all_metric_reconstruction_checks_passed": True,
        "limitations": [
            "Only committed CSV snapshots are analysed. Their hashes establish the "
            "analysed inputs, not the unavailable original training configurations or checkpoints.",
            "The archived design uses seeds 12/13/14 and three fixed target orders.",
            "The snapshot stage-6 label DER++ denotes end-checkpoint per-target "
            "historical-logit replay in this code, distinct from the supplementary reservoir/trajectory baseline.",
            "No raw prediction files, stored logit tensors or checkpoint provenance "
            "are supplied by these CSV snapshots. Mechanism probes are provided separately for the supplementary cohort.",
            "Cells share seeds and target orders. Cell t intervals/sign-flip p-values "
            "assume more independence/exchangeability than the crossed design guarantees; "
            "report seed/order sensitivity alongside them and limit claims to these orders.",
            "External benchmark rows use a different implementation and historical-state "
            "budget. No paired inference against copied external scores is justified.",
        ],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(args.out / name, rows)
    (args.out / "audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_report(args.out, paired_summary, headlines, audit, retention_summary)
    print(f"Analysed {len(runs)} paper-stage runs; wrote {len(tables)} CSVs, audit.json "
          f"and REPORT.md to {args.out}")


if __name__ == "__main__":
    main()
