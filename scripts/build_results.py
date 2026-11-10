"""Rebuild primary numerical tables from archived CSVs or newly trained runs."""

from __future__ import annotations


import argparse


import csv


import json


import re


import statistics


from collections import defaultdict


from pathlib import Path


from typing import Any, Iterable


STAGES = (
    (1, "trace_s1_seqft", "SeqFT", "Sequential fine-tuning"),
    (2, "trace_s2_target_fusion", "Target fusion", "Target-aware fusion"),
    (3, "trace_s3_class_balance", "Class balance", "Effective-number class balance"),
    (4, "trace_s4_lora", "LoRA", "Frozen BERT + LoRA recipe"),
    (5, "trace_s5_balanced_replay", "Balanced replay", "Balanced episodic replay"),
    (6, "trace_s6_derpp", "DER++", "Historical-logit distillation"),
    (
        7,
        "trace_s7_contrastive_replay",
        "StanceVault",
        "Supervised contrastive replay",
    ),
)


STAGE_BY_EXPERIMENT = {
    experiment: {
        "stage": stage,
        "short_name": short_name,
        "component": component,
    }
    for stage, experiment, short_name, component in STAGES
}


CORE_METRICS = (
    "accuracy",
    "macro_f1",
    "weighted_f1",
    "macro_precision",
    "macro_recall",
    "mean_target_macro_f1",
    "forgetting",
    "bwt",
)


CLASS_METRICS = ("favor_f1", "against_f1", "none_f1")


EXPECTED_CORPORA = {"doc", "x"}


EXPECTED_SEQUENCES = {"s1", "s2", "s3"}


def mean(values: Iterable[float]) -> float:
    materialized = list(values)
    return statistics.fmean(materialized) if materialized else float("nan")


def sample_sd(values: Iterable[float]) -> float | None:
    materialized = list(values)
    return statistics.stdev(materialized) if len(materialized) > 1 else None


def pct(summary: dict[str, Any], key: str) -> float:
    percentage_key = f"{key}_pct"
    if percentage_key in summary:
        return float(summary[percentage_key])
    return float(summary[key]) * 100.0


def optional_number(value: Any) -> float | int | None:
    return None if value is None else value


def load_runs(outputs: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    runs: list[dict[str, Any]] = []
    raw_results: list[dict[str, Any]] = []
    seen: set[tuple[int, str, str, int]] = set()
    for path in sorted(outputs.glob("*/metrics.json")):
        with path.open("r", encoding="utf-8") as handle:
            result = json.load(handle)
        experiment = result.get("experiment")
        if experiment not in STAGE_BY_EXPERIMENT:
            continue
        if result.get("protocol") != "paper_target_aware":
            raise ValueError(f"Unexpected protocol in {path}: {result.get('protocol')}")
        spec = STAGE_BY_EXPERIMENT[experiment]
        key = (spec["stage"], result["corpus"], result["sequence"], int(result["seed"]))
        if key in seen:
            raise ValueError(f"Duplicate completed run for {key}: {path}")
        seen.add(key)
        summary = result["summary"]
        per_class = summary["final_pooled_per_class_f1_pct"]
        parameters = result.get("parameters", {})
        memory = result.get("memory", {}) or {}
        efficiency = result.get("efficiency", {}) or {}
        row = {
            "run": path.parent.name,
            "stage": spec["stage"],
            "short_name": spec["short_name"],
            "component": spec["component"],
            "experiment": experiment,
            "protocol": result["protocol"],
            "corpus": result["corpus"],
            "sequence": result["sequence"],
            "seed": int(result["seed"]),
            "accuracy": pct(summary, "final_pooled_accuracy"),
            "macro_f1": pct(summary, "final_pooled_macro_f1"),
            "weighted_f1": pct(summary, "final_pooled_weighted_f1"),
            "macro_precision": pct(summary, "final_pooled_macro_precision"),
            "macro_recall": pct(summary, "final_pooled_macro_recall"),
            "mean_target_macro_f1": pct(summary, "final_mean_target_macro_f1"),
            "forgetting": pct(summary, "average_forgetting"),
            "bwt": pct(summary, "backward_transfer"),
            "favor_f1": float(per_class["FAVOR"]),
            "against_f1": float(per_class["AGAINST"]),
            "none_f1": float(per_class["NONE"]),
            "total_parameters": parameters.get("total_parameters"),
            "trainable_parameters": parameters.get("trainable_parameters"),
            "trainable_fraction_pct": (
                float(parameters["trainable_fraction"]) * 100.0
                if parameters.get("trainable_fraction") is not None
                else None
            ),
            "memory_size": int(memory.get("size", 0)),
            "samples_per_task": int(memory.get("samples_per_task", 0)),
            "training_minutes": efficiency.get("training_wall_time_minutes"),
            "peak_gpu_memory_allocated_gb": efficiency.get("peak_gpu_memory_allocated_gb"),
            "peak_gpu_memory_reserved_gb": efficiency.get("peak_gpu_memory_reserved_gb"),
        }
        runs.append(row)
        raw_results.append({"path": path, "result": result, "run": row})
    if not runs:
        raise FileNotFoundError(f"No completed StanceVault metrics.json under {outputs}")
    runs.sort(key=lambda row: (row["stage"], row["corpus"], row["sequence"], row["seed"]))
    return runs, raw_results


def validate_design(runs: list[dict[str, Any]]) -> list[int]:
    seeds = sorted({int(row["seed"]) for row in runs})
    observed = {
        (int(row["stage"]), str(row["corpus"]), str(row["sequence"]), int(row["seed"]))
        for row in runs
    }
    expected = {
        (stage, corpus, sequence, seed)
        for stage, _, _, _ in STAGES
        for corpus in EXPECTED_CORPORA
        for sequence in EXPECTED_SEQUENCES
        for seed in seeds
    }
    missing = sorted(expected - observed)
    extra = sorted(observed - expected)
    if missing or extra:
        raise ValueError(f"Incomplete design. Missing={missing}; extra={extra}")
    return seeds


def group_rows(
    rows: Iterable[dict[str, Any]], keys: tuple[str, ...]
) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    return grouped


def metric_stats(
    rows: list[dict[str, Any]], metric: str, seed_balanced: bool = True
) -> tuple[float, float | None]:
    overall = mean(float(row[metric]) for row in rows)
    if not seed_balanced:
        return overall, sample_sd(float(row[metric]) for row in rows)
    by_seed = group_rows(rows, ("seed",))
    seed_means = [mean(float(row[metric]) for row in seed_rows) for seed_rows in by_seed.values()]
    return overall, sample_sd(seed_means)


def build_seed_summary(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for (stage, corpus, seed), rows in sorted(
        group_rows(runs, ("stage", "corpus", "seed")).items()
    ):
        row = {
            "stage": stage,
            "short_name": rows[0]["short_name"],
            "corpus": corpus,
            "seed": seed,
            "n_sequences": len(rows),
        }
        for metric in (*CORE_METRICS, *CLASS_METRICS):
            row[metric] = mean(float(item[metric]) for item in rows)
        output.append(row)
    return output


def build_sequence_summary(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for (stage, corpus, sequence), rows in sorted(
        group_rows(runs, ("stage", "corpus", "sequence")).items()
    ):
        row = {
            "stage": stage,
            "short_name": rows[0]["short_name"],
            "corpus": corpus,
            "sequence": sequence,
            "n_seeds": len(rows),
        }
        for metric in (*CORE_METRICS, *CLASS_METRICS):
            row[f"{metric}_mean"] = mean(float(item[metric]) for item in rows)
            row[f"{metric}_seed_sd"] = sample_sd(float(item[metric]) for item in rows)
        output.append(row)
    return output


def build_stage_summary(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for (stage, corpus), rows in sorted(group_rows(runs, ("stage", "corpus")).items()):
        row = {
            "stage": stage,
            "short_name": rows[0]["short_name"],
            "component": rows[0]["component"],
            "corpus": corpus,
            "n_runs": len(rows),
            "n_sequences": len({item["sequence"] for item in rows}),
            "n_seeds": len({item["seed"] for item in rows}),
        }
        for metric in (*CORE_METRICS, *CLASS_METRICS):
            metric_mean, metric_sd = metric_stats(rows, metric)
            row[f"{metric}_mean"] = metric_mean
            row[f"{metric}_seed_sd"] = metric_sd
        output.append(row)
    return output


def build_ablation_deltas(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lookup = {(row["stage"], row["corpus"], row["sequence"], row["seed"]): row for row in runs}
    output = []
    for stage, _, _, component in STAGES[1:]:
        for corpus in sorted(EXPECTED_CORPORA):
            pairs = []
            for sequence in sorted(EXPECTED_SEQUENCES):
                for seed in sorted({int(row["seed"]) for row in runs}):
                    current = lookup[(stage, corpus, sequence, seed)]
                    previous = lookup[(stage - 1, corpus, sequence, seed)]
                    pairs.append((current, previous))
            row = {
                "from_stage": stage - 1,
                "to_stage": stage,
                "component_added_or_changed": component,
                "corpus": corpus,
                "paired_runs": len(pairs),
            }
            for metric in ("macro_f1", "mean_target_macro_f1", "forgetting", "bwt"):
                deltas = [
                    float(current[metric]) - float(previous[metric]) for current, previous in pairs
                ]
                row[f"delta_{metric}_mean"] = mean(deltas)
                row[f"delta_{metric}_sd"] = sample_sd(deltas)
            output.append(row)
    return output


def build_per_class_summary(stage_summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for summary in stage_summary:
        row = {
            "stage": summary["stage"],
            "short_name": summary["short_name"],
            "corpus": summary["corpus"],
            "n_seeds": summary["n_seeds"],
        }
        for metric in CLASS_METRICS:
            row[f"{metric}_mean"] = summary[f"{metric}_mean"]
            row[f"{metric}_seed_sd"] = summary[f"{metric}_seed_sd"]
        output.append(row)
    return output


def build_history_tables(
    raw_results: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    task_history: list[dict[str, Any]] = []
    target_history: list[dict[str, Any]] = []
    continual_matrix: list[dict[str, Any]] = []
    for item in raw_results:
        result = item["result"]
        run = item["run"]
        for history in result.get("history", []):
            losses = history.get("losses", {})
            per_class = history.get("per_class_f1_pct", {})
            task_history.append(
                {
                    "stage": run["stage"],
                    "short_name": run["short_name"],
                    "corpus": run["corpus"],
                    "sequence": run["sequence"],
                    "seed": run["seed"],
                    "after_task": history["after_task"],
                    "best_epoch": history.get("best_epoch"),
                    "best_dev_macro_f1": float(history["best_dev_macro_f1"]) * 100.0,
                    "accuracy": history.get("accuracy_pct"),
                    "macro_f1": history.get("macro_f1_pct"),
                    "weighted_f1": history.get("weighted_f1_pct"),
                    "macro_precision": history.get("macro_precision_pct"),
                    "macro_recall": history.get("macro_recall_pct"),
                    "favor_f1": per_class.get("FAVOR"),
                    "against_f1": per_class.get("AGAINST"),
                    "none_f1": per_class.get("NONE"),
                    "memory_size": history.get("memory", {}).get("size", 0),
                    "current_ce": losses.get("current_ce"),
                    "replay_ce": losses.get("replay_ce"),
                    "dark_distillation": losses.get("dark_distillation"),
                    "supervised_contrastive": losses.get("supervised_contrastive"),
                    "total_loss": losses.get("total"),
                    "replay_multiplier": losses.get("replay_multiplier"),
                }
            )
            for target in history.get("per_target", []):
                target_class = target.get("per_class_f1_pct", {})
                target_history.append(
                    {
                        "stage": run["stage"],
                        "short_name": run["short_name"],
                        "corpus": run["corpus"],
                        "sequence": run["sequence"],
                        "seed": run["seed"],
                        "after_task": history["after_task"],
                        "task_index": target["task_index"],
                        "target": target["target"],
                        "accuracy": target["accuracy_pct"],
                        "macro_f1": target["macro_f1_pct"],
                        "weighted_f1": target["weighted_f1_pct"],
                        "macro_precision": target["macro_precision_pct"],
                        "macro_recall": target["macro_recall_pct"],
                        "favor_f1": target_class.get("FAVOR"),
                        "against_f1": target_class.get("AGAINST"),
                        "none_f1": target_class.get("NONE"),
                    }
                )
        for after_task_index, matrix_row in enumerate(result.get("matrix", []), start=1):
            for evaluated_task_index, value in enumerate(matrix_row, start=1):
                if value is None:
                    continue
                continual_matrix.append(
                    {
                        "stage": run["stage"],
                        "short_name": run["short_name"],
                        "corpus": run["corpus"],
                        "sequence": run["sequence"],
                        "seed": run["seed"],
                        "after_task": after_task_index,
                        "evaluated_task": evaluated_task_index,
                        "macro_f1": float(value) * 100.0,
                    }
                )
    return task_history, target_history, continual_matrix


def build_per_target_summary(target_history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    final_rows = []
    max_after_task: dict[tuple[int, str, str, int], int] = {}
    for row in target_history:
        key = (row["stage"], row["corpus"], row["sequence"], row["seed"])
        max_after_task[key] = max(max_after_task.get(key, 0), int(row["after_task"]))
    for row in target_history:
        key = (row["stage"], row["corpus"], row["sequence"], row["seed"])
        if int(row["after_task"]) == max_after_task[key]:
            final_rows.append(row)
    output = []
    for (stage, corpus, target), rows in sorted(
        group_rows(final_rows, ("stage", "corpus", "target")).items()
    ):
        row = {
            "stage": stage,
            "short_name": rows[0]["short_name"],
            "corpus": corpus,
            "target": target,
            "n_runs": len(rows),
            "n_seeds": len({item["seed"] for item in rows}),
        }
        for metric in (
            "accuracy",
            "macro_f1",
            "weighted_f1",
            "macro_precision",
            "macro_recall",
            *CLASS_METRICS,
        ):
            metric_mean, metric_sd = metric_stats(rows, metric)
            row[f"{metric}_mean"] = metric_mean
            row[f"{metric}_seed_sd"] = metric_sd
        output.append(row)
    return output


def build_efficiency_summary(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for (stage, corpus), rows in sorted(group_rows(runs, ("stage", "corpus")).items()):
        row = {
            "stage": stage,
            "short_name": rows[0]["short_name"],
            "corpus": corpus,
            "total_parameters": rows[0]["total_parameters"],
            "trainable_parameters": rows[0]["trainable_parameters"],
            "trainable_fraction_pct": rows[0]["trainable_fraction_pct"],
            "final_memory_size": rows[0]["memory_size"],
            "samples_per_task": rows[0]["samples_per_task"],
        }
        for metric in (
            "training_minutes",
            "peak_gpu_memory_allocated_gb",
            "peak_gpu_memory_reserved_gb",
        ):
            metric_mean, metric_sd = metric_stats(rows, metric)
            row[f"{metric}_mean"] = metric_mean
            row[f"{metric}_seed_sd"] = metric_sd
        output.append(row)
    return output


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_csv_value(value: str) -> Any:
    if value == "":
        return None
    if re.fullmatch(r"-?[0-9]+", value):
        return int(value)
    if re.fullmatch(r"-?(?:[0-9]+\.?[0-9]*|[0-9]*\.[0-9]+)(?:[eE][+-]?[0-9]+)?", value):
        return float(value)
    return value


def read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [
            {key: parse_csv_value(value) for key, value in row.items()}
            for row in csv.DictReader(handle)
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--snapshots", type=Path, help="Primary CSV archive directory")
    source.add_argument("--outputs", type=Path, help="New primary metrics.json run directory")
    parser.add_argument("--out", type=Path, default=Path("reproduced/primary-tables"))
    args = parser.parse_args()
    if args.snapshots:
        runs = read_csv(args.snapshots / "runs.csv")
        task_history = read_csv(args.snapshots / "task_history.csv")
        target_history = read_csv(args.snapshots / "target_history.csv")
        continual_matrix = read_csv(args.snapshots / "continual_matrix.csv")
    else:
        runs, raw = load_runs(args.outputs)
        task_history, target_history, continual_matrix = build_history_tables(raw)
    validate_design(runs)
    stage = build_stage_summary(runs)
    tables = {
        "runs.csv": runs,
        "task_history.csv": task_history,
        "target_history.csv": target_history,
        "continual_matrix.csv": continual_matrix,
        "seed_summary.csv": build_seed_summary(runs),
        "sequence_summary.csv": build_sequence_summary(runs),
        "stage_summary.csv": stage,
        "ablation_deltas.csv": build_ablation_deltas(runs),
        "per_class_summary.csv": build_per_class_summary(stage),
        "per_target_summary.csv": build_per_target_summary(target_history),
        "efficiency_summary.csv": build_efficiency_summary(runs),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(args.out / name, rows)
    print(f"Rebuilt {len(tables)} primary CSVs in {args.out}")


if __name__ == "__main__":
    main()
