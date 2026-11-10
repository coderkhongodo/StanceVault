from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


EXPECTED_SEQUENCES = {"s1", "s2", "s3"}
STAGES = (
    (1, "trace_s1_seqft", "sequential_finetuning"),
    (2, "trace_s2_target_fusion", "target_aware_fusion"),
    (3, "trace_s3_class_balance", "effective_number_class_balance"),
    (4, "trace_s4_lora", "frozen_backbone_lora_recipe"),
    (5, "trace_s5_balanced_replay", "balanced_episodic_replay"),
    (6, "trace_s6_derpp", "historical_logit_distillation"),
    (7, "trace_s7_contrastive_replay", "supervised_contrastive_replay"),
)
STAGE_BY_EXPERIMENT = {
    experiment: {"stage": stage, "component": component}
    for stage, experiment, component in STAGES
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build sequence-balanced and paired StanceVault ablation tables"
    )
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--out", default="outputs/trace_ablation.csv")
    return parser.parse_args()


def load_records(outputs: str | Path) -> list[dict[str, Any]]:
    records = []
    for path in Path(outputs).glob("*/metrics.json"):
        with path.open("r", encoding="utf-8") as handle:
            result = json.load(handle)
        experiment = result.get("experiment")
        if experiment not in STAGE_BY_EXPERIMENT:
            continue
        if result.get("protocol") != "paper_target_aware":
            raise ValueError(f"{path} is not a paper_target_aware run")
        records.append(result)
    return records


def _run_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for result in records:
        spec = STAGE_BY_EXPERIMENT[result["experiment"]]
        rows.append(
            {
                "stage": spec["stage"],
                "component": spec["component"],
                "experiment": result["experiment"],
                "corpus": result["corpus"],
                "sequence": result["sequence"],
                "seed": result["seed"],
                "macro_f1": result["summary"]["final_pooled_macro_f1_pct"],
                "forgetting": result["summary"]["average_forgetting_pct"],
            }
        )
    return pd.DataFrame(rows)


def ablation_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not records:
        raise FileNotFoundError("No completed StanceVault stage metrics.json runs")
    frame = _run_frame(records)
    rows: list[dict[str, Any]] = []
    for corpus in sorted(frame["corpus"].unique()):
        corpus_frame = frame[frame["corpus"] == corpus]
        previous: pd.DataFrame | None = None
        for stage, experiment, component in STAGES:
            current = corpus_frame[corpus_frame["experiment"] == experiment].copy()
            if current.empty:
                previous = None
                continue

            by_sequence = current.groupby("sequence", as_index=False)[
                ["macro_f1", "forgetting"]
            ].mean()
            observed_f1 = float(by_sequence["macro_f1"].mean())
            observed_forgetting = float(by_sequence["forgetting"].mean())

            aggregate_delta_f1 = None
            aggregate_delta_forgetting = None
            paired_delta_f1 = None
            paired_delta_f1_std = None
            paired_delta_forgetting = None
            paired_runs = 0
            if previous is not None:
                previous_by_sequence = previous.groupby("sequence", as_index=False)[
                    ["macro_f1", "forgetting"]
                ].mean()
                aggregate_delta_f1 = observed_f1 - float(
                    previous_by_sequence["macro_f1"].mean()
                )
                aggregate_delta_forgetting = observed_forgetting - float(
                    previous_by_sequence["forgetting"].mean()
                )
                paired = current.merge(
                    previous,
                    on=["corpus", "sequence", "seed"],
                    suffixes=("_current", "_previous"),
                )
                paired_runs = int(len(paired))
                if paired_runs:
                    f1_delta = paired["macro_f1_current"] - paired["macro_f1_previous"]
                    forgetting_delta = (
                        paired["forgetting_current"] - paired["forgetting_previous"]
                    )
                    paired_delta_f1 = float(f1_delta.mean())
                    paired_delta_f1_std = float(f1_delta.std(ddof=1)) if paired_runs > 1 else 0.0
                    paired_delta_forgetting = float(forgetting_delta.mean())

            sequences = set(current["sequence"].astype(str))
            seeds = sorted(int(seed) for seed in current["seed"].unique())
            rows.append(
                {
                    "stage": stage,
                    "component_added": component,
                    "experiment": experiment,
                    "corpus": corpus,
                    "runs": int(len(current)),
                    "sequences": ",".join(sorted(sequences)),
                    "seeds": ",".join(str(seed) for seed in seeds),
                    "complete_3_sequence_design": sequences == EXPECTED_SEQUENCES,
                    "macro_f1_sequence_balanced": observed_f1,
                    "forgetting_sequence_balanced": observed_forgetting,
                    "delta_previous_macro_f1": aggregate_delta_f1,
                    "delta_previous_forgetting": aggregate_delta_forgetting,
                    "paired_runs": paired_runs,
                    "paired_delta_macro_f1": paired_delta_f1,
                    "paired_delta_macro_f1_std": paired_delta_f1_std,
                    "paired_delta_forgetting": paired_delta_forgetting,
                }
            )
            previous = current
    return rows


def main() -> None:
    args = parse_args()
    rows = ablation_rows(load_records(args.outputs))
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows).sort_values(["corpus", "stage"])
    frame.to_csv(output, index=False)
    print(frame.to_string(index=False))
    incomplete = frame[~frame["complete_3_sequence_design"]]
    if not incomplete.empty:
        print("WARNING: incomplete s1/s2/s3 design; affected deltas are provisional.")


if __name__ == "__main__":
    main()
