from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate completed StanceVault runs")
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--out", default="outputs/summary.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = []
    for path in Path(args.outputs).glob("*/metrics.json"):
        with path.open("r", encoding="utf-8") as handle:
            result = json.load(handle)
        rows.append(
            {
                "run": path.parent.name,
                "experiment": result.get("experiment", path.parent.name.split("__", 1)[0]),
                "protocol": result["protocol"],
                "corpus": result["corpus"],
                "sequence": result["sequence"],
                "seed": result["seed"],
                **result["parameters"],
                **result.get("efficiency", {}),
                **result["summary"],
            }
        )
    if not rows:
        raise FileNotFoundError(f"No metrics.json files under {args.outputs}")
    frame = pd.DataFrame(rows).sort_values(["run", "corpus", "sequence", "seed"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    numeric_columns = [
        column for column in frame.select_dtypes(include="number").columns if column != "seed"
    ]
    group_keys = ["experiment", "protocol", "corpus"]
    grouped = frame.groupby(group_keys, as_index=False)[numeric_columns].mean()
    standard_deviations = (
        frame.groupby(group_keys, as_index=False)[numeric_columns]
        .std()
        .rename(columns={column: f"{column}_std" for column in numeric_columns})
    )
    counts = frame.groupby(group_keys).size().rename("runs").reset_index()
    grouped = grouped.merge(counts, on=group_keys, how="left")
    grouped = grouped.merge(standard_deviations, on=group_keys, how="left")
    grouped.to_csv(out.with_name(f"{out.stem}_grouped.csv"), index=False)
    print(grouped.to_string(index=False))


if __name__ == "__main__":
    main()
