from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def classification_metrics(
    labels: list[int] | np.ndarray, predictions: list[int] | np.ndarray
) -> dict[str, Any]:
    y_true = np.asarray(labels, dtype=np.int64)
    y_pred = np.asarray(predictions, dtype=np.int64)
    if y_true.size == 0:
        return {
            "accuracy": float("nan"),
            "macro_f1": float("nan"),
            "weighted_f1": float("nan"),
            "macro_precision": float("nan"),
            "macro_recall": float("nan"),
            "per_class_f1": {},
        }
    per_class = f1_score(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        average=None,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class_f1": {
            label: float(score)
            for label, score in zip(("FAVOR", "AGAINST", "NONE"), per_class, strict=True)
        },
    }


def continual_summary(matrix: list[list[float | None]]) -> dict[str, float]:
    values = np.asarray(
        [[np.nan if value is None else value for value in row] for row in matrix],
        dtype=np.float64,
    )
    if values.size == 0:
        return {
            "final_mean_target_macro_f1": float("nan"),
            "average_forgetting": float("nan"),
            "backward_transfer": float("nan"),
        }
    final_index = values.shape[0] - 1
    final = values[final_index]
    learned = np.flatnonzero(~np.isnan(final))
    final_mean = float(np.nanmean(final)) if learned.size else float("nan")
    forgetting_terms = []
    bwt_terms = []
    for task_index in learned:
        if task_index >= final_index:
            continue
        history = values[task_index:final_index, task_index]
        if np.all(np.isnan(history)):
            continue
        forgetting_terms.append(float(np.nanmax(history) - final[task_index]))
        diagonal = values[task_index, task_index]
        if not np.isnan(diagonal):
            bwt_terms.append(float(final[task_index] - diagonal))
    return {
        "final_mean_target_macro_f1": final_mean,
        "average_forgetting": float(np.mean(forgetting_terms)) if forgetting_terms else 0.0,
        "backward_transfer": float(np.mean(bwt_terms)) if bwt_terms else 0.0,
    }


def percentage_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    converted = dict(metrics)
    for key in (
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "macro_precision",
        "macro_recall",
        "final_mean_target_macro_f1",
        "average_forgetting",
        "backward_transfer",
    ):
        if key in converted and isinstance(converted[key], (float, int)):
            converted[f"{key}_pct"] = float(converted[key]) * 100.0
    if "per_class_f1" in converted:
        converted["per_class_f1_pct"] = {
            label: float(score) * 100.0 for label, score in converted["per_class_f1"].items()
        }
    return converted
