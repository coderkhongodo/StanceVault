#!/usr/bin/env python3
"""Recompute the manuscript's post-hoc diagnostics from text-free archives.

Only the Python standard library is required. Inputs preserve the original
prediction/logit strings and run identities; the archived CSVs contain selected
rows needed by these analyses, not complete training or prediction histories.
Results are descriptive or conditional on the same nine crossed order/seed
cells. No model is fitted, selected, calibrated, or tuned by this script.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import itertools
import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
CORPORA = ("doc", "x")
ORDERS = ("s1", "s2", "s3")
SEEDS = (12, 13, 14)
CLASSES = ("favor", "against", "none")
PROBABILITY_METHODS = (
    "lora_er",
    "lora_anchor",
    "lora_anchor_only",
    "stancevault",
    "derpp_reservoir",
    "fullft_anchor",
    "seqft",
    "er_label_smoothing",
    "er_ce_1p5",
    "anchor_kl_t4",
    "anchor_current",
)
RETENTION_METHODS = (
    "stancevault",
    "derpp_reservoir",
    "lora_er",
    "lora_anchor",
    "fullft_anchor",
    "seqft",
)
RETENTION_PAIRS = (
    ("derpp_reservoir", "stancevault"),
    ("lora_er", "lora_anchor"),
    ("fullft_anchor", "stancevault"),
    ("seqft", "stancevault"),
)
FIRST_METHODS = ("lora_er", "lora_anchor", "lora_anchor_only")


def csv_rows(path: Path):
    """Prefer a gzip archive; accept an uncompressed CSV for fresh runs."""
    candidate = path if path.exists() else path.with_suffix(path.suffix + ".gz")
    opener = gzip.open if candidate.suffix == ".gz" else open
    with opener(candidate, "rt", encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def run_id(method, corpus, order, seed):
    return f"revision_{method}__{corpus}__{order}__seed{seed}"


def softmax(logits):
    offset = max(logits)
    exponentials = [math.exp(value - offset) for value in logits]
    denominator = sum(exponentials)
    return [value / denominator for value in exponentials]


def argmax(values):
    return max(range(3), key=values.__getitem__)


def average_or_none(values):
    return mean(values) if values else None


def paired_statistics(differences):
    """Conditional t8 interval and the exhaustive two-sided paired sign flip."""
    differences = [value for value in differences if value is not None]
    n = len(differences)
    center = mean(differences)
    interval = None
    if n == 9:
        half = 2.306004135204166 * stdev(differences) / math.sqrt(n)
        interval = [center - half, center + half]
    probability = (
        sum(
            abs(mean(sign * value for sign, value in zip(signs, differences)))
            >= abs(center) - 1e-12
            for signs in itertools.product((-1, 1), repeat=n)
        )
        / 2**n
    )
    return dict(n=n, mean=center, ci95=interval, p_exact_unadjusted=probability, deltas=differences)


def holm(rows, probability_key, destination_key):
    running = 0.0
    for rank, row in enumerate(sorted(rows, key=lambda item: item[probability_key])):
        running = max(running, min(1.0, (len(rows) - rank) * row[probability_key]))
        row[destination_key] = running


class Inputs:
    def __init__(self, runs, metrics, metadata):
        self.runs = runs
        self.metrics = metrics
        self._metrics = {}
        self.test_index = {}
        for row in csv_rows(metadata):
            key = row["corpus"], row["order"]
            identity = int(row["task_index"]), int(row["sample_index"])
            seen = row["normalized_text_in_any_train"].strip().lower() in (
                "true",
                "1",
                "yes",
            )
            index = self.test_index.setdefault(key, {})
            if identity in index:
                raise ValueError(f"Duplicate test metadata identity: {key} {identity}")
            index[identity] = int(row["label"]), seen

    def metrics_for(self, method, corpus, order, seed):
        identity = run_id(method, corpus, order, seed)
        if identity not in self._metrics:
            path = self.metrics / identity / "metrics.json"
            self._metrics[identity] = json.loads(path.read_text(encoding="utf-8"))
        return self._metrics[identity]

    def rows(self, method, corpus, order, seed, filename):
        return csv_rows(self.runs / run_id(method, corpus, order, seed) / filename)


def probability_quality(inputs):
    def score(observations):
        return dict(
            n=len(observations),
            **{
                key: mean(row[key] for row in observations)
                for key in ("brier", "nll", "confidence", "accuracy")
            },
        )

    cells = []
    for method, corpus, order, seed in itertools.product(
        PROBABILITY_METHODS, CORPORA, ORDERS, SEEDS
    ):
        final_stage = 8 if corpus == "doc" else 10
        index = inputs.test_index[corpus, order]
        all_test, old_test, clean_test, observed = [], [], [], set()
        for row in inputs.rows(method, corpus, order, seed, "predictions.csv"):
            if row["split"] != "test" or int(row["after_task"]) != final_stage:
                continue
            identity = int(row["task_index"]), int(row["sample_index"])
            label = int(row["label"])
            assert identity not in observed and identity in index
            assert label == index[identity][0]
            observed.add(identity)
            logits = [float(row["logit_" + name]) for name in CLASSES]
            probabilities = softmax(logits)
            offset = max(logits)
            observation = dict(
                brier=sum((value - (i == label)) ** 2 for i, value in enumerate(probabilities)),
                nll=math.log(sum(math.exp(value - offset) for value in logits))
                + offset
                - logits[label],
                confidence=max(probabilities),
                accuracy=argmax(probabilities) == label,
            )
            all_test.append(observation)
            if identity[0] < final_stage - 1:
                old_test.append(observation)
            if not index[identity][1]:
                clean_test.append(observation)
        assert observed == index.keys(), (method, corpus, order, seed)
        cells.append(
            dict(
                method=method,
                corpus=corpus,
                order=order,
                seed=seed,
                all_test=score(all_test),
                old_test=score(old_test),
                clean_test=score(clean_test),
            )
        )

    summary = []
    for method, corpus in itertools.product(PROBABILITY_METHODS, CORPORA):
        selected = [row for row in cells if (row["method"], row["corpus"]) == (method, corpus)]
        summary.append(
            dict(
                method=method,
                corpus=corpus,
                **{
                    subset: {
                        key: mean(row[subset][key] for row in selected)
                        for key in selected[0][subset]
                    }
                    for subset in ("all_test", "old_test", "clean_test")
                },
            )
        )

    index = {(row["method"], row["corpus"], row["order"], row["seed"]): row for row in cells}
    contrasts, control_contrasts = [], []
    for before in ("lora_er", "er_label_smoothing", "er_ce_1p5"):
        for corpus, metric in itertools.product(CORPORA, ("brier", "nll")):
            values = [
                index["lora_anchor", corpus, order, seed]["all_test"][metric]
                - index[before, corpus, order, seed]["all_test"][metric]
                for order, seed in itertools.product(ORDERS, SEEDS)
            ]
            stats = paired_statistics(values)
            item = dict(
                corpus=corpus,
                metric=metric,
                before=before,
                after="lora_anchor",
                mean=stats["mean"],
                ci=stats["ci95"],
                p_exact=stats["p_exact_unadjusted"],
                deltas=values,
            )
            (contrasts if before == "lora_er" else control_contrasts).append(item)
    holm(contrasts + control_contrasts, "p_exact", "p_holm_twelve_tests")
    clean_sensitivity = []
    for metric in ("brier", "nll"):
        values = [
            index["lora_anchor", "doc", order, seed]["clean_test"][metric]
            - index["lora_er", "doc", order, seed]["clean_test"][metric]
            for order, seed in itertools.product(ORDERS, SEEDS)
        ]
        stats = paired_statistics(values)
        clean_sensitivity.append(
            dict(
                corpus="doc",
                slice="clean_test",
                n=4918,
                metric=metric,
                mean=stats["mean"],
                ci=stats["ci95"],
                p_exact_unadjusted=stats["p_exact_unadjusted"],
                deltas=values,
            )
        )
    return dict(
        caveats=[
            "Post-hoc raw proper scores; no calibration or test-set tuning.",
            "Brier sums three squared class errors; NLL uses natural logarithms.",
            "Twelve-test Holm family: three controls, two corpora, two scores.",
            "Clean ConDoc sensitivity is descriptive and separately unadjusted.",
            "Nine crossed order/seed cells do not represent nine independent streams.",
        ],
        cells=cells,
        summary=summary,
        contrasts=contrasts,
        control_contrasts=control_contrasts,
        clean_sensitivity=clean_sensitivity,
    )


def first_target_mechanism(inputs):
    cells, checks, paired = [], [], []
    for corpus, order, seed in itertools.product(CORPORA, ORDERS, SEEDS):
        final_stage = 8 if corpus == "doc" else 10
        snapshots, selected = {}, {}
        for method in FIRST_METHODS:
            metrics = inputs.metrics_for(method, corpus, order, seed)
            first, final = {}, {}
            for row in inputs.rows(method, corpus, order, seed, "memory_diagnostics.csv"):
                if int(row["task_index"]) != 0:
                    continue
                identity = int(row["sample_index"])
                teacher = tuple(float(row["stored_logit_" + name]) for name in CLASSES)
                if int(row["after_task"]) == 1:
                    first[identity] = int(row["label"]), teacher
                if int(row["after_task"]) == final_stage:
                    final[identity] = int(row["label"]), teacher
            assert first == final, (method, corpus, order, seed)
            snapshots[method] = first
            counts = dict(
                n=0,
                teacher_wrong=0,
                teacher_wrong_corrected=0,
                teacher_right=0,
                teacher_right_broken=0,
                final_correct=0,
            )
            for row in inputs.rows(method, corpus, order, seed, "predictions.csv"):
                if (
                    int(row["after_task"]) != final_stage
                    or int(row["task_index"]) != 0
                    or row["split"] != "train_final"
                ):
                    continue
                identity = int(row["sample_index"])
                if identity not in first:
                    continue
                label, teacher = first[identity]
                assert int(row["label"]) == label
                teacher_correct = argmax(teacher) == label
                student_correct = int(row["prediction"]) == label
                counts["n"] += 1
                counts["teacher_wrong"] += not teacher_correct
                counts["teacher_right"] += teacher_correct
                counts["final_correct"] += student_correct
                counts["teacher_wrong_corrected"] += not teacher_correct and student_correct
                counts["teacher_right_broken"] += teacher_correct and not student_correct
            assert counts["n"] == 64, (method, corpus, order, seed)
            item = dict(
                method=method,
                corpus=corpus,
                order=order,
                seed=seed,
                target=metrics["history"][0]["per_target"][0]["target"],
                first_best_epoch=metrics["history"][0]["best_epoch"],
                first_test_f1=100 * metrics["matrix"][0][0],
                final_test_f1=100 * metrics["matrix"][-1][0],
                **counts,
                teacher_correction_rate=counts["teacher_wrong_corrected"] / counts["teacher_wrong"]
                if counts["teacher_wrong"]
                else None,
                final_memory_accuracy=counts["final_correct"] / counts["n"],
            )
            cells.append(item)
            selected[method] = item
        identical = (
            snapshots["lora_er"] == snapshots["lora_anchor"] == snapshots["lora_anchor_only"]
        )
        assert identical, (corpus, order, seed)
        checks.append(
            dict(
                corpus=corpus,
                order=order,
                seed=seed,
                identical_teacher_records_and_logits=identical,
                counts={method: len(snapshots[method]) for method in FIRST_METHODS},
            )
        )
        for before, after in (("lora_er", "lora_anchor"), ("lora_anchor_only", "lora_anchor")):
            paired.append(
                dict(
                    corpus=corpus,
                    order=order,
                    seed=seed,
                    before=before,
                    after=after,
                    **{
                        key: selected[after][key] - selected[before][key]
                        for key in (
                            "final_test_f1",
                            "final_memory_accuracy",
                            "teacher_wrong_corrected",
                        )
                    },
                )
            )
    summary = []
    for corpus, method in itertools.product(CORPORA, FIRST_METHODS):
        selected = [row for row in cells if (row["corpus"], row["method"]) == (corpus, method)]
        wrong = sum(row["teacher_wrong"] for row in selected)
        corrected = sum(row["teacher_wrong_corrected"] for row in selected)
        summary.append(
            dict(
                corpus=corpus,
                method=method,
                n_records=sum(row["n"] for row in selected),
                teacher_wrong=wrong,
                teacher_wrong_corrected=corrected,
                pooled_teacher_correction_rate=corrected / wrong,
                teacher_right_broken=sum(row["teacher_right_broken"] for row in selected),
                **{
                    key: mean(row[key] for row in selected)
                    for key in ("first_test_f1", "final_test_f1", "final_memory_accuracy")
                },
            )
        )
    return dict(
        caveats=[
            "Repeated TRAIN-memory observations, not independent heldout evidence.",
            "Identical first-target identities and stored teachers are verified exactly.",
            "Correction and stabilization roles do not establish superadditive synergy.",
        ],
        identical_checks=checks,
        cells=cells,
        summary=summary,
        paired_cells=paired,
    )


def geometry(inputs):
    cells = []
    for corpus, order, seed in itertools.product(CORPORA, ORDERS, SEEDS):
        final_stage = 8 if corpus == "doc" else 10
        memory = {}
        for row in inputs.rows("lora_anchor", corpus, order, seed, "memory_diagnostics.csv"):
            if (
                int(row["after_task"]) == final_stage
                and int(row["task_index"]) < final_stage - 1
                and int(row["ce_draws"]) + int(row["kd_draws"]) > 0
            ):
                memory[int(row["task_index"]), int(row["sample_index"])] = row
        records = []
        for row in inputs.rows("lora_anchor", corpus, order, seed, "predictions.csv"):
            if row["split"] != "train_final" or int(row["after_task"]) != final_stage:
                continue
            identity = int(row["task_index"]), int(row["sample_index"])
            if identity not in memory:
                continue
            stored = memory[identity]
            label = int(row["label"])
            assert label == int(stored["label"])
            student = [float(row["logit_" + name]) for name in CLASSES]
            teacher = [float(stored["stored_logit_" + name]) for name in CLASSES]
            residual = [a - b for a, b in zip(student, teacher)]
            common = mean(residual) ** 2
            centered = mean((value - mean(residual)) ** 2 for value in residual)
            total = mean(value**2 for value in residual)
            assert abs(total - common - centered) < 1e-7
            records.append(dict(total=total, common=common, centered=centered))
        assert len(records) == len(memory)
        cells.append(
            dict(
                method="lora_anchor",
                corpus=corpus,
                order=order,
                seed=seed,
                n=len(records),
                mse=mean(row["total"] for row in records),
                common_mse=mean(row["common"] for row in records),
                centered_mse=mean(row["centered"] for row in records),
                common_mse_share=sum(row["common"] for row in records)
                / sum(row["total"] for row in records),
            )
        )
    summary = []
    for corpus in CORPORA:
        selected = [row for row in cells if row["corpus"] == corpus]
        summary.append(
            dict(
                method="lora_anchor",
                corpus=corpus,
                **{
                    key: mean(row[key] for row in selected)
                    for key in ("n", "mse", "common_mse", "centered_mse", "common_mse_share")
                },
            )
        )
    return dict(
        caveats=[
            "Final-resident, replayed TRAIN records only; final target is excluded.",
            "Mean per-run residual shares do not identify training-gradient contributions.",
            "The supplementary CE-plus-anchoring configuration corresponds to the Stage-6 loss recipe.",
        ],
        cells=cells,
        summary=summary,
    )


def retention_summary(examples, identities):
    n = len(identities)
    acquired = sum(examples[key][0] == examples[key][1] for key in identities)
    retained = sum(examples[key][0] == examples[key][1] == examples[key][2] for key in identities)
    recovered = sum(
        examples[key][0] != examples[key][1] and examples[key][0] == examples[key][2]
        for key in identities
    )
    forgotten = acquired - retained
    return dict(
        n=n,
        acquired_correct=acquired,
        retained_correct=retained,
        forgotten=forgotten,
        recovered=recovered,
        final_correct=retained + recovered,
        acquisition_accuracy_pct=100 * acquired / n if n else None,
        final_accuracy_pct=100 * (retained + recovered) / n if n else None,
        conditional_forgetting_pct=100 * forgotten / acquired if acquired else None,
        conditional_retention_pct=100 * retained / acquired if acquired else None,
        conditional_recovery_pct=100 * recovered / (n - acquired) if n > acquired else None,
        net_accuracy_change_points=100 * (recovered - forgotten) / n if n else None,
    )


def heldout_retention(inputs):
    cells, common, verification = [], [], []
    for corpus, order, seed in itertools.product(CORPORA, ORDERS, SEEDS):
        predictions, first_logits = {}, {}
        target_names = None
        for method in RETENTION_METHODS:
            metrics = inputs.metrics_for(method, corpus, order, seed)
            final_stage = len(metrics["matrix"])
            names = [row["target"] for row in metrics["history"][-1]["per_target"]]
            if target_names is None:
                target_names = names
            assert target_names == names
            acquisition, final, first = {}, {}, {}
            for row in inputs.rows(method, corpus, order, seed, "predictions.csv"):
                if row["split"] != "test":
                    continue
                target, after = int(row["task_index"]), int(row["after_task"])
                identity = target, int(row["sample_index"])
                label, prediction = int(row["label"]), int(row["prediction"])
                if after == target + 1:
                    assert identity not in acquisition
                    acquisition[identity] = label, prediction
                if after == final_stage:
                    assert identity not in final
                    final[identity] = label, prediction
                if after == 1 and target == 0:
                    first[identity[1]] = (
                        label,
                        prediction,
                        *[row["logit_" + name] for name in CLASSES],
                    )
            assert acquisition.keys() == final.keys()
            assert all(label == final[key][0] for key, (label, _) in acquisition.items())
            predictions[method] = {
                key: (label, prediction, final[key][1])
                for key, (label, prediction) in acquisition.items()
            }
            first_logits[method] = first
            old = [key for key in acquisition if key[0] < final_stage - 1]
            groups = dict(all_old=old, first_target=[key for key in old if key[0] == 0])
            if corpus == "x":
                groups["Atheism"] = [key for key in old if names[key[0]] == "Atheism"]
                groups["old_except_Atheism"] = [key for key in old if names[key[0]] != "Atheism"]
            for group, identities in groups.items():
                cells.append(
                    dict(
                        method=method,
                        corpus=corpus,
                        order=order,
                        seed=seed,
                        group=group,
                        **retention_summary(predictions[method], identities),
                    )
                )
        before, after = first_logits["lora_er"], first_logits["lora_anchor"]
        assert before.keys() == after.keys()
        item = dict(
            corpus=corpus,
            order=order,
            seed=seed,
            first_target=names[0],
            n=len(before),
            label_mismatch_count=sum(before[key][0] != after[key][0] for key in before),
            acquisition_prediction_mismatch_count=sum(
                before[key][1] != after[key][1] for key in before
            ),
            acquisition_logit_string_mismatch_count=sum(
                before[key][2:] != after[key][2:] for key in before
            ),
            er_best_epoch=inputs.metrics_for("lora_er", corpus, order, seed)["history"][0][
                "best_epoch"
            ],
            anchor_best_epoch=inputs.metrics_for("lora_anchor", corpus, order, seed)["history"][0][
                "best_epoch"
            ],
        )
        assert item["label_mismatch_count"] == 0
        assert item["acquisition_prediction_mismatch_count"] == 0
        assert item["acquisition_logit_string_mismatch_count"] == 0
        verification.append(item)
        for before, after in RETENTION_PAIRS:
            b, a = predictions[before], predictions[after]
            assert b.keys() == a.keys() and all(a[key][0] == b[key][0] for key in a)
            for group, identities in groups.items():
                for initial in ("both_acquisition_correct", "both_acquisition_wrong"):
                    if initial == "both_acquisition_correct":
                        cohort = [
                            key
                            for key in identities
                            if a[key][0] == a[key][1] and b[key][0] == b[key][1]
                        ]
                    else:
                        cohort = [
                            key
                            for key in identities
                            if a[key][0] != a[key][1] and b[key][0] != b[key][1]
                        ]
                    n = len(cohort)
                    ca = sum(a[key][0] == a[key][2] for key in cohort)
                    cb = sum(b[key][0] == b[key][2] for key in cohort)
                    common.append(
                        dict(
                            before=before,
                            after=after,
                            corpus=corpus,
                            order=order,
                            seed=seed,
                            group=group,
                            initial_type=initial,
                            n=n,
                            after_final_correct=ca,
                            before_final_correct=cb,
                            after_final_correct_pct=100 * ca / n if n else None,
                            before_final_correct_pct=100 * cb / n if n else None,
                            difference_final_correct_points=100 * (ca - cb) / n if n else None,
                        )
                    )
    summary = []
    rates = (
        "acquisition_accuracy_pct",
        "final_accuracy_pct",
        "conditional_forgetting_pct",
        "conditional_retention_pct",
        "conditional_recovery_pct",
        "net_accuracy_change_points",
    )
    for method, corpus, group in itertools.product(
        RETENTION_METHODS, CORPORA, ("all_old", "first_target", "Atheism", "old_except_Atheism")
    ):
        selected = [
            row
            for row in cells
            if (row["method"], row["corpus"], row["group"]) == (method, corpus, group)
        ]
        if selected:
            summary.append(
                dict(
                    method=method,
                    corpus=corpus,
                    group=group,
                    n_runs=len(selected),
                    n_mean=mean(row["n"] for row in selected),
                    **{
                        key: average_or_none([row[key] for row in selected if row[key] is not None])
                        for key in rates
                    },
                )
            )
    common_summary = []
    for (before, after), corpus, group, initial in itertools.product(
        RETENTION_PAIRS,
        CORPORA,
        ("all_old", "first_target", "Atheism", "old_except_Atheism"),
        ("both_acquisition_correct", "both_acquisition_wrong"),
    ):
        selected = [
            row
            for row in common
            if (row["before"], row["after"], row["corpus"], row["group"], row["initial_type"])
            == (before, after, corpus, group, initial)
        ]
        if not selected:
            continue
        common_summary.append(
            dict(
                before=before,
                after=after,
                corpus=corpus,
                group=group,
                initial_type=initial,
                n_mean=mean(row["n"] for row in selected),
                before_final_correct_pct=average_or_none(
                    [
                        row["before_final_correct_pct"]
                        for row in selected
                        if row["before_final_correct_pct"] is not None
                    ]
                ),
                after_final_correct_pct=average_or_none(
                    [
                        row["after_final_correct_pct"]
                        for row in selected
                        if row["after_final_correct_pct"] is not None
                    ]
                ),
                difference=paired_statistics(
                    [row["difference_final_correct_points"] for row in selected]
                ),
            )
        )
    first_results = [
        dict(row, difference=dict(row["difference"]))
        for row in common_summary
        if row["before"] == "lora_er"
        and row["after"] == "lora_anchor"
        and row["group"] == "first_target"
    ]
    assert len(first_results) == 4
    running = 0.0
    for rank, row in enumerate(
        sorted(first_results, key=lambda item: item["difference"]["p_exact_unadjusted"])
    ):
        running = max(running, min(1.0, (4 - rank) * row["difference"]["p_exact_unadjusted"]))
        row["p_holm_four_exploratory_tests"] = running
    return dict(
        caveats=[
            "Heldout accuracy-based correctness retention; this is not Macro-F1 forgetting.",
            "Method-specific acquired-correct sets differ; common cohorts are descriptive.",
            "The four first-target tests form an exploratory post-hoc Holm family.",
            "Other subgroup statistics are unadjusted; nine cells reuse three orders and seeds.",
        ],
        cells=cells,
        summary=summary,
        common_acquisition_cells=common,
        common_acquisition_summary=common_summary,
    ), dict(
        status="posthoc_first_target_only_mechanism_diagnostic",
        verification=verification,
        all_predictions_identical=True,
        all_logits_identical=True,
        results=first_results,
    )


def confusion_score(matrix):
    support = [sum(row) for row in matrix]
    predicted = [sum(row[index] for row in matrix) for index in range(3)]
    scores = [
        2 * matrix[index][index] / (support[index] + predicted[index])
        if support[index] + predicted[index]
        else 0
        for index in range(3)
    ]
    n = sum(support)
    return dict(
        n=n,
        macro_f1=100 * sum(scores) / 3,
        accuracy=100 * sum(matrix[index][index] for index in range(3)) / n,
        support=support,
        predicted_counts=predicted,
        per_class_f1=[100 * value for value in scores],
        confusion_matrix=matrix,
    )


def clean_and_pooled_retention(inputs):
    """Use common test identities to separate target-average and pooled F1."""
    methods = ("stancevault", "derpp_reservoir", "fullft_anchor", "seqft")
    cells, clean_cells = [], []
    for method, corpus, order, seed in itertools.product(methods, CORPORA, ORDERS, SEEDS):
        metrics = inputs.metrics_for(method, corpus, order, seed)
        final_stage = len(metrics["matrix"])
        matrices = {name: [[0] * 3 for _ in range(3)] for name in ("all", "old", "last", "clean")}
        for row in inputs.rows(method, corpus, order, seed, "predictions.csv"):
            if row["split"] != "test" or int(row["after_task"]) != final_stage:
                continue
            identity = int(row["task_index"]), int(row["sample_index"])
            label, prediction = int(row["label"]), int(row["prediction"])
            assert label == inputs.test_index[corpus, order][identity][0]
            matrices["all"][label][prediction] += 1
            matrices["last" if identity[0] == final_stage - 1 else "old"][label][prediction] += 1
            if not inputs.test_index[corpus, order][identity][1]:
                matrices["clean"][label][prediction] += 1
        scores = {name: confusion_score(matrix) for name, matrix in matrices.items()}
        assert (
            abs(scores["all"]["macro_f1"] - metrics["summary"]["final_pooled_macro_f1_pct"]) < 1e-10
        )
        if method != "seqft":
            cells.append(
                dict(
                    method=method,
                    corpus=corpus,
                    order=order,
                    seed=seed,
                    last_target=metrics["history"][-1]["per_target"][-1]["target"],
                    old_unweighted_mean_f1=100 * mean(metrics["matrix"][-1][:-1]),
                    **{
                        name + "_" + key: value
                        for name in ("all", "old", "last")
                        for key, value in scores[name].items()
                    },
                )
            )
        if method in ("seqft", "stancevault"):
            clean_cells.append(
                dict(method=method, corpus=corpus, order=order, seed=seed, **scores["clean"])
            )
    summary, contrasts = [], []
    for method, corpus in itertools.product(methods[:3], CORPORA):
        selected = [row for row in cells if (row["method"], row["corpus"]) == (method, corpus)]
        metrics = (
            "all_macro_f1",
            "old_macro_f1",
            "last_macro_f1",
            "old_n",
            "last_n",
            "old_unweighted_mean_f1",
        )
        summary.append(
            dict(
                method=method,
                corpus=corpus,
                n_cells=len(selected),
                **{key + "_mean": mean(row[key] for row in selected) for key in metrics},
                by_order={
                    order: {
                        key: mean(row[key] for row in selected if row["order"] == order)
                        for key in metrics[:-1]
                    }
                    for order in ORDERS
                },
            )
        )
    for corpus, comparator, metric in itertools.product(
        CORPORA,
        ("derpp_reservoir", "fullft_anchor"),
        ("all_macro_f1", "old_macro_f1", "last_macro_f1", "old_unweighted_mean_f1"),
    ):
        before = {
            (row["order"], row["seed"]): row
            for row in cells
            if row["method"] == comparator and row["corpus"] == corpus
        }
        after = {
            (row["order"], row["seed"]): row
            for row in cells
            if row["method"] == "stancevault" and row["corpus"] == corpus
        }
        differences = {key: after[key][metric] - before[key][metric] for key in after}
        stats = paired_statistics(list(differences.values()))
        contrasts.append(
            dict(
                corpus=corpus,
                comparator=comparator,
                metric=metric,
                sv_minus_comparator=stats["mean"],
                conditional_t_ci_low=stats["ci95"][0],
                conditional_t_ci_high=stats["ci95"][1],
                unadjusted_exact_signflip_p=stats["p_exact_unadjusted"],
                by_order={
                    order: mean(value for key, value in differences.items() if key[0] == order)
                    for order in ORDERS
                },
                cell_deltas=[
                    dict(order=key[0], seed=key[1], delta=value)
                    for key, value in differences.items()
                ],
            )
        )
    clean_contrasts = []
    for corpus in CORPORA:
        before = {
            (row["order"], row["seed"]): row
            for row in clean_cells
            if row["method"] == "seqft" and row["corpus"] == corpus
        }
        after = {
            (row["order"], row["seed"]): row
            for row in clean_cells
            if row["method"] == "stancevault" and row["corpus"] == corpus
        }
        clean_contrasts.append(
            dict(
                corpus=corpus,
                before="seqft",
                after="stancevault",
                subset="normalized_text_never_in_any_train",
                n_mean=mean(row["n"] for row in after.values()),
                **paired_statistics(
                    [after[key]["macro_f1"] - before[key]["macro_f1"] for key in after]
                ),
            )
        )
    return dict(
        caveats=[
            "Pooled old-example F1 and unweighted target F1 are different evaluation units.",
            "Pooled F1 is nonlinear and is not an average of old/last subset F1.",
            "Post-hoc conditional intervals and sign-flip tests here are unadjusted.",
        ],
        cells=cells,
        summary=summary,
        paired=contrasts,
    ), dict(
        caveats=[
            "Normalized-text overlap removal is a sensitivity analysis of the released split.",
            "Text-free metadata fixes the subset; this is not independent-domain validation.",
            "Intervals and tests are conditional on nine crossed cells and unadjusted.",
        ],
        cells=clean_cells,
        paired=clean_contrasts,
    )


def metrics_only_diagnostics(inputs):
    teachers = []
    for method, corpus, order, seed in itertools.product(
        (
            "lora_anchor",
            "stancevault",
            "seqft_checkpoint_random",
            "seqft_trajectory_quota",
            "derpp_reservoir",
        ),
        CORPORA,
        ORDERS,
        SEEDS,
    ):
        metrics = inputs.metrics_for(method, corpus, order, seed)
        teachers.append(
            dict(
                method=method,
                corpus=corpus,
                sequence=order,
                seed=seed,
                teacher_diagnostics=metrics["memory"]["teacher_diagnostics"],
            )
        )
    profiles = []
    for method, corpus in itertools.product(
        ("seqft", "seqft_er_balanced", "derpp_reservoir", "stancevault"), CORPORA
    ):
        cells = []
        for order, seed in itertools.product(ORDERS, SEEDS):
            matrix = inputs.metrics_for(method, corpus, order, seed)["matrix"]
            final_stage = len(matrix)
            acquisition = mean(100 * matrix[index][index] for index in range(final_stage - 1))
            peak = mean(
                100 * max(matrix[stage][index] for stage in range(index, final_stage - 1))
                for index in range(final_stage - 1)
            )
            final = 100 * mean(matrix[-1][:-1])
            cells.append(
                dict(
                    old_acquisition=acquisition,
                    old_pre_final_peak=peak,
                    old_final=final,
                    forgetting=peak - final,
                )
            )
        profiles.append(
            dict(
                method=method,
                corpus=corpus,
                n_cells=len(cells),
                **{key: mean(row[key] for row in cells) for key in cells[0]},
            )
        )
    descriptors = []
    for method, corpus, order, seed in itertools.product(
        ("seqft", "stancevault"), CORPORA, ORDERS, SEEDS
    ):
        metrics = inputs.metrics_for(method, corpus, order, seed)
        future = [
            entry for history in metrics["history"] for entry in history.get("unseen_targets", [])
        ]
        masked = metrics.get("masked_target_diagnostic", [])
        descriptors.append(
            dict(
                method=method,
                corpus=corpus,
                order=order,
                seed=seed,
                masked_target_mean_macro_f1=100 * mean(row["macro_f1"] for row in masked)
                if masked
                else None,
                future_target_history_mean=100 * mean(row["macro_f1"] for row in future)
                if future
                else None,
                future_target_gain_over_initial_mean=100
                * mean(row["gain_over_initial_macro_f1"] for row in future)
                if future
                else None,
            )
        )
    return (
        teachers,
        profiles,
        dict(
            caveats=[
                "Masked-target means average per-target F1; they are not pooled F1.",
                "Future-target cells repeat examples across checkpoints and share crossed factors.",
                "Masking is an input perturbation; future-target prediction is not domain-shift validation.",
            ],
            cells=descriptors,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "results/diagnostics/runs")
    parser.add_argument("--metrics", type=Path, default=ROOT / "results/supplementary/runs")
    parser.add_argument(
        "--metadata", type=Path, default=ROOT / "results/diagnostics/test_metadata.csv"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "reproduced/diagnostics")
    args = parser.parse_args()
    inputs = Inputs(args.runs, args.metrics, args.metadata)
    args.out.mkdir(parents=True, exist_ok=True)
    outputs = {
        "probability_quality.json": probability_quality(inputs),
        "first_target_mechanism.json": first_target_mechanism(inputs),
        "logit_geometry.json": geometry(inputs),
    }
    heldout, first = heldout_retention(inputs)
    outputs["heldout_example_retention.json"] = heldout
    outputs["first_target_anchor_retention.json"] = first
    pooled, clean = clean_and_pooled_retention(inputs)
    outputs["tradeoff_pooled_retention.json"] = pooled
    outputs["clean_text_sensitivity.json"] = clean
    teachers, profiles, descriptors = metrics_only_diagnostics(inputs)
    outputs["teacher_diagnostics.json"] = teachers
    outputs["input_dependence_descriptors.json"] = descriptors
    for filename, result in outputs.items():
        (args.out / filename).write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    with (args.out / "old_target_profiles.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(profiles[0]))
        writer.writeheader()
        writer.writerows(profiles)
    print(f"Recomputed {len(outputs)} diagnostic files in {args.out}")
    for row in outputs["first_target_mechanism.json"]["summary"]:
        if row["method"] in ("lora_anchor", "lora_anchor_only"):
            print(
                f"{row['corpus']} {row['method']}: corrected "
                f"{row['teacher_wrong_corrected']}/{row['teacher_wrong']} teacher-error observations"
            )


if __name__ == "__main__":
    main()
