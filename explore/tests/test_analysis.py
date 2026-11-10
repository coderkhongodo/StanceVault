"""Numerical and pairing checks for reviewer-requested retrospective analyses."""

import pytest

from explore.analysis import (
    METRICS,
    build_pairs,
    exact_sign_flip,
    holm_adjust,
    paired_stats,
    reconstruct_continual,
    unique_index,
)


def test_sign_flip_is_exact_two_sided_and_includes_ties():
    assert exact_sign_flip([1, 1, 1]) == 0.25
    assert exact_sign_flip([-1, -1, -1]) == 0.25
    assert exact_sign_flip([0, 0, 0]) == 1
    assert exact_sign_flip([1, -1]) == 1


def test_student_interval_uses_paired_difference_sd():
    stats = paired_stats([1, 2, 3])
    assert stats["mean"] == 2
    assert stats["sd"] == 1
    assert stats["ci_low"] == pytest.approx(-0.4841377117)
    assert stats["ci_high"] == pytest.approx(4.4841377117)


def test_holm_is_monotonic_in_rank_and_preserves_original_order():
    assert holm_adjust([0.04, 0.001, 0.03]) == pytest.approx([0.06, 0.003, 0.06])


def test_pairing_refuses_duplicates_and_unmatched_cells():
    with pytest.raises(ValueError, match="Duplicate"):
        unique_index([{"id": 1}, {"id": 1}], ("id",))
    records = []
    for stage, seed in ((4, 12), (5, 13)):
        records.append({
            "stage": stage, "corpus": "doc", "sequence": "s1", "seed": seed,
            **{metric: 1.0 for metric in METRICS},
        })
    with pytest.raises(ValueError, match="Unmatched pairs"):
        build_pairs(records, ((4, 5),))


def test_forgetting_uses_prefinal_max_and_does_not_clip_positive_transfer():
    rows = [
        {"after_task": 1, "evaluated_task": 1, "macro_f1": 70.0},
        {"after_task": 2, "evaluated_task": 1, "macro_f1": 80.0},
        {"after_task": 2, "evaluated_task": 2, "macro_f1": 60.0},
        {"after_task": 3, "evaluated_task": 1, "macro_f1": 75.0},
        {"after_task": 3, "evaluated_task": 2, "macro_f1": 70.0},
        {"after_task": 3, "evaluated_task": 3, "macro_f1": 90.0},
    ]
    stats = reconstruct_continual(rows)
    # Task 1 forgets 5 points; task 2 improves by 10. The last task is excluded.
    assert stats["forgetting"] == -2.5
    assert stats["bwt"] == 7.5
    assert stats["mean_target_macro_f1"] == pytest.approx(235 / 3)
    assert stats["mean_diagonal_f1"] == pytest.approx(220 / 3)
    with pytest.raises(ValueError, match="lower-triangular"):
        reconstruct_continual(rows[1:])
