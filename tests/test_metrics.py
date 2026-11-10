import pytest

from bird_stance.evaluation.metrics import classification_metrics, continual_summary


def test_classification_metrics() -> None:
    metrics = classification_metrics([0, 1, 2, 2], [0, 1, 2, 0])
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert 0.0 <= metrics["macro_f1"] <= 1.0


def test_continual_forgetting() -> None:
    matrix = [
        [0.80, None, None],
        [0.70, 0.75, None],
        [0.60, 0.70, 0.90],
    ]
    summary = continual_summary(matrix)
    assert summary["final_mean_target_macro_f1"] == pytest.approx((0.60 + 0.70 + 0.90) / 3)
    assert summary["average_forgetting"] == pytest.approx((0.20 + 0.05) / 2)
    assert summary["backward_transfer"] == pytest.approx((-0.20 - 0.05) / 2)
