import numpy as np
import pytest

from quantlyra.machine_learning import MLTaskType
from quantlyra.machine_learning.evaluation import (
    calculate_confusion_matrix,
    calculate_metrics,
)


def test_regression_metrics():
    metrics = calculate_metrics(
        y_true=[100, 200, 300],
        predictions=[110, 190, 310],
        task_type=MLTaskType.REGRESSION,
    )

    assert metrics["mae"] == pytest.approx(10)
    assert metrics["rmse"] == pytest.approx(10)
    assert metrics["r2"] == pytest.approx(0.985)


def test_classification_metrics():
    metrics = calculate_metrics(
        y_true=["yes", "no", "yes", "no"],
        predictions=["yes", "no", "no", "no"],
        task_type=MLTaskType.CLASSIFICATION,
    )

    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["precision_macro"] == pytest.approx(0.8333333333)
    assert metrics["recall_macro"] == pytest.approx(0.75)
    assert metrics["f1_macro"] == pytest.approx(0.7333333333)


def test_confusion_matrix():
    result = calculate_confusion_matrix(
        y_true=["cat", "dog", "cat", "dog"],
        predictions=["cat", "cat", "cat", "dog"],
        task_type=MLTaskType.CLASSIFICATION,
    )

    assert result == {
        "labels": ["cat", "dog"],
        "matrix": [
            [2, 0],
            [1, 1],
        ],
    }


def test_confusion_matrix_includes_predicted_classes():
    result = calculate_confusion_matrix(
        y_true=["cat", "cat", "cat"],
        predictions=["cat", "dog", "cat"],
        task_type=MLTaskType.CLASSIFICATION,
    )

    assert result["labels"] == ["cat", "dog"]
    assert result["matrix"] == [
        [2, 1],
        [0, 0],
    ]


def test_confusion_matrix_rejects_regression():
    with pytest.raises(ValueError):
        calculate_confusion_matrix(
            y_true=[1, 2, 3],
            predictions=[1, 2, 3],
            task_type=MLTaskType.REGRESSION,
        )


def test_metrics_reject_different_lengths():
    with pytest.raises(ValueError):
        calculate_metrics(
            y_true=[1, 2, 3],
            predictions=[1, 2],
            task_type=MLTaskType.REGRESSION,
        )


def test_metrics_reject_empty_targets():
    with pytest.raises(ValueError):
        calculate_metrics(
            y_true=[],
            predictions=[],
            task_type=MLTaskType.REGRESSION,
        )


def test_metrics_reject_multidimensional_arrays():
    with pytest.raises(ValueError):
        calculate_metrics(
            y_true=np.array([[1], [2], [3]]),
            predictions=np.array([[1], [2], [3]]),
            task_type=MLTaskType.REGRESSION,
        )


def test_metrics_reject_missing_values():
    with pytest.raises(ValueError):
        calculate_metrics(
            y_true=[1, np.nan, 3],
            predictions=[1, 2, 3],
            task_type=MLTaskType.REGRESSION,
        )


def test_metrics_reject_infinite_values():
    with pytest.raises(ValueError):
        calculate_metrics(
            y_true=[1, 2, 3],
            predictions=[1, np.inf, 3],
            task_type=MLTaskType.REGRESSION,
        )


def test_regression_metrics_require_numeric_values():
    with pytest.raises(TypeError):
        calculate_metrics(
            y_true=["low", "medium", "high"],
            predictions=[1, 2, 3],
            task_type=MLTaskType.REGRESSION,
        )


def test_regression_metrics_require_at_least_two_samples():
    with pytest.raises(ValueError):
        calculate_metrics(
            y_true=[10],
            predictions=[11],
            task_type=MLTaskType.REGRESSION,
        )


def test_classification_metrics_with_unseen_prediction_class():
    metrics = calculate_metrics(
        y_true=["A", "A", "B", "B"],
        predictions=["A", "C", "B", "B"],
        task_type=MLTaskType.CLASSIFICATION,
    )

    assert metrics["accuracy"] == pytest.approx(0.75)
    assert 0 <= metrics["f1_macro"] <= 1


def test_invalid_task_type():
    with pytest.raises(ValueError):
        calculate_metrics(
            y_true=[1, 2, 3],
            predictions=[1, 2, 3],
            task_type="regression",
        )


def test_classification_metrics_are_numeric():
    metrics = calculate_metrics(
        y_true=["yes", "no", "yes", "no"],
        predictions=["yes", "no", "yes", "no"],
        task_type=MLTaskType.CLASSIFICATION,
    )

    assert all(
        isinstance(value, float)
        for value in metrics.values()
    )
