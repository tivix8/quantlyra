import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)

from .models import MLTaskType


def _validate_predictions(
    y_true,
    predictions,
    task_type: MLTaskType,
) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(task_type, MLTaskType):
        raise ValueError("Invalid ML task type")

    actual = np.asarray(y_true)
    predicted = np.asarray(predictions)

    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError("Targets and predictions must be one-dimensional")

    if len(actual) == 0:
        raise ValueError("Targets cannot be empty")

    if len(actual) != len(predicted):
        raise ValueError(
            "Targets and predictions must have the same length"
        )

    if pd.isna(actual).any() or pd.isna(predicted).any():
        raise ValueError(
            "Targets and predictions cannot contain missing values"
        )

    if task_type == MLTaskType.REGRESSION:
        try:
            actual = actual.astype(float)
            predicted = predicted.astype(float)
        except (TypeError, ValueError) as error:
            raise TypeError(
                "Regression targets and predictions must be numeric"
            ) from error

        if (
            not np.isfinite(actual).all()
            or not np.isfinite(predicted).all()
        ):
            raise ValueError(
                "Regression targets and predictions must be finite"
            )

        if len(actual) < 2:
            raise ValueError(
                "At least two samples are required for regression metrics"
            )

    return actual, predicted


def calculate_metrics(
    y_true,
    predictions,
    task_type: MLTaskType,
) -> dict[str, float]:
    actual, predicted = _validate_predictions(
        y_true,
        predictions,
        task_type,
    )

    if task_type == MLTaskType.REGRESSION:
        return {
            "mae": float(
                mean_absolute_error(actual, predicted)
            ),
            "rmse": float(
                np.sqrt(mean_squared_error(actual, predicted))
            ),
            "r2": float(
                r2_score(actual, predicted)
            ),
        }

    return {
        "accuracy": float(
            accuracy_score(actual, predicted)
        ),
        "precision_macro": float(
            precision_score(
                actual,
                predicted,
                average="macro",
                zero_division=0,
            )
        ),
        "recall_macro": float(
            recall_score(
                actual,
                predicted,
                average="macro",
                zero_division=0,
            )
        ),
        "f1_macro": float(
            f1_score(
                actual,
                predicted,
                average="macro",
                zero_division=0,
            )
        ),
    }


def calculate_confusion_matrix(
    y_true,
    predictions,
    task_type: MLTaskType,
) -> dict:
    if task_type != MLTaskType.CLASSIFICATION:
        raise ValueError(
            "Confusion matrix is available only for classification"
        )

    actual, predicted = _validate_predictions(
        y_true,
        predictions,
        task_type,
    )

    matrix = confusion_matrix(actual, predicted)
    labels = np.unique(np.concatenate([actual, predicted]))

    return {
        "labels": [
            label.item() if isinstance(label, np.generic) else label
            for label in labels
        ],
        "matrix": matrix.tolist(),
    }
