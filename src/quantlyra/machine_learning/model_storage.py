from pathlib import Path
import os
import tempfile
from typing import Any

import joblib

from sklearn.pipeline import Pipeline

from .models import (
    MLTaskType,
    MLTrainingResult,
)


MODEL_ARTIFACT_VERSION = 1


def _validate_training_result(
    training_result: MLTrainingResult,
) -> None:
    if not isinstance(training_result, MLTrainingResult):
        raise TypeError("Expected an MLTrainingResult instance")

    if not isinstance(training_result.model, Pipeline):
        raise TypeError(
            "Only scikit-learn Pipeline models can be saved"
        )

    if not isinstance(training_result.task_type, MLTaskType):
        raise ValueError("Invalid ML task type")

    if not training_result.feature_columns:
        raise ValueError("Training result contains no feature columns")


def _build_artifact(
    training_result: MLTrainingResult,
) -> dict[str, Any]:
    return {
        "artifact_version": MODEL_ARTIFACT_VERSION,
        "model": training_result.model,
        "task_type": training_result.task_type.value,
        "target_column": training_result.target_column,
        "feature_columns": training_result.feature_columns,
        "selected_algorithm": training_result.selected_algorithm,
        "metrics": training_result.metrics,
        "training_rows": training_result.training_rows,
        "testing_rows": training_result.testing_rows,
        "predictions": training_result.predictions,
        "feature_importance": training_result.feature_importance,
        "details": training_result.details,
    }


def save_model(
    training_result: MLTrainingResult,
    path: str | Path,
) -> Path:
    _validate_training_result(training_result)

    destination = Path(path)

    if destination.exists() and destination.is_dir():
        raise ValueError("Model path must point to a file")

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)

        joblib.dump(
            _build_artifact(training_result),
            temporary_path,
        )

        os.replace(
            temporary_path,
            destination,
        )

    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

        raise

    return destination


def _validate_artifact(
    artifact: Any,
) -> dict[str, Any]:
    if not isinstance(artifact, dict):
        raise ValueError("Invalid model artifact")

    if artifact["artifact_version"] != MODEL_ARTIFACT_VERSION:
            raise ValueError("Unsupported model artifact version")
    
    required_fields = {
        "artifact_version",
        "model",
        "task_type",
        "target_column",
        "feature_columns",
        "selected_algorithm",
        "metrics",
        "training_rows",
        "testing_rows",
        "predictions",
        "feature_importance",
        "details",
    }

    if not required_fields.issubset(artifact):
        raise ValueError("Model artifact is missing required fields")

    if not isinstance(artifact["model"], Pipeline):
        raise ValueError("Artifact does not contain a valid Pipeline")

    return artifact


def load_model(
    path: str | Path,
) -> MLTrainingResult:
    source = Path(path)

    if not source.exists():
        raise FileNotFoundError(f"Model file not found: {source}")

    if not source.is_file():
        raise ValueError("Model path must point to a file")

    artifact = joblib.load(source)
    artifact = _validate_artifact(artifact)

    try:
        task_type = MLTaskType(artifact["task_type"])
    except (TypeError, ValueError) as error:
        raise ValueError("Invalid task type in model artifact") from error

    return MLTrainingResult(
        model=artifact["model"],
        task_type=task_type,
        target_column=artifact["target_column"],
        feature_columns=artifact["feature_columns"],
        selected_algorithm=artifact["selected_algorithm"],
        metrics=artifact["metrics"],
        training_rows=artifact["training_rows"],
        testing_rows=artifact["testing_rows"],
        predictions=artifact["predictions"],
        feature_importance=artifact["feature_importance"],
        details=artifact["details"],
    )
