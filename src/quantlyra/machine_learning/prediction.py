from dataclasses import dataclass
import pandas as pd
from sklearn.pipeline import Pipeline
from .models import MLTaskType, MLTrainingResult


@dataclass
class MLPredictionResult:
    predictions: pd.Series
    probabilities: pd.DataFrame | None = None

    @property
    def rows_count(self) -> int:
        return len(self.predictions)


def _validate_prediction_data(
    dataframe: pd.DataFrame,
    training_result: MLTrainingResult,
) -> pd.DataFrame:
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")

    if dataframe.empty:
        raise ValueError("DataFrame is empty")

    if not dataframe.columns.is_unique:
        raise ValueError("DataFrame contains duplicate column names")

    if not isinstance(training_result, MLTrainingResult):
        raise TypeError("Expected an MLTrainingResult instance")

    if not isinstance(training_result.model, Pipeline):
        raise TypeError("Trained model must be a scikit-learn Pipeline")

    if not training_result.feature_columns:
        raise ValueError("Training result contains no feature columns")

    missing_columns = [
        column
        for column in training_result.feature_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required feature columns not found: {missing_columns}"
        )

    return dataframe[training_result.feature_columns].copy()


def predict_model(
    dataframe: pd.DataFrame,
    training_result: MLTrainingResult,
    include_probabilities: bool = False,
) -> MLPredictionResult:
    if not isinstance(include_probabilities, bool):
        raise TypeError("include_probabilities must be a boolean")

    features = _validate_prediction_data(
        dataframe,
        training_result,
    )

    if (
        include_probabilities
        and training_result.task_type != MLTaskType.CLASSIFICATION
    ):
        raise ValueError(
            "Prediction probabilities are available only "
            "for classification"
        )

    predictions = training_result.model.predict(features)

    prediction_series = pd.Series(
        predictions,
        index=dataframe.index,
        name="prediction",
    )

    probabilities = None

    if include_probabilities:
        model = training_result.model

        if not hasattr(model, "predict_proba"):
            raise ValueError(
                "The trained model does not support predict_proba"
            )

        probability_values = model.predict_proba(features)

        classes = model.named_steps["model"].classes_

        probabilities = pd.DataFrame(
            probability_values,
            index=dataframe.index,
            columns=classes,
        )

    return MLPredictionResult(
        predictions=prediction_series,
        probabilities=probabilities,
    )
