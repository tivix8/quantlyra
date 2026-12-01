from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import pandas as pd

from .anomaly_detection import (
    AnomalyDetectionResult,
    detect_anomalies,
)
from .clustering import (
    ClusteringResult,
    cluster_data,
)
from .forecasting import (
    ForecastingResult,
    forecast_time_series,
)
from .models import (
    MLModelConfig,
    MLTrainingConfig,
    MLTrainingResult,
)
from .prediction import (
    MLPredictionResult,
    predict_model,
)
from .training import train_model


class MLOperation(str, Enum):
    TRAIN = "train"
    PREDICT = "predict"
    ANOMALY_DETECTION = "anomaly_detection"
    CLUSTERING = "clustering"
    FORECAST = "forecast"


@dataclass
class MLEngineRequest:
    operation: MLOperation
    model_config: MLModelConfig | None = None
    training_config: MLTrainingConfig | None = None
    training_result: MLTrainingResult | None = None
    options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.operation, MLOperation):
            raise ValueError("Invalid ML operation")

        if not isinstance(self.options, dict):
            raise TypeError("Options must be a dictionary")


class MLEngine:
    def execute(
        self,
        dataframe: pd.DataFrame,
        request: MLEngineRequest,
    ) -> (
        MLTrainingResult
        | MLPredictionResult
        | AnomalyDetectionResult
        | ClusteringResult
        | ForecastingResult
    ):
        if not isinstance(request, MLEngineRequest):
            raise TypeError("Expected an MLEngineRequest instance")

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame")

        if request.operation == MLOperation.TRAIN:
            return self._execute_training(dataframe, request)

        if request.operation == MLOperation.PREDICT:
            return self._execute_prediction(dataframe, request)

        if request.operation == MLOperation.ANOMALY_DETECTION:
            return self._execute_anomaly_detection(dataframe, request)

        if request.operation == MLOperation.CLUSTERING:
            return self._execute_clustering(dataframe, request)

        if request.operation == MLOperation.FORECAST:
            return self._execute_forecasting(dataframe, request)

        raise ValueError("Unsupported ML operation")

    @staticmethod
    def _execute_training(
        dataframe: pd.DataFrame,
        request: MLEngineRequest,
    ) -> MLTrainingResult:
        if request.model_config is None:
            raise ValueError(
                "Model configuration is required for training"
            )

        if request.training_result is not None:
            raise ValueError(
                "Training result cannot be provided for training"
            )

        if request.options:
            raise ValueError(
                "Additional options are not supported for training"
            )

        return train_model(
            dataframe,
            request.model_config,
            request.training_config,
        )

    @staticmethod
    def _execute_prediction(
        dataframe: pd.DataFrame,
        request: MLEngineRequest,
    ) -> MLPredictionResult:
        if request.training_result is None:
            raise ValueError(
                "Training result is required for prediction"
            )

        if request.model_config is not None:
            raise ValueError(
                "Model configuration is not used for prediction"
            )

        if request.training_config is not None:
            raise ValueError(
                "Training configuration is not used for prediction"
            )

        unknown_options = set(request.options) - {
            "include_probabilities"
        }

        if unknown_options:
            raise ValueError(
                f"Unsupported prediction options: "
                f"{sorted(unknown_options)}"
            )

        return predict_model(
            dataframe,
            request.training_result,
            **request.options,
        )

    @staticmethod
    def _execute_anomaly_detection(
        dataframe: pd.DataFrame,
        request: MLEngineRequest,
    ) -> AnomalyDetectionResult:
        if (
            request.model_config is not None
            or request.training_config is not None
            or request.training_result is not None
        ):
            raise ValueError(
                "Model configurations are not used for anomaly detection"
            )

        allowed_options = {
            "method",
            "contamination",
            "threshold",
            "random_state",
        }

        unknown_options = set(request.options) - allowed_options

        if unknown_options:
            raise ValueError(
                f"Unsupported anomaly detection options: "
                f"{sorted(unknown_options)}"
            )

        return detect_anomalies(
            dataframe,
            **request.options,
        )

    @staticmethod
    def _execute_clustering(
        dataframe: pd.DataFrame,
        request: MLEngineRequest,
    ) -> ClusteringResult:
        if (
            request.model_config is not None
            or request.training_config is not None
            or request.training_result is not None
        ):
            raise ValueError(
                "Model configurations are not used for clustering"
            )

        allowed_options = {
            "method",
            "n_clusters",
            "eps",
            "min_samples",
            "random_state",
        }

        unknown_options = set(request.options) - allowed_options

        if unknown_options:
            raise ValueError(
                f"Unsupported clustering options: "
                f"{sorted(unknown_options)}"
            )

        return cluster_data(
            dataframe,
            **request.options,
        )

    @staticmethod
    def _execute_forecasting(
        dataframe: pd.DataFrame,
        request: MLEngineRequest,
    ) -> ForecastingResult:
        if (
            request.model_config is not None
            or request.training_config is not None
            or request.training_result is not None
        ):
            raise ValueError(
                "Model configurations are not used for forecasting"
            )

        required_options = {
            "date_column",
            "target_column",
            "horizon",
        }

        missing_options = required_options - set(request.options)

        if missing_options:
            raise ValueError(
                f"Missing required forecasting options: "
                f"{sorted(missing_options)}"
            )

        allowed_options = {
            "date_column",
            "target_column",
            "horizon",
            "lag_count",
            "test_size",
            "random_state",
        }

        unknown_options = set(request.options) - allowed_options

        if unknown_options:
            raise ValueError(
                f"Unsupported forecasting options: "
                f"{sorted(unknown_options)}"
            )

        return forecast_time_series(
            dataframe,
            **request.options,
        )
