from dataclasses import dataclass

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline

from .preprocessing import build_preprocessor


@dataclass
class AnomalyDetectionResult:
    anomalies: pd.Series
    anomaly_scores: pd.Series
    method: str
    details: dict

    @property
    def anomalies_count(self) -> int:
        return int(self.anomalies.sum())

    @property
    def normal_rows_count(self) -> int:
        return len(self.anomalies) - self.anomalies_count


def _validate_dataframe(dataframe: pd.DataFrame) -> None:
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")

    if dataframe.empty:
        raise ValueError("DataFrame is empty")

    if len(dataframe) < 5:
        raise ValueError("At least 5 rows are required")

    if not dataframe.columns.is_unique:
        raise ValueError("DataFrame contains duplicate column names")

    if dataframe.columns.isna().any():
        raise ValueError("Column names cannot be missing")


def _detect_with_isolation_forest(
    dataframe: pd.DataFrame,
    contamination: float,
    random_state: int,
) -> AnomalyDetectionResult:
    preprocessor = build_preprocessor(dataframe)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                IsolationForest(
                    contamination=contamination,
                    random_state=random_state,
                    n_estimators=200,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    predictions = pipeline.fit_predict(dataframe)
    decision_scores = pipeline.decision_function(dataframe)

    anomalies = predictions == -1

    return AnomalyDetectionResult(
        anomalies=pd.Series(
            anomalies,
            index=dataframe.index,
            name="is_anomaly",
        ),
        anomaly_scores=pd.Series(
            -decision_scores,
            index=dataframe.index,
            name="anomaly_score",
        ),
        method="isolation_forest",
        details={
            "contamination": contamination,
            "random_state": random_state,
            "rows_analyzed": len(dataframe),
        },
    )


def _detect_with_iqr(
    dataframe: pd.DataFrame,
    threshold: float,
) -> AnomalyDetectionResult:
    numeric_columns = dataframe.select_dtypes(
        include="number"
    ).columns.tolist()

    if not numeric_columns:
        raise ValueError(
            "IQR detection requires at least one numeric column"
        )

    numeric_data = dataframe[numeric_columns].copy()

    if numeric_data.isna().all(axis=0).any():
        raise ValueError(
            "IQR detection cannot process columns containing only "
            "missing values"
        )

    q1 = numeric_data.quantile(0.25)
    q3 = numeric_data.quantile(0.75)
    iqr = q3 - q1

    lower_bounds = q1 - threshold * iqr
    upper_bounds = q3 + threshold * iqr

    outlier_mask = (
        (numeric_data.lt(lower_bounds))
        | (numeric_data.gt(upper_bounds))
    )

    anomalies = outlier_mask.any(axis=1)

    distances = pd.DataFrame(
        0.0,
        index=dataframe.index,
        columns=numeric_columns,
    )

    for column in numeric_columns:
        scale = iqr[column]

        if scale == 0:
            distances[column] = (
                numeric_data[column] != q1[column]
            ).astype(float)
        else:
            below = (
                lower_bounds[column] - numeric_data[column]
            ).clip(lower=0)

            above = (
                numeric_data[column] - upper_bounds[column]
            ).clip(lower=0)

            distances[column] = (below + above) / scale

    anomaly_scores = distances.max(axis=1)

    return AnomalyDetectionResult(
        anomalies=pd.Series(
            anomalies,
            index=dataframe.index,
            name="is_anomaly",
        ),
        anomaly_scores=pd.Series(
            anomaly_scores,
            index=dataframe.index,
            name="anomaly_score",
        ),
        method="iqr",
        details={
            "threshold": threshold,
            "numeric_columns": numeric_columns,
            "rows_analyzed": len(dataframe),
        },
    )


def detect_anomalies(
    dataframe: pd.DataFrame,
    method: str = "isolation_forest",
    contamination: float = 0.05,
    threshold: float = 1.5,
    random_state: int = 42,
) -> AnomalyDetectionResult:
    _validate_dataframe(dataframe)

    if method not in {"isolation_forest", "iqr"}:
        raise ValueError(
            "Method must be 'isolation_forest' or 'iqr'"
        )

    if not 0 < contamination <= 0.5:
        raise ValueError(
            "Contamination must be greater than 0 and at most 0.5"
        )

    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Threshold must be a positive finite number")

    if not isinstance(random_state, int) or isinstance(random_state, bool):
        raise TypeError("Random state must be an integer")

    if method == "isolation_forest":
        return _detect_with_isolation_forest(
            dataframe,
            contamination,
            random_state,
        )

    return _detect_with_iqr(
        dataframe,
        threshold,
    )
