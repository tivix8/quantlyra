from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
import pandas as pd

from sklearn.ensemble import (
    ExtraTreesRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


@dataclass
class ForecastingResult:
    forecast: pd.Series
    actual: pd.Series
    predictions: pd.Series
    metrics: dict[str, float]
    selected_algorithm: str
    lag_count: int
    frequency: str
    date_column: str
    target_column: str
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def forecast_periods(self) -> int:
        return len(self.forecast)


def _validate_dataframe(
    dataframe: pd.DataFrame,
    date_column: str,
    target_column: str,
) -> pd.DataFrame:
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")

    if dataframe.empty:
        raise ValueError("DataFrame must not be empty")

    if not isinstance(date_column, str) or not date_column.strip():
        raise ValueError("Date column must be a non-empty string")

    if not isinstance(target_column, str) or not target_column.strip():
        raise ValueError("Target column must be a non-empty string")

    if date_column == target_column:
        raise ValueError("Date and target columns must be different")

    missing_columns = [
        column
        for column in (date_column, target_column)
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    result = dataframe[[date_column, target_column]].copy()

    try:
        result[date_column] = pd.to_datetime(result[date_column], format="mixed", errors="raise",)
    except (TypeError, ValueError) as error:
        raise ValueError("Date column contains invalid values") from error

    if result[date_column].isna().any():
        raise ValueError("Date column contains missing values")

    if result[date_column].duplicated().any():
        raise ValueError("Date column must not contain duplicates")

    result = result.sort_values(date_column).reset_index(drop=True)

    try:
        result[target_column] = pd.to_numeric(
            result[target_column],
            errors="raise",
        )
    except (TypeError, ValueError) as error:
        raise ValueError("Target column must contain numeric values") from error

    target_values = result[target_column].to_numpy(dtype=float)

    if not np.isfinite(target_values).all():
        raise ValueError("Target column contains missing or infinite values")

    if len(result) < 4:
        raise ValueError("At least four observations are required")

    return result


def _detect_frequency(dates: pd.Series) -> str:
    with pd.option_context(
        "future.infer_freq_returns_offset",
        True,
    ):
        frequency = pd.infer_freq(dates)

    if frequency is None:
        raise ValueError(
            "Could not infer a regular time frequency from dates"
        )

    return frequency.freqstr

def _create_supervised_data(
    values: np.ndarray,
    lag_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    features = []
    targets = []

    for index in range(lag_count, len(values)):
        features.append(
            values[index - lag_count:index][::-1]
        )
        targets.append(values[index])

    return (
        np.asarray(features, dtype=float),
        np.asarray(targets, dtype=float),
    )


def _build_candidates(
    random_state: int,
) -> dict[str, Any]:
    return {
        "LinearRegression": LinearRegression(),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=100,
            random_state=random_state,
            n_jobs=-1,
        ),
        "ExtraTreesRegressor": ExtraTreesRegressor(
            n_estimators=100,
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def _calculate_metrics(
    actual: np.ndarray,
    predictions: np.ndarray,
) -> dict[str, float]:
    return {
        "mae": float(
            mean_absolute_error(actual, predictions)
        ),
        "rmse": float(
            math.sqrt(
                mean_squared_error(actual, predictions)
            )
        ),
    }


def _recursive_forecast(
    model: Any,
    values: np.ndarray,
    horizon: int,
    lag_count: int,
) -> np.ndarray:
    history = list(values)
    forecasts = []

    for _ in range(horizon):
        features = np.asarray(
            history[-lag_count:][::-1],
            dtype=float,
        ).reshape(1, -1)

        prediction = float(model.predict(features)[0])

        if not np.isfinite(prediction):
            raise ValueError("Model produced a non-finite forecast")

        forecasts.append(prediction)
        history.append(prediction)

    return np.asarray(forecasts, dtype=float)


def forecast_time_series(
    dataframe: pd.DataFrame,
    date_column: str,
    target_column: str,
    horizon: int,
    lag_count: int = 5,
    test_size: float = 0.2,
    random_state: int = 42,
) -> ForecastingResult:
    if isinstance(horizon, bool) or not isinstance(horizon, int):
        raise TypeError("Horizon must be an integer")

    if horizon < 1:
        raise ValueError("Horizon must be at least 1")

    if isinstance(lag_count, bool) or not isinstance(lag_count, int):
        raise TypeError("Lag count must be an integer")

    if lag_count < 1:
        raise ValueError("Lag count must be at least 1")

    if not isinstance(test_size, (int, float)) or isinstance(test_size, bool):
        raise TypeError("Test size must be numeric")

    if not 0 < test_size < 1:
        raise ValueError("Test size must be between 0 and 1")

    if isinstance(random_state, bool) or not isinstance(random_state, int):
        raise TypeError("Random state must be an integer")

    data = _validate_dataframe(
        dataframe,
        date_column,
        target_column,
    )

    dates = data[date_column]
    values = data[target_column].to_numpy(dtype=float)

    if lag_count >= len(values) - 2:
        raise ValueError(
            "Lag count leaves too few observations for training"
        )

    frequency = _detect_frequency(dates)

    features, targets = _create_supervised_data(
        values,
        lag_count,
    )

    test_rows = max(
        1,
        math.ceil(len(targets) * test_size),
    )
    train_rows = len(targets) - test_rows

    if train_rows < 2:
        raise ValueError(
            "Not enough training observations after applying lag count"
        )

    x_train = features[:train_rows]
    x_test = features[train_rows:]
    y_train = targets[:train_rows]
    y_test = targets[train_rows:]

    candidates = _build_candidates(random_state)
    candidate_scores = {}
    fitted_candidates = {}

    for name, estimator in candidates.items():
        estimator.fit(x_train, y_train)

        test_predictions = estimator.predict(x_test)

        if not np.isfinite(test_predictions).all():
            raise ValueError(
                f"{name} produced non-finite test predictions"
            )

        metrics = _calculate_metrics(
            y_test,
            test_predictions,
        )

        candidate_scores[name] = metrics
        fitted_candidates[name] = estimator

    selected_algorithm = min(
        candidate_scores,
        key=lambda name: candidate_scores[name]["rmse"],
    )

    selected_model = _build_candidates(random_state)[
        selected_algorithm
    ]

    selected_model.fit(features, targets)

    future_values = _recursive_forecast(
        selected_model,
        values,
        horizon,
        lag_count,
    )

    future_dates = pd.date_range(
        start=dates.iloc[-1],
        periods=horizon + 1,
        freq=frequency,
    )[1:]

    actual_dates = dates.iloc[
        lag_count + train_rows:
    ].reset_index(drop=True)

    return ForecastingResult(
        forecast=pd.Series(
            future_values,
            index=future_dates,
            name=target_column,
        ),
        actual=pd.Series(
            y_test,
            index=actual_dates,
            name=target_column,
        ),
        predictions=pd.Series(
            fitted_candidates[selected_algorithm].predict(x_test),
            index=actual_dates,
            name=target_column,
        ),
        metrics=candidate_scores[selected_algorithm],
        selected_algorithm=selected_algorithm,
        lag_count=lag_count,
        frequency=frequency,
        date_column=date_column,
        target_column=target_column,
        details={
            "candidate_scores": candidate_scores,
            "training_rows": train_rows,
            "testing_rows": test_rows,
            "forecast_horizon": horizon,
            "selection_metric": "rmse",
        },
    )
