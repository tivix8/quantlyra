import numpy as np
import pandas as pd
import pytest

from quantlyra.machine_learning.forecasting import (
    ForecastingResult,
    forecast_time_series,
)


@pytest.fixture
def time_series_data():
    rng = np.random.default_rng(42)
    size = 80

    dates = pd.date_range(
        start="2020-01-01",
        periods=size,
        freq="MS",
    )

    trend = np.arange(size) * 2
    seasonal = 10 * np.sin(np.arange(size) * 2 * np.pi / 12)
    noise = rng.normal(0, 2, size)

    return pd.DataFrame({
        "date": dates,
        "sales": 100 + trend + seasonal + noise,
    })


def test_forecast_returns_result(time_series_data):
    result = forecast_time_series(
        time_series_data,
        date_column="date",
        target_column="sales",
        horizon=6,
    )

    assert isinstance(result, ForecastingResult)


def test_forecast_has_requested_horizon(time_series_data):
    result = forecast_time_series(
        time_series_data,
        "date",
        "sales",
        horizon=6,
    )

    assert len(result.forecast) == 6
    assert result.forecast_periods == 6


def test_forecast_contains_future_dates(time_series_data):
    result = forecast_time_series(
        time_series_data,
        "date",
        "sales",
        horizon=3,
    )

    expected_dates = pd.date_range(
        start=time_series_data["date"].iloc[-1],
        periods=4,
        freq="MS",
    )[1:]

    pd.testing.assert_index_equal(
        result.forecast.index,
        expected_dates,
    )


def test_forecast_values_are_finite(time_series_data):
    result = forecast_time_series(
        time_series_data,
        "date",
        "sales",
        horizon=5,
    )

    assert np.isfinite(result.forecast.to_numpy()).all()


def test_forecast_preserves_target_name(time_series_data):
    result = forecast_time_series(
        time_series_data,
        "date",
        "sales",
        horizon=3,
    )

    assert result.forecast.name == "sales"


def test_forecast_returns_selected_algorithm(time_series_data):
    result = forecast_time_series(
        time_series_data,
        "date",
        "sales",
        horizon=3,
    )

    assert result.selected_algorithm in {
        "LinearRegression",
        "RandomForestRegressor",
        "ExtraTreesRegressor",
    }


def test_forecast_returns_metrics(time_series_data):
    result = forecast_time_series(
        time_series_data,
        "date",
        "sales",
        horizon=3,
    )

    assert "mae" in result.metrics
    assert "rmse" in result.metrics
    assert result.metrics["mae"] >= 0
    assert result.metrics["rmse"] >= 0


def test_forecast_returns_candidate_scores(time_series_data):
    result = forecast_time_series(
        time_series_data,
        "date",
        "sales",
        horizon=3,
    )

    scores = result.details["candidate_scores"]

    assert len(scores) == 3
    assert "LinearRegression" in scores
    assert "RandomForestRegressor" in scores
    assert "ExtraTreesRegressor" in scores


def test_forecast_uses_chronological_split(time_series_data):
    result = forecast_time_series(
        time_series_data,
        "date",
        "sales",
        horizon=3,
        test_size=0.2,
    )

    assert result.actual.index.is_monotonic_increasing
    assert result.predictions.index.is_monotonic_increasing
    assert result.actual.index.equals(result.predictions.index)

    assert (
        result.actual.index.min()
        > time_series_data["date"].iloc[0]
    )


def test_forecast_sorts_unsorted_dates(time_series_data):
    shuffled = time_series_data.sample(
        frac=1,
        random_state=42,
    )

    result = forecast_time_series(
        shuffled,
        "date",
        "sales",
        horizon=3,
    )

    assert result.forecast.index.is_monotonic_increasing


def test_forecast_uses_custom_lag_count(time_series_data):
    result = forecast_time_series(
        time_series_data,
        "date",
        "sales",
        horizon=3,
        lag_count=10,
    )

    assert result.lag_count == 10


def test_forecast_uses_custom_test_size(time_series_data):
    result = forecast_time_series(
        time_series_data,
        "date",
        "sales",
        horizon=3,
        test_size=0.3,
    )

    total_rows = (
        result.details["training_rows"]
        + result.details["testing_rows"]
    )

    expected_test_rows = int(np.ceil(total_rows * 0.3))

    assert result.details["testing_rows"] == expected_test_rows


def test_forecast_rejects_empty_dataframe():
    with pytest.raises(ValueError, match="empty"):
        forecast_time_series(
            pd.DataFrame(),
            "date",
            "sales",
            horizon=3,
        )


def test_forecast_rejects_missing_columns(time_series_data):
    with pytest.raises(ValueError, match="Missing required columns"):
        forecast_time_series(
            time_series_data,
            "missing",
            "sales",
            horizon=3,
        )


def test_forecast_rejects_invalid_dates(time_series_data):
    data = time_series_data.copy()

    data["date"] = data["date"].astype(object)
    data.loc[0, "date"] = "invalid-date"

    with pytest.raises(ValueError, match="invalid"):
        forecast_time_series(
            data,
            "date",
            "sales",
            horizon=3,
        )


def test_forecast_rejects_duplicate_dates(time_series_data):
    data = time_series_data.copy()
    data.loc[1, "date"] = data.loc[0, "date"]

    with pytest.raises(ValueError, match="duplicates"):
        forecast_time_series(
            data,
            "date",
            "sales",
            horizon=3,
        )


def test_forecast_rejects_missing_target_values(time_series_data):
    data = time_series_data.copy()
    data.loc[5, "sales"] = np.nan

    with pytest.raises(ValueError, match="missing or infinite"):
        forecast_time_series(
            data,
            "date",
            "sales",
            horizon=3,
        )


def test_forecast_rejects_non_numeric_target(time_series_data):
    data = time_series_data.copy()
    data["sales"] = data["sales"].astype(object)
    data.loc[0, "sales"] = "invalid"

    with pytest.raises(ValueError, match="numeric"):
        forecast_time_series(
            data,
            "date",
            "sales",
            horizon=3,
        )


def test_forecast_rejects_irregular_dates(time_series_data):
    data = time_series_data.drop(index=10).reset_index(drop=True)

    with pytest.raises(ValueError, match="regular time frequency"):
        forecast_time_series(
            data,
            "date",
            "sales",
            horizon=3,
        )


def test_forecast_rejects_zero_horizon(time_series_data):
    with pytest.raises(ValueError, match="at least 1"):
        forecast_time_series(
            time_series_data,
            "date",
            "sales",
            horizon=0,
        )


def test_forecast_rejects_boolean_horizon(time_series_data):
    with pytest.raises(TypeError, match="integer"):
        forecast_time_series(
            time_series_data,
            "date",
            "sales",
            horizon=True,
        )


def test_forecast_rejects_invalid_lag_count(time_series_data):
    with pytest.raises(ValueError, match="at least 1"):
        forecast_time_series(
            time_series_data,
            "date",
            "sales",
            horizon=3,
            lag_count=0,
        )


def test_forecast_rejects_excessive_lag_count(time_series_data):
    with pytest.raises(ValueError, match="too few observations"):
        forecast_time_series(
            time_series_data,
            "date",
            "sales",
            horizon=3,
            lag_count=79,
        )


def test_forecast_rejects_invalid_test_size(time_series_data):
    with pytest.raises(ValueError, match="between 0 and 1"):
        forecast_time_series(
            time_series_data,
            "date",
            "sales",
            horizon=3,
            test_size=1,
        )


def test_forecast_rejects_non_dataframe():
    with pytest.raises(TypeError, match="DataFrame"):
        forecast_time_series(
            [],
            "date",
            "sales",
            horizon=3,
        )


def test_forecast_rejects_same_date_and_target_column(time_series_data):
    with pytest.raises(ValueError, match="different"):
        forecast_time_series(
            time_series_data,
            "date",
            "date",
            horizon=3,
        )
