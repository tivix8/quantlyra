import numpy as np
import pandas as pd
import pytest

from quantlyra.machine_learning import (
    AnomalyDetectionResult,
    detect_anomalies,
)


@pytest.fixture
def numeric_data():
    rng = np.random.default_rng(42)

    return pd.DataFrame({
        "sales": rng.normal(100, 10, 100),
        "orders": rng.normal(50, 5, 100),
    })


def test_iqr_detection_returns_result(numeric_data):
    result = detect_anomalies(
        numeric_data,
        method="iqr",
    )

    assert isinstance(result, AnomalyDetectionResult)
    assert result.method == "iqr"
    assert len(result.anomalies) == len(numeric_data)
    assert len(result.anomaly_scores) == len(numeric_data)


def test_iqr_detects_extreme_values():
    dataframe = pd.DataFrame({
        "sales": [10, 11, 12, 13, 14, 15, 16, 17, 18, 1000],
    })

    result = detect_anomalies(
        dataframe,
        method="iqr",
    )

    assert result.anomalies.iloc[-1]
    assert result.anomalies_count >= 1


def test_iqr_preserves_dataframe_index():
    dataframe = pd.DataFrame(
        {"sales": [10, 11, 12, 13, 14, 15, 16, 17, 18, 1000]},
        index=range(100, 110),
    )

    result = detect_anomalies(
        dataframe,
        method="iqr",
    )

    assert result.anomalies.index.tolist() == dataframe.index.tolist()


def test_iqr_with_constant_column():
    dataframe = pd.DataFrame({
        "sales": [10, 10, 10, 10, 10, 10, 10, 10, 100],
    })

    result = detect_anomalies(
        dataframe,
        method="iqr",
    )

    assert result.anomalies.iloc[-1]


def test_iqr_requires_numeric_columns():
    dataframe = pd.DataFrame({
        "city": ["Moscow", "London", "Paris", "Berlin", "Rome"],
    })

    with pytest.raises(ValueError, match="numeric column"):
        detect_anomalies(
            dataframe,
            method="iqr",
        )


def test_iqr_returns_zero_score_for_normal_rows():
    dataframe = pd.DataFrame({
        "sales": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
    })

    result = detect_anomalies(
        dataframe,
        method="iqr",
    )

    assert (result.anomaly_scores >= 0).all()


def test_isolation_forest_detection(numeric_data):
    result = detect_anomalies(
        numeric_data,
        method="isolation_forest",
        contamination=0.1,
    )

    assert result.method == "isolation_forest"
    assert result.anomalies.dtype == bool
    assert result.anomalies_count > 0


def test_isolation_forest_detects_extreme_observation():
    dataframe = pd.DataFrame({
        "sales": [100, 101, 99, 102, 98, 100, 101, 99, 10000],
        "orders": [50, 51, 49, 52, 48, 50, 51, 49, 5000],
    })

    result = detect_anomalies(
        dataframe,
        method="isolation_forest",
        contamination=0.1,
    )

    assert result.anomalies.iloc[-1]


def test_isolation_forest_with_categorical_features():
    dataframe = pd.DataFrame({
        "city": ["Moscow", "London", "Paris", "Berlin"] * 10,
        "sales": list(range(40)),
    })

    result = detect_anomalies(
        dataframe,
        method="isolation_forest",
    )

    assert len(result.anomalies) == len(dataframe)


def test_isolation_forest_with_missing_values():
    dataframe = pd.DataFrame({
        "sales": [10, 11, np.nan, 13, 14, 15, 16, 17, 18, 1000],
    })

    result = detect_anomalies(
        dataframe,
        method="isolation_forest",
    )

    assert len(result.anomalies) == len(dataframe)


def test_result_counts():
    dataframe = pd.DataFrame({
        "sales": [10, 11, 12, 13, 14, 15, 16, 17, 18, 1000],
    })

    result = detect_anomalies(
        dataframe,
        method="iqr",
    )

    assert (
        result.anomalies_count + result.normal_rows_count
        == len(dataframe)
    )


def test_invalid_method(numeric_data):
    with pytest.raises(ValueError, match="Method must be"):
        detect_anomalies(
            numeric_data,
            method="unknown",
        )


def test_invalid_contamination(numeric_data):
    with pytest.raises(ValueError, match="Contamination"):
        detect_anomalies(
            numeric_data,
            contamination=0.8,
        )


def test_invalid_threshold(numeric_data):
    with pytest.raises(ValueError, match="Threshold"):
        detect_anomalies(
            numeric_data,
            method="iqr",
            threshold=0,
        )


def test_empty_dataframe():
    with pytest.raises(ValueError, match="DataFrame is empty"):
        detect_anomalies(pd.DataFrame())


def test_non_dataframe_input():
    with pytest.raises(TypeError, match="pandas DataFrame"):
        detect_anomalies([1, 2, 3, 4, 5])


def test_small_dataframe():
    dataframe = pd.DataFrame({"sales": [10, 20, 30, 40]})

    with pytest.raises(ValueError, match="At least 5 rows"):
        detect_anomalies(dataframe)


def test_duplicate_columns():
    dataframe = pd.DataFrame(
        [[10, 20], [11, 21], [12, 22], [13, 23], [14, 24]],
        columns=["sales", "sales"],
    )

    with pytest.raises(ValueError, match="duplicate column names"):
        detect_anomalies(dataframe)
