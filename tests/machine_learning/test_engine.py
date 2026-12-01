import numpy as np
import pandas as pd
import pytest

from quantlyra.machine_learning import (
    MLEngine,
    MLEngineRequest,
    MLOperation,
    MLModelConfig,
    MLTaskType,
    MLTrainingConfig,
    MLTrainingResult,
    MLPredictionResult,
    AnomalyDetectionResult,
    ClusteringResult,
    ForecastingResult,
)


@pytest.fixture
def engine():
    return MLEngine()


@pytest.fixture
def regression_data():
    rng = np.random.default_rng(42)
    size = 60

    area = rng.uniform(20, 150, size)
    rooms = rng.integers(1, 6, size)

    return pd.DataFrame({
        "area": area,
        "rooms": rooms,
        "price": (
            area * 100000
            + rooms * 500000
            + rng.normal(0, 100000, size)
        ),
    })


@pytest.fixture
def trained_model(engine, regression_data):
    request = MLEngineRequest(
        operation=MLOperation.TRAIN,
        model_config=MLModelConfig(
            task_type=MLTaskType.REGRESSION,
            target_column="price",
        ),
        training_config=MLTrainingConfig(
            cross_validation=3,
        ),
    )

    return engine.execute(regression_data, request)


def test_engine_trains_model(engine, regression_data):
    request = MLEngineRequest(
        operation=MLOperation.TRAIN,
        model_config=MLModelConfig(
            task_type=MLTaskType.REGRESSION,
            target_column="price",
        ),
        training_config=MLTrainingConfig(
            cross_validation=3,
        ),
    )

    result = engine.execute(regression_data, request)

    assert isinstance(result, MLTrainingResult)
    assert result.task_type == MLTaskType.REGRESSION


def test_engine_predicts_with_trained_model(
    engine,
    trained_model,
):
    new_data = pd.DataFrame({
        "area": [45.0, 80.0],
        "rooms": [1, 3],
    })

    request = MLEngineRequest(
        operation=MLOperation.PREDICT,
        training_result=trained_model,
    )

    result = engine.execute(new_data, request)

    assert isinstance(result, MLPredictionResult)
    assert len(result.predictions) == 2


def test_engine_predicts_with_probabilities(engine):
    rng = np.random.default_rng(42)
    size = 60

    age = rng.integers(18, 70, size)
    income = rng.uniform(20000, 150000, size)

    dataframe = pd.DataFrame({
        "age": age,
        "income": income,
        "target": np.where(
            (age < 35) & (income > 70000),
            "yes",
            "no",
        ),
    })

    training_request = MLEngineRequest(
        operation=MLOperation.TRAIN,
        model_config=MLModelConfig(
            task_type=MLTaskType.CLASSIFICATION,
            target_column="target",
        ),
        training_config=MLTrainingConfig(
            cross_validation=3,
        ),
    )

    trained = engine.execute(dataframe, training_request)

    prediction_request = MLEngineRequest(
        operation=MLOperation.PREDICT,
        training_result=trained,
        options={"include_probabilities": True},
    )

    new_data = pd.DataFrame({
        "age": [25, 50],
        "income": [90000, 40000],
    })

    result = engine.execute(new_data, prediction_request)

    assert isinstance(result, MLPredictionResult)
    assert result.probabilities is not None


def test_engine_detects_anomalies(engine):
    dataframe = pd.DataFrame({
        "sales": [
            10, 11, 12, 13, 14,
            15, 16, 17, 18, 1000,
        ],
    })

    request = MLEngineRequest(
        operation=MLOperation.ANOMALY_DETECTION,
        options={"method": "iqr"},
    )

    result = engine.execute(dataframe, request)

    assert isinstance(result, AnomalyDetectionResult)
    assert result.method == "iqr"
    assert result.anomalies.iloc[-1]


def test_engine_performs_clustering(engine):
    rng = np.random.default_rng(42)

    first = rng.normal(
        loc=[0, 0],
        scale=0.3,
        size=(20, 2),
    )

    second = rng.normal(
        loc=[5, 5],
        scale=0.3,
        size=(20, 2),
    )

    dataframe = pd.DataFrame(
        np.vstack([first, second]),
        columns=["feature_1", "feature_2"],
    )

    request = MLEngineRequest(
        operation=MLOperation.CLUSTERING,
        options={"method": "kmeans", "n_clusters": 2},
    )

    result = engine.execute(dataframe, request)

    assert isinstance(result, ClusteringResult)
    assert result.clusters_count == 2


def test_engine_requires_model_config_for_training(
    engine,
    regression_data,
):
    request = MLEngineRequest(
        operation=MLOperation.TRAIN,
    )

    with pytest.raises(ValueError, match="Model configuration"):
        engine.execute(regression_data, request)


def test_engine_requires_training_result_for_prediction(
    engine,
):
    request = MLEngineRequest(
        operation=MLOperation.PREDICT,
    )

    with pytest.raises(ValueError, match="Training result"):
        engine.execute(
            pd.DataFrame({"area": [50]}),
            request,
        )


def test_engine_rejects_model_config_for_prediction(
    engine,
    trained_model,
):
    request = MLEngineRequest(
        operation=MLOperation.PREDICT,
        model_config=MLModelConfig(
            task_type=MLTaskType.REGRESSION,
            target_column="price",
        ),
        training_result=trained_model,
    )

    with pytest.raises(ValueError, match="not used for prediction"):
        engine.execute(
            pd.DataFrame({
                "area": [50],
                "rooms": [2],
            }),
            request,
        )


def test_engine_rejects_unknown_prediction_options(
    engine,
    trained_model,
):
    request = MLEngineRequest(
        operation=MLOperation.PREDICT,
        training_result=trained_model,
        options={"unknown_option": True},
    )

    with pytest.raises(ValueError, match="Unsupported prediction options"):
        engine.execute(
            pd.DataFrame({
                "area": [50],
                "rooms": [2],
            }),
            request,
        )


def test_engine_rejects_unknown_anomaly_options(engine):
    request = MLEngineRequest(
        operation=MLOperation.ANOMALY_DETECTION,
        options={"unknown_option": True},
    )

    with pytest.raises(ValueError, match="Unsupported anomaly detection"):
        engine.execute(
            pd.DataFrame({"sales": [1, 2, 3, 4, 5]}),
            request,
        )


def test_engine_rejects_unknown_clustering_options(engine):
    request = MLEngineRequest(
        operation=MLOperation.CLUSTERING,
        options={"unknown_option": True},
    )

    with pytest.raises(ValueError, match="Unsupported clustering"):
        engine.execute(
            pd.DataFrame({"feature": [1, 2, 3, 4, 5]}),
            request,
        )


def test_engine_rejects_non_dataframe(engine):
    request = MLEngineRequest(
        operation=MLOperation.ANOMALY_DETECTION,
    )

    with pytest.raises(TypeError, match="pandas DataFrame"):
        engine.execute([1, 2, 3, 4, 5], request)


def test_engine_rejects_invalid_request(engine):
    with pytest.raises(TypeError, match="MLEngineRequest"):
        engine.execute(
            pd.DataFrame({"feature": [1, 2, 3, 4, 5]}),
            {},
        )


def test_request_rejects_invalid_operation():
    with pytest.raises(ValueError, match="Invalid ML operation"):
        MLEngineRequest(operation="unknown")


def test_request_rejects_non_dictionary_options():
    with pytest.raises(TypeError, match="Options must be a dictionary"):
        MLEngineRequest(
            operation=MLOperation.CLUSTERING,
            options=["kmeans"],
        )


def test_training_rejects_unused_training_result(
    engine,
    regression_data,
    trained_model,
):
    request = MLEngineRequest(
        operation=MLOperation.TRAIN,
        model_config=MLModelConfig(
            task_type=MLTaskType.REGRESSION,
            target_column="price",
        ),
        training_result=trained_model,
    )

    with pytest.raises(ValueError, match="cannot be provided for training"):
        engine.execute(regression_data, request)


def test_anomaly_detection_rejects_model_configuration(engine):
    request = MLEngineRequest(
        operation=MLOperation.ANOMALY_DETECTION,
        model_config=MLModelConfig(
            task_type=MLTaskType.REGRESSION,
            target_column="price",
        ),
    )

    with pytest.raises(ValueError, match="not used for anomaly detection"):
        engine.execute(
            pd.DataFrame({"sales": [1, 2, 3, 4, 5]}),
            request,
        )


@pytest.fixture
def time_series_data():
    dates = pd.date_range(
        start="2024-01-01",
        periods=80,
        freq="D",
    )

    rng = np.random.default_rng(42)

    sales = (
        100
        + np.arange(80) * 2
        + 10 * np.sin(np.arange(80) / 5)
        + rng.normal(0, 2, 80)
    )

    return pd.DataFrame({
        "date": dates,
        "sales": sales,
    })


def test_engine_performs_forecasting(
    engine,
    time_series_data,
):
    request = MLEngineRequest(
        operation=MLOperation.FORECAST,
        options={
            "date_column": "date",
            "target_column": "sales",
            "horizon": 5,
        },
    )

    result = engine.execute(time_series_data, request)

    assert isinstance(result, ForecastingResult)
    assert result.forecast_periods == 5
    assert len(result.predictions) > 0
    assert result.selected_algorithm
    assert result.metrics


def test_engine_performs_forecasting_with_custom_options(
    engine,
    time_series_data,
):
    request = MLEngineRequest(
        operation=MLOperation.FORECAST,
        options={
            "date_column": "date",
            "target_column": "sales",
            "horizon": 7,
            "lag_count": 8,
            "test_size": 0.3,
            "random_state": 123,
        },
    )

    result = engine.execute(time_series_data, request)

    assert isinstance(result, ForecastingResult)
    assert result.forecast_periods == 7
    assert result.lag_count == 8


def test_engine_requires_forecasting_options(
    engine,
    time_series_data,
):
    request = MLEngineRequest(
        operation=MLOperation.FORECAST,
        options={
            "date_column": "date",
            "horizon": 3,
        },
    )

    with pytest.raises(
        ValueError,
        match="Missing required forecasting options",
    ):
        engine.execute(time_series_data, request)


def test_engine_rejects_unknown_forecasting_options(
    engine,
    time_series_data,
):
    request = MLEngineRequest(
        operation=MLOperation.FORECAST,
        options={
            "date_column": "date",
            "target_column": "sales",
            "horizon": 3,
            "unknown_option": True,
        },
    )

    with pytest.raises(
        ValueError,
        match="Unsupported forecasting options",
    ):
        engine.execute(time_series_data, request)


def test_engine_rejects_model_config_for_forecasting(
    engine,
    time_series_data,
):
    request = MLEngineRequest(
        operation=MLOperation.FORECAST,
        model_config=MLModelConfig(
            task_type=MLTaskType.REGRESSION,
            target_column="sales",
        ),
        options={
            "date_column": "date",
            "target_column": "sales",
            "horizon": 3,
        },
    )

    with pytest.raises(
        ValueError,
        match="not used for forecasting",
    ):
        engine.execute(time_series_data, request)


def test_engine_rejects_training_config_for_forecasting(
    engine,
    time_series_data,
):
    request = MLEngineRequest(
        operation=MLOperation.FORECAST,
        training_config=MLTrainingConfig(),
        options={
            "date_column": "date",
            "target_column": "sales",
            "horizon": 3,
        },
    )

    with pytest.raises(
        ValueError,
        match="not used for forecasting",
    ):
        engine.execute(time_series_data, request)
