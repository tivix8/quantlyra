
import numpy as np
import pandas as pd
import pytest

from fastapi.testclient import TestClient

from quantlyra.api.app import create_app


class FakeDatasetCollection:

    def __init__(self, dataframe):
        self.dataframe = dataframe

    def get_source(self, file_id):
        if file_id != "dataset-1":
            raise KeyError(file_id)

        return {"file_id": file_id}

    def get_table(self, file_id, table_name):
        self.get_source(file_id)

        if table_name != "data":
            raise KeyError(table_name)

        return self.dataframe.copy()


@pytest.fixture
def regression_dataframe():
    rng = np.random.default_rng(42)

    x1 = rng.normal(10, 3, 60)
    x2 = rng.normal(5, 2, 60)

    target = 2.5 * x1 - 1.3 * x2 + rng.normal(0, 0.5, 60)

    return pd.DataFrame({
        "feature_1": x1,
        "feature_2": x2,
        "target": target,
    })


@pytest.fixture
def classification_dataframe():
    rng = np.random.default_rng(42)

    x1 = rng.normal(0, 1, 80)
    x2 = rng.normal(0, 1, 80)

    target = (
        (x1 + x2 > 0).astype(int)
    )

    return pd.DataFrame({
        "feature_1": x1,
        "feature_2": x2,
        "target": target,
    })


@pytest.fixture
def anomaly_dataframe():
    rng = np.random.default_rng(42)

    values = rng.normal(0, 1, 60)
    values[-3:] = [10, 12, 15]

    return pd.DataFrame({
        "value": values,
    })


@pytest.fixture
def clustering_dataframe():
    rng = np.random.default_rng(42)

    group_1 = rng.normal(loc=0, scale=0.3, size=(20, 2))
    group_2 = rng.normal(loc=5, scale=0.3, size=(20, 2))
    group_3 = rng.normal(loc=10, scale=0.3, size=(20, 2))

    values = np.vstack([
        group_1,
        group_2,
        group_3,
    ])

    return pd.DataFrame(
        values,
        columns=["feature_1", "feature_2"],
    )


@pytest.fixture
def forecast_dataframe():
    dates = pd.date_range(
        start="2025-01-01",
        periods=60,
        freq="D",
    )

    values = [
        100 + i * 2 + np.sin(i / 3) * 5
        for i in range(len(dates))
    ]

    return pd.DataFrame({
        "date": dates,
        "sales": values,
    })


@pytest.fixture
def client(tmp_path, regression_dataframe):
    app = create_app(data_dir=tmp_path)

    app.state.datasets = FakeDatasetCollection(
        regression_dataframe
    )

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def regression_model(client):
    response = client.post(
        "/datasets/dataset-1/tables/data/machine-learning/train",
        json={
            "task_type": "regression",
            "target_column": "target",
            "feature_columns": [
                "feature_1",
                "feature_2",
            ],
            "test_size": 0.25,
            "random_state": 42,
            "shuffle": True,
            "cross_validation": 0,
            "model_name": "test-regression-model",
            "description": "Regression test model",
            "tags": ["test", "regression"],
        },
    )

    assert response.status_code == 200, response.text

    return response.json()["model"]["model_id"]

def test_train_regression_model(client):
    response = client.post(
        "/datasets/dataset-1/tables/data/machine-learning/train",
        json={
            "task_type": "regression",
            "target_column": "target",
            "feature_columns": [
                "feature_1",
                "feature_2",
            ],
            "test_size": 0.25,
            "random_state": 42,
            "cross_validation": 0,
            "model_name": "regression-model",
            "description": "Test regression",
            "tags": ["regression"],
        },
    )

    assert response.status_code == 200, response.text

    data = response.json()

    assert data["model"]["model_id"]
    assert data["model"]["name"] == "regression-model"
    assert data["model"]["task_type"] == "regression"
    assert data["model"]["target_column"] == "target"
    assert data["model"]["algorithm"]
    assert data["model"]["metrics"]
    assert data["model"]["training_rows"] > 0
    assert data["model"]["testing_rows"] > 0

    assert isinstance(data["predictions"], list)
    assert len(data["predictions"]) > 0


def test_train_classification_model(
    tmp_path,
    classification_dataframe,
):
    app = create_app(data_dir=tmp_path)
    app.state.datasets = FakeDatasetCollection(
        classification_dataframe
    )

    with TestClient(app) as test_client:
        response = test_client.post(
            "/datasets/dataset-1/tables/data/machine-learning/train",
            json={
                "task_type": "classification",
                "target_column": "target",
                "feature_columns": [
                    "feature_1",
                    "feature_2",
                ],
                "test_size": 0.25,
                "random_state": 42,
                "cross_validation": 0,
                "model_name": "classification-model",
            },
        )

    assert response.status_code == 200, response.text

    data = response.json()

    assert data["model"]["task_type"] == "classification"
    assert data["model"]["model_id"]
    assert data["model"]["metrics"]


def test_train_model_dataset_not_found(client):
    response = client.post(
        "/datasets/unknown/tables/data/machine-learning/train",
        json={
            "task_type": "regression",
            "target_column": "target",
            "model_name": "test-model",
        },
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Dataset not found"


def test_train_model_table_not_found(client):
    response = client.post(
        "/datasets/dataset-1/tables/unknown/machine-learning/train",
        json={
            "task_type": "regression",
            "target_column": "target",
            "model_name": "test-model",
        },
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Table not found"


def test_train_model_invalid_target(client):
    response = client.post(
        "/datasets/dataset-1/tables/data/machine-learning/train",
        json={
            "task_type": "regression",
            "target_column": "unknown_target",
            "model_name": "invalid-model",
            "cross_validation": 0,
        },
    )

    assert response.status_code == 400


def test_train_model_invalid_cross_validation(client):
    response = client.post(
        "/datasets/dataset-1/tables/data/machine-learning/train",
        json={
            "task_type": "regression",
            "target_column": "target",
            "model_name": "invalid-cv-model",
            "cross_validation": 1,
        },
    )

    assert response.status_code == 400

def test_list_models(client, regression_model):
    response = client.get(
        "/machine-learning/models"
    )

    assert response.status_code == 200, response.text

    data = response.json()

    assert data["total"] >= 1
    assert isinstance(data["models"], list)

    model_ids = [
        model["model_id"]
        for model in data["models"]
    ]

    assert regression_model in model_ids


def test_get_model(client, regression_model):
    response = client.get(
        f"/machine-learning/models/{regression_model}"
    )

    assert response.status_code == 200, response.text

    data = response.json()

    assert data["model_id"] == regression_model
    assert data["name"] == "test-regression-model"
    assert data["task_type"] == "regression"


def test_get_unknown_model(client):
    response = client.get(
        "/machine-learning/models/unknown-model"
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Model not found"


def test_delete_model(client, regression_model):
    response = client.delete(
        f"/machine-learning/models/{regression_model}"
    )

    assert response.status_code == 200, response.text
    assert response.json()["deleted"] is True

    get_response = client.get(
        f"/machine-learning/models/{regression_model}"
    )

    assert get_response.status_code == 404


def test_delete_unknown_model(client):
    response = client.delete(
        "/machine-learning/models/unknown-model"
    )

    assert response.status_code == 404

def test_predict_with_saved_model(client, regression_model):
    response = client.post(
        f"/datasets/dataset-1/tables/data/machine-learning/models/{regression_model}/predict",
        json={
            "include_probabilities": False,
        },
    )

    assert response.status_code == 200, response.text

    data = response.json()

    assert data["rows_count"] == 60
    assert len(data["predictions"]) == 60
    assert data["probabilities"] is None

    assert "prediction" in data["predictions"][0]


def test_predict_unknown_model(client):
    response = client.post(
        "/datasets/dataset-1/tables/data/machine-learning/models/unknown-model/predict",
        json={
            "include_probabilities": False,
        },
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Model not found"


def test_predict_with_probabilities(
    tmp_path,
    classification_dataframe,
):
    app = create_app(data_dir=tmp_path)
    app.state.datasets = FakeDatasetCollection(
        classification_dataframe
    )

    with TestClient(app) as test_client:
        train_response = test_client.post(
            "/datasets/dataset-1/tables/data/machine-learning/train",
            json={
                "task_type": "classification",
                "target_column": "target",
                "feature_columns": [
                    "feature_1",
                    "feature_2",
                ],
                "test_size": 0.25,
                "random_state": 42,
                "cross_validation": 0,
                "model_name": "classification-probability-model",
            },
        )

        assert train_response.status_code == 200, train_response.text

        model_id = train_response.json()["model"]["model_id"]

        prediction_response = test_client.post(
            f"/datasets/dataset-1/tables/data/machine-learning/models/{model_id}/predict",
            json={
                "include_probabilities": True,
            },
        )

    assert prediction_response.status_code == 200, prediction_response.text

    data = prediction_response.json()

    assert data["rows_count"] == 80
    assert len(data["probabilities"]) == 80

    assert "probabilities" in data["probabilities"][0]


def test_predict_regression_with_probabilities(
    client,
    regression_model,
):
    response = client.post(
        f"/datasets/dataset-1/tables/data/machine-learning/models/{regression_model}/predict",
        json={
            "include_probabilities": True,
        },
    )

    assert response.status_code == 400

def test_detect_anomalies(
    tmp_path,
    anomaly_dataframe,
):
    app = create_app(data_dir=tmp_path)
    app.state.datasets = FakeDatasetCollection(
        anomaly_dataframe
    )

    with TestClient(app) as test_client:
        response = test_client.post(
            "/datasets/dataset-1/tables/data/machine-learning/anomalies/detect",
            json={
                "method": "iqr",
                "threshold": 1.5,
            },
        )

    assert response.status_code == 200, response.text

    data = response.json()

    assert data["table_name"] == "data"
    assert data["rows_count"] == 60
    assert data["method"] == "iqr"
    assert data["anomalies_count"] >= 0
    assert data["normal_rows_count"] >= 0
    assert len(data["results"]) == 60

    assert "is_anomaly" in data["results"][0]
    assert "anomaly_score" in data["results"][0]


def test_detect_anomalies_invalid_method(client):
    response = client.post(
        "/datasets/dataset-1/tables/data/machine-learning/anomalies/detect",
        json={
            "method": "unknown",
        },
    )

    assert response.status_code == 422


def test_detect_anomalies_dataset_not_found(client):
    response = client.post(
        "/datasets/unknown/tables/data/machine-learning/anomalies/detect",
        json={
            "method": "iqr",
        },
    )

    assert response.status_code == 404

def test_run_clustering(
    tmp_path,
    clustering_dataframe,
):
    app = create_app(data_dir=tmp_path)
    app.state.datasets = FakeDatasetCollection(
        clustering_dataframe
    )

    with TestClient(app) as test_client:
        response = test_client.post(
            "/datasets/dataset-1/tables/data/machine-learning/clustering/run",
            json={
                "method": "kmeans",
                "n_clusters": 3,
                "random_state": 42,
            },
        )

    assert response.status_code == 200, response.text

    data = response.json()

    assert data["table_name"] == "data"
    assert data["rows_count"] == 60
    assert data["method"] == "kmeans"
    assert data["clusters_count"] == 3
    assert data["noise_count"] == 0
    assert len(data["results"]) == 60
    assert sum(data["cluster_sizes"].values()) == 60


def test_run_dbscan(
    tmp_path,
    clustering_dataframe,
):
    app = create_app(data_dir=tmp_path)
    app.state.datasets = FakeDatasetCollection(
        clustering_dataframe
    )

    with TestClient(app) as test_client:
        response = test_client.post(
            "/datasets/dataset-1/tables/data/machine-learning/clustering/run",
            json={
                "method": "dbscan",
                "eps": 1.0,
                "min_samples": 3,
            },
        )

    assert response.status_code == 200, response.text

    data = response.json()

    assert data["method"] == "dbscan"
    assert data["rows_count"] == 60
    assert len(data["results"]) == 60


def test_run_clustering_invalid_parameters(client):
    response = client.post(
        "/datasets/dataset-1/tables/data/machine-learning/clustering/run",
        json={
            "method": "kmeans",
            "n_clusters": 100,
        },
    )

    assert response.status_code == 400

def test_forecast_time_series(
    tmp_path,
    forecast_dataframe,
):
    app = create_app(data_dir=tmp_path)
    app.state.datasets = FakeDatasetCollection(
        forecast_dataframe
    )

    with TestClient(app) as test_client:
        response = test_client.post(
            "/datasets/dataset-1/tables/data/machine-learning/forecast",
            json={
                "date_column": "date",
                "target_column": "sales",
                "horizon": 7,
                "lag_count": 5,
                "test_size": 0.2,
                "random_state": 42,
            },
        )

    assert response.status_code == 200, response.text

    data = response.json()

    assert data["table_name"] == "data"
    assert data["forecast_periods"] == 7
    assert len(data["forecast"]) == 7

    assert data["date_column"] == "date"
    assert data["target_column"] == "sales"

    assert data["selected_algorithm"]
    assert data["metrics"]
    assert "mae" in data["metrics"]
    assert "rmse" in data["metrics"]


def test_forecast_invalid_column(
    tmp_path,
    forecast_dataframe,
):
    app = create_app(data_dir=tmp_path)
    app.state.datasets = FakeDatasetCollection(
        forecast_dataframe
    )

    with TestClient(app) as test_client:
        response = test_client.post(
            "/datasets/dataset-1/tables/data/machine-learning/forecast",
            json={
                "date_column": "unknown_date",
                "target_column": "sales",
                "horizon": 7,
            },
        )

    assert response.status_code == 400


def test_forecast_invalid_horizon(
    tmp_path,
    forecast_dataframe,
):
    app = create_app(data_dir=tmp_path)
    app.state.datasets = FakeDatasetCollection(
        forecast_dataframe
    )

    with TestClient(app) as test_client:
        response = test_client.post(
            "/datasets/dataset-1/tables/data/machine-learning/forecast",
            json={
                "date_column": "date",
                "target_column": "sales",
                "horizon": 0,
            },
        )

    assert response.status_code == 422
