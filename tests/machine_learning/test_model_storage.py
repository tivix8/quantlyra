import joblib
import numpy as np
import pandas as pd
import pytest

from quantlyra.machine_learning import (
    MLModelConfig,
    MLTaskType,
    MLTrainingConfig,
    load_model,
    save_model,
)
from quantlyra.machine_learning.training import train_model


@pytest.fixture
def trained_result():
    rng = np.random.default_rng(42)
    size = 60

    area = rng.uniform(20, 150, size)
    rooms = rng.integers(1, 6, size)

    dataframe = pd.DataFrame({
        "area": area,
        "rooms": rooms,
        "price": (
            area * 100000
            + rooms * 500000
            + rng.normal(0, 100000, size)
        ),
    })

    config = MLModelConfig(
        task_type=MLTaskType.REGRESSION,
        target_column="price",
    )

    training_config = MLTrainingConfig(
        cross_validation=3,
    )

    return train_model(
        dataframe,
        config,
        training_config,
    )


def test_save_model_creates_file(tmp_path, trained_result):
    path = tmp_path / "models" / "model.joblib"

    saved_path = save_model(
        trained_result,
        path,
    )

    assert saved_path == path
    assert path.exists()
    assert path.is_file()


def test_load_model_returns_training_result(
    tmp_path,
    trained_result,
):
    path = tmp_path / "model.joblib"

    save_model(trained_result, path)
    loaded_result = load_model(path)

    assert loaded_result.task_type == trained_result.task_type
    assert loaded_result.target_column == trained_result.target_column
    assert loaded_result.feature_columns == trained_result.feature_columns
    assert loaded_result.selected_algorithm == trained_result.selected_algorithm
    assert loaded_result.metrics == trained_result.metrics
    assert loaded_result.training_rows == trained_result.training_rows
    assert loaded_result.testing_rows == trained_result.testing_rows


def test_loaded_model_produces_same_predictions(
    tmp_path,
    trained_result,
):
    path = tmp_path / "model.joblib"
    save_model(trained_result, path)

    loaded_result = load_model(path)

    new_data = pd.DataFrame({
        "area": [45.0, 80.0, 120.0],
        "rooms": [1, 2, 4],
    })

    original_predictions = trained_result.model.predict(new_data)
    loaded_predictions = loaded_result.model.predict(new_data)

    assert np.allclose(
        original_predictions,
        loaded_predictions,
    )


def test_save_model_preserves_predictions(
    tmp_path,
    trained_result,
):
    path = tmp_path / "model.joblib"

    save_model(trained_result, path)
    loaded_result = load_model(path)

    pd.testing.assert_series_equal(
        loaded_result.predictions,
        trained_result.predictions,
    )


def test_save_model_preserves_feature_importance(
    tmp_path,
    trained_result,
):
    path = tmp_path / "model.joblib"

    save_model(trained_result, path)
    loaded_result = load_model(path)

    assert (
        loaded_result.feature_importance
        == trained_result.feature_importance
    )


def test_save_model_preserves_details(
    tmp_path,
    trained_result,
):
    path = tmp_path / "model.joblib"

    save_model(trained_result, path)
    loaded_result = load_model(path)

    assert loaded_result.details == trained_result.details


def test_save_model_overwrites_existing_file(
    tmp_path,
    trained_result,
):
    path = tmp_path / "model.joblib"

    save_model(trained_result, path)
    first_size = path.stat().st_size

    save_model(trained_result, path)

    assert path.exists()
    assert path.stat().st_size == first_size


def test_save_model_rejects_invalid_result(tmp_path):
    with pytest.raises(TypeError, match="MLTrainingResult"):
        save_model(
            object(),
            tmp_path / "model.joblib",
        )


def test_save_model_rejects_directory_path(
    tmp_path,
    trained_result,
):
    directory = tmp_path / "models"
    directory.mkdir()

    with pytest.raises(ValueError, match="file"):
        save_model(
            trained_result,
            directory,
        )


def test_load_model_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        load_model(tmp_path / "missing.joblib")


def test_load_model_rejects_directory(tmp_path):
    with pytest.raises(ValueError, match="file"):
        load_model(tmp_path)


def test_load_model_rejects_invalid_artifact(tmp_path):
    path = tmp_path / "invalid.joblib"
    joblib.dump(["not", "an", "artifact"], path)

    with pytest.raises(ValueError, match="Invalid model artifact"):
        load_model(path)


def test_load_model_rejects_unsupported_version(tmp_path):
    path = tmp_path / "unsupported.joblib"

    joblib.dump(
        {"artifact_version": 999},
        path,
    )

    with pytest.raises(
        ValueError,
        match="Unsupported model artifact version",
    ):
        load_model(path)


def test_load_model_rejects_wrong_artifact_version(
    tmp_path,
    trained_result,
):
    path = tmp_path / "wrong_version.joblib"

    save_model(trained_result, path)

    artifact = joblib.load(path)
    artifact["artifact_version"] = 999
    joblib.dump(artifact, path)

    with pytest.raises(
        ValueError,
        match="Unsupported model artifact version",
    ):
        load_model(path)
