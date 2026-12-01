import pytest

from quantlyra.machine_learning import (
    MLModelConfig,
    MLTaskType,
    MLTrainingConfig,
    MLTrainingResult,
)


def test_model_config():
    config = MLModelConfig(
        task_type=MLTaskType.REGRESSION,
        target_column="price",
        feature_columns=["area", "rooms"],
    )

    assert config.task_type == MLTaskType.REGRESSION
    assert config.target_column == "price"
    assert config.feature_columns == ["area", "rooms"]


def test_model_config_without_features():
    config = MLModelConfig(
        task_type=MLTaskType.CLASSIFICATION,
        target_column="category",
    )

    assert config.feature_columns is None


def test_invalid_task_type():
    with pytest.raises(ValueError):
        MLModelConfig(
            task_type="regression",
            target_column="price",
        )


@pytest.mark.parametrize("target", ["", " ", None])
def test_invalid_target(target):
    with pytest.raises(ValueError):
        MLModelConfig(
            task_type=MLTaskType.REGRESSION,
            target_column=target,
        )


def test_target_cannot_be_feature():
    with pytest.raises(ValueError):
        MLModelConfig(
            task_type=MLTaskType.REGRESSION,
            target_column="price",
            feature_columns=["area", "price"],
        )


def test_duplicate_features():
    with pytest.raises(ValueError):
        MLModelConfig(
            task_type=MLTaskType.REGRESSION,
            target_column="price",
            feature_columns=["area", "area"],
        )


def test_empty_features():
    with pytest.raises(ValueError):
        MLModelConfig(
            task_type=MLTaskType.REGRESSION,
            target_column="price",
            feature_columns=[],
        )


def test_training_config_defaults():
    config = MLTrainingConfig()

    assert config.test_size == 0.2
    assert config.random_state == 42
    assert config.shuffle is True
    assert config.cross_validation == 0


@pytest.mark.parametrize("test_size", [0, 1, -0.1, 1.5])
def test_invalid_test_size(test_size):
    with pytest.raises(ValueError):
        MLTrainingConfig(test_size=test_size)


@pytest.mark.parametrize("folds", [-1, 1])
def test_invalid_cross_validation(folds):
    with pytest.raises(ValueError):
        MLTrainingConfig(cross_validation=folds)


def test_training_result():
    result = MLTrainingResult(
        model=object(),
        task_type=MLTaskType.REGRESSION,
        target_column="price",
        feature_columns=["area", "rooms"],
        selected_algorithm="random_forest",
        metrics={"mae": 10.5, "rmse": 15.2},
        training_rows=80,
        testing_rows=20,
    )

    assert result.training_rows == 80
    assert result.testing_rows == 20
    assert result.selected_algorithm == "random_forest"


def test_training_result_requires_positive_rows():
    with pytest.raises(ValueError):
        MLTrainingResult(
            model=object(),
            task_type=MLTaskType.REGRESSION,
            target_column="price",
            feature_columns=["area"],
            selected_algorithm="random_forest",
            metrics={},
            training_rows=0,
            testing_rows=20,
        )


def test_training_result_requires_features():
    with pytest.raises(ValueError):
        MLTrainingResult(
            model=object(),
            task_type=MLTaskType.REGRESSION,
            target_column="price",
            feature_columns=[],
            selected_algorithm="random_forest",
            metrics={},
            training_rows=80,
            testing_rows=20,
        )


def test_training_result_requires_numeric_metrics():
    with pytest.raises(ValueError):
        MLTrainingResult(
            model=object(),
            task_type=MLTaskType.REGRESSION,
            target_column="price",
            feature_columns=["area"],
            selected_algorithm="random_forest",
            metrics={"mae": "invalid"},
            training_rows=80,
            testing_rows=20,
        )
