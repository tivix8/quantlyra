import numpy as np
import pandas as pd
import pytest

from sklearn.pipeline import Pipeline

from quantlyra.machine_learning import (
    MLModelConfig,
    MLTaskType,
    MLTrainingConfig,
)
from quantlyra.machine_learning.training import train_model


@pytest.fixture
def regression_data():
    rng = np.random.default_rng(42)

    size = 120
    area = rng.uniform(20, 150, size)
    rooms = rng.integers(1, 6, size)

    price = (
        area * 100000
        + rooms * 500000
        + rng.normal(0, 100000, size)
    )

    return pd.DataFrame({
        "area": area,
        "rooms": rooms,
        "price": price,
    })


@pytest.fixture
def classification_data():
    rng = np.random.default_rng(42)

    size = 120
    age = rng.integers(18, 70, size)
    income = rng.uniform(20000, 150000, size)

    target = np.where(
        (age < 35) & (income > 70000),
        "yes",
        "no",
    )

    return pd.DataFrame({
        "age": age,
        "income": income,
        "target": target,
    })


def test_regression_training(regression_data):
    config = MLModelConfig(
        task_type=MLTaskType.REGRESSION,
        target_column="price",
    )

    result = train_model(regression_data, config)

    assert result.task_type == MLTaskType.REGRESSION
    assert result.selected_algorithm in {
        "linear_regression",
        "random_forest",
        "extra_trees",
    }
    assert result.training_rows + result.testing_rows == len(
        regression_data
    )
    assert set(result.metrics) == {"mae", "rmse", "r2"}
    assert isinstance(result.model, Pipeline)


def test_classification_training(classification_data):
    config = MLModelConfig(
        task_type=MLTaskType.CLASSIFICATION,
        target_column="target",
    )

    result = train_model(classification_data, config)

    assert result.task_type == MLTaskType.CLASSIFICATION
    assert result.selected_algorithm in {
        "logistic_regression",
        "random_forest",
        "extra_trees",
    }
    assert set(result.metrics) == {
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
    }


def test_training_with_selected_features(regression_data):
    config = MLModelConfig(
        task_type=MLTaskType.REGRESSION,
        target_column="price",
        feature_columns=["area"],
    )

    result = train_model(regression_data, config)

    assert result.feature_columns == ["area"]


def test_training_uses_all_features_by_default(regression_data):
    config = MLModelConfig(
        task_type=MLTaskType.REGRESSION,
        target_column="price",
    )

    result = train_model(regression_data, config)

    assert result.feature_columns == ["area", "rooms"]


def test_training_with_missing_features(regression_data):
    dataframe = regression_data.copy()
    dataframe.loc[0:10, "area"] = np.nan

    config = MLModelConfig(
        task_type=MLTaskType.REGRESSION,
        target_column="price",
    )

    result = train_model(dataframe, config)

    assert result.model is not None


def test_training_with_categorical_features():
    dataframe = pd.DataFrame({
        "city": ["Moscow", "London", "Paris", "Moscow"] * 30,
        "rooms": [1, 2, 3, 4] * 30,
        "price": [100, 200, 300, 400] * 30,
    })

    config = MLModelConfig(
        task_type=MLTaskType.REGRESSION,
        target_column="price",
    )

    result = train_model(dataframe, config)

    assert result.model is not None


def test_training_result_contains_predictions(regression_data):
    config = MLModelConfig(
        task_type=MLTaskType.REGRESSION,
        target_column="price",
    )

    result = train_model(regression_data, config)

    assert result.predictions is not None
    assert len(result.predictions) == result.testing_rows


def test_training_result_contains_candidate_scores(regression_data):
    config = MLModelConfig(
        task_type=MLTaskType.REGRESSION,
        target_column="price",
    )

    result = train_model(regression_data, config)

    scores = result.details["candidate_scores"]

    assert len(scores) == 3
    assert result.selected_algorithm in scores


def test_training_with_custom_cross_validation(regression_data):
    config = MLModelConfig(
        task_type=MLTaskType.REGRESSION,
        target_column="price",
    )

    training_config = MLTrainingConfig(
        cross_validation=3,
    )

    result = train_model(
        regression_data,
        config,
        training_config,
    )

    assert result.details["cross_validation_folds"] == 3


def test_missing_target_column(regression_data):
    config = MLModelConfig(
        task_type=MLTaskType.REGRESSION,
        target_column="unknown",
    )

    with pytest.raises(ValueError):
        train_model(regression_data, config)


def test_missing_feature_column(regression_data):
    config = MLModelConfig(
        task_type=MLTaskType.REGRESSION,
        target_column="price",
        feature_columns=["unknown"],
    )

    with pytest.raises(ValueError):
        train_model(regression_data, config)


def test_target_with_missing_values(regression_data):
    dataframe = regression_data.copy()
    dataframe.loc[0, "price"] = np.nan

    config = MLModelConfig(
        task_type=MLTaskType.REGRESSION,
        target_column="price",
    )

    with pytest.raises(ValueError):
        train_model(dataframe, config)


def test_constant_target_is_rejected(regression_data):
    dataframe = regression_data.copy()
    dataframe["price"] = 100

    config = MLModelConfig(
        task_type=MLTaskType.REGRESSION,
        target_column="price",
    )

    with pytest.raises(ValueError):
        train_model(dataframe, config)


def test_small_dataset_is_rejected():
    dataframe = pd.DataFrame({
        "feature": [1, 2, 3, 4, 5],
        "target": [2, 4, 6, 8, 10],
    })

    config = MLModelConfig(
        task_type=MLTaskType.REGRESSION,
        target_column="target",
    )

    with pytest.raises(ValueError):
        train_model(dataframe, config)


def test_regression_target_must_be_numeric():
    dataframe = pd.DataFrame({
        "feature": range(20),
        "target": ["low", "high"] * 10,
    })

    config = MLModelConfig(
        task_type=MLTaskType.REGRESSION,
        target_column="target",
    )

    with pytest.raises(TypeError):
        train_model(dataframe, config)
