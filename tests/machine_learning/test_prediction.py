import numpy as np
import pandas as pd
import pytest

from quantlyra.machine_learning import (
    MLModelConfig,
    MLTaskType,
    MLPredictionResult,
    MLTrainingConfig,
    predict_model,
)
from quantlyra.machine_learning.training import train_model


@pytest.fixture(scope="module")
def regression_training_result():
    rng = np.random.default_rng(42)
    size = 80

    dataframe = pd.DataFrame({
        "area": rng.uniform(20, 150, size),
        "rooms": rng.integers(1, 6, size),
    })

    dataframe["price"] = (
        dataframe["area"] * 100000
        + dataframe["rooms"] * 500000
        + rng.normal(0, 100000, size)
    )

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


@pytest.fixture(scope="module")
def classification_training_result():
    rng = np.random.default_rng(42)
    size = 80

    age = rng.integers(18, 70, size)
    income = rng.uniform(20000, 150000, size)

    target = np.where(
        (age < 35) & (income > 70000),
        "yes",
        "no",
    )

    dataframe = pd.DataFrame({
        "age": age,
        "income": income,
        "target": target,
    })

    config = MLModelConfig(
        task_type=MLTaskType.CLASSIFICATION,
        target_column="target",
    )

    training_config = MLTrainingConfig(
        cross_validation=3,
    )

    return train_model(
        dataframe,
        config,
        training_config,
    )


def test_regression_prediction(regression_training_result):
    new_data = pd.DataFrame({
        "area": [45.0, 80.0, 120.0],
        "rooms": [1, 2, 4],
    })

    result = predict_model(
        new_data,
        regression_training_result,
    )

    assert isinstance(result, MLPredictionResult)
    assert len(result.predictions) == 3
    assert result.probabilities is None
    assert result.predictions.name == "prediction"


def test_classification_prediction(classification_training_result):
    new_data = pd.DataFrame({
        "age": [25, 50, 30],
        "income": [90000, 40000, 110000],
    })

    result = predict_model(
        new_data,
        classification_training_result,
    )

    assert len(result.predictions) == 3
    assert set(result.predictions.unique()).issubset({"yes", "no"})


def test_classification_prediction_with_probabilities(
    classification_training_result,
):
    new_data = pd.DataFrame({
        "age": [25, 50, 30],
        "income": [90000, 40000, 110000],
    })

    result = predict_model(
        new_data,
        classification_training_result,
        include_probabilities=True,
    )

    assert result.probabilities is not None
    assert len(result.probabilities) == 3
    assert set(result.probabilities.columns) == {"yes", "no"}

    row_sums = result.probabilities.sum(axis=1)

    assert np.allclose(row_sums, 1.0)


def test_prediction_preserves_dataframe_index(
    regression_training_result,
):
    new_data = pd.DataFrame(
        {
            "area": [50.0, 70.0],
            "rooms": [1, 3],
        },
        index=[10, 25],
    )

    result = predict_model(
        new_data,
        regression_training_result,
    )

    assert result.predictions.index.tolist() == [10, 25]


def test_prediction_ignores_extra_columns(
    regression_training_result,
):
    new_data = pd.DataFrame({
        "area": [50.0, 70.0],
        "rooms": [1, 3],
        "comment": ["first", "second"],
    })

    result = predict_model(
        new_data,
        regression_training_result,
    )

    assert len(result.predictions) == 2


def test_prediction_reorders_features(
    regression_training_result,
):
    new_data = pd.DataFrame({
        "rooms": [1, 3],
        "area": [50.0, 70.0],
    })

    result = predict_model(
        new_data,
        regression_training_result,
    )

    assert len(result.predictions) == 2


def test_prediction_with_missing_feature(
    regression_training_result,
):
    new_data = pd.DataFrame({
        "area": [50.0, 70.0],
    })

    with pytest.raises(ValueError, match="Required feature columns"):
        predict_model(
            new_data,
            regression_training_result,
        )


def test_prediction_with_empty_dataframe(
    regression_training_result,
):
    with pytest.raises(ValueError, match="DataFrame is empty"):
        predict_model(
            pd.DataFrame(),
            regression_training_result,
        )


def test_prediction_with_non_dataframe(
    regression_training_result,
):
    with pytest.raises(TypeError, match="pandas DataFrame"):
        predict_model(
            [{"area": 50, "rooms": 2}],
            regression_training_result,
        )


def test_prediction_with_duplicate_columns(
    regression_training_result,
):
    new_data = pd.DataFrame(
        [[50.0, 2, 3]],
        columns=["area", "rooms", "rooms"],
    )

    with pytest.raises(ValueError, match="duplicate column names"):
        predict_model(
            new_data,
            regression_training_result,
        )


def test_probabilities_are_not_available_for_regression(
    regression_training_result,
):
    new_data = pd.DataFrame({
        "area": [50.0],
        "rooms": [2],
    })

    with pytest.raises(
        ValueError,
        match="only for classification",
    ):
        predict_model(
            new_data,
            regression_training_result,
            include_probabilities=True,
        )


def test_prediction_rejects_invalid_training_result():
    with pytest.raises(TypeError, match="MLTrainingResult"):
        predict_model(
            pd.DataFrame({"area": [50]}),
            object(),
        )


def test_prediction_rejects_non_boolean_probability_flag(
    classification_training_result,
):
    new_data = pd.DataFrame({
        "age": [25],
        "income": [90000],
    })

    with pytest.raises(TypeError, match="must be a boolean"):
        predict_model(
            new_data,
            classification_training_result,
            include_probabilities=1,
        )
