import numpy as np
import pandas as pd
import pytest

from sklearn.compose import ColumnTransformer

from quantlyra.machine_learning.preprocessing import (
    build_preprocessor,
    detect_feature_types,
)


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "age": [20, 30, 40, 50],
        "salary": [30000, 50000, 70000, 90000],
        "city": ["Moscow", "London", "Moscow", "Paris"],
        "active": [True, False, True, False],
    })


def test_detect_feature_types(sample_data):
    result = detect_feature_types(sample_data)

    assert result["numeric"] == ["age", "salary"]
    assert result["categorical"] == ["city", "active"]


def test_build_preprocessor(sample_data):
    result = build_preprocessor(sample_data)

    assert isinstance(result, ColumnTransformer)


def test_preprocessor_transforms_data(sample_data):
    preprocessor = build_preprocessor(sample_data)

    transformed = preprocessor.fit_transform(sample_data)

    assert transformed.shape[0] == 4
    assert transformed.shape[1] > 4


def test_preprocessor_handles_missing_values():
    dataframe = pd.DataFrame({
        "age": [20, None, 40, 50],
        "city": ["Moscow", None, "London", "Paris"],
    })

    preprocessor = build_preprocessor(dataframe)

    transformed = preprocessor.fit_transform(dataframe)

    assert not np.isnan(transformed.data).any() if hasattr(
        transformed, "data"
    ) else not np.isnan(transformed).any()


def test_preprocessor_handles_unknown_categories():
    train_data = pd.DataFrame({
        "city": ["Moscow", "London", "Paris"],
        "age": [20, 30, 40],
    })

    test_data = pd.DataFrame({
        "city": ["Berlin"],
        "age": [35],
    })

    preprocessor = build_preprocessor(train_data)
    preprocessor.fit(train_data)

    transformed = preprocessor.transform(test_data)

    assert transformed.shape[0] == 1


def test_preprocessor_without_scaling(sample_data):
    preprocessor = build_preprocessor(
        sample_data,
        scale_numeric=False,
    )

    transformed = preprocessor.fit_transform(sample_data)

    assert transformed.shape[0] == 4


def test_empty_dataframe():
    with pytest.raises(ValueError):
        detect_feature_types(pd.DataFrame())


def test_non_dataframe_input():
    with pytest.raises(TypeError):
        detect_feature_types([1, 2, 3])


def test_duplicate_columns():
    dataframe = pd.DataFrame(
        [[1, 2]],
        columns=["value", "value"],
    )

    with pytest.raises(ValueError):
        detect_feature_types(dataframe)


def test_all_missing_column():
    dataframe = pd.DataFrame({
        "age": [None, None, None],
    })

    with pytest.raises(ValueError):
        detect_feature_types(dataframe)


def test_datetime_column_is_rejected():
    dataframe = pd.DataFrame({
        "date": pd.to_datetime([
            "2026-01-01",
            "2026-01-02",
        ]),
    })

    with pytest.raises(ValueError):
        detect_feature_types(dataframe)


def test_unsupported_column_type():
    dataframe = pd.DataFrame({
        "values": [
            {"a": 1},
            {"a": 2},
        ],
    })

    with pytest.raises(TypeError):
        detect_feature_types(dataframe)


def test_boolean_column_is_categorical():
    dataframe = pd.DataFrame({
        "active": [True, False, True],
    })

    result = detect_feature_types(dataframe)

    assert result["categorical"] == ["active"]
    assert result["numeric"] == []
