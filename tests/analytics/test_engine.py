import pandas as pd
import pytest

from quantlyra.analytics import (
    AnalyticsOperation,
    analyze_dataframe,
)


@pytest.fixture
def dataframe():
    return pd.DataFrame({
        "category": ["A", "B", "A", "B"],
        "price": [100, 200, 150, 300],
        "quantity": [2, 1, 3, 2],
    })


def test_empty_pipeline(dataframe):
    result = analyze_dataframe(dataframe, [])

    pd.testing.assert_frame_equal(
        result.original_dataframe,
        dataframe,
    )

    pd.testing.assert_frame_equal(
        result.result_dataframe,
        dataframe,
    )

    assert result.operations_count == 0


def test_sequential_operations(dataframe):
    operations = [
        AnalyticsOperation(
            operation_type="filter",
            column="price",
            parameters={
                "operator": "gt",
                "value": 100,
            },
        ),
        AnalyticsOperation(
            operation_type="calculate",
            column="total",
            parameters={
                "left_column": "price",
                "operator": "multiply",
                "right_column": "quantity",
            },
        ),
        AnalyticsOperation(
            operation_type="sort",
            parameters={
                "by": "total",
                "ascending": False,
            },
        ),
    ]

    result = analyze_dataframe(dataframe, operations)

    assert result.result_dataframe["total"].tolist() == [
        600, 450, 200
    ]

    assert result.operations_count == 3


def test_history_tracks_row_counts(dataframe):
    operations = [
        AnalyticsOperation(
            operation_type="filter",
            column="price",
            parameters={
                "operator": "gt",
                "value": 150,
            },
        )
    ]

    result = analyze_dataframe(dataframe, operations)

    step = result.history[0]

    assert step.rows_before == 4
    assert step.rows_after == 2


def test_original_dataframe_is_not_modified(dataframe):
    original = dataframe.copy(deep=True)

    operations = [
        AnalyticsOperation(
            operation_type="filter",
            column="price",
            parameters={
                "operator": "gt",
                "value": 150,
            },
        )
    ]

    analyze_dataframe(dataframe, operations)

    pd.testing.assert_frame_equal(dataframe, original)


def test_invalid_operation_type(dataframe):
    operations = [
        AnalyticsOperation(
            operation_type="unknown",
        )
    ]

    with pytest.raises(ValueError):
        analyze_dataframe(dataframe, operations)


def test_missing_required_parameter(dataframe):
    operations = [
        AnalyticsOperation(
            operation_type="filter",
            column="price",
            parameters={},
        )
    ]

    with pytest.raises(ValueError):
        analyze_dataframe(dataframe, operations)


def test_unexpected_parameter(dataframe):
    operations = [
        AnalyticsOperation(
            operation_type="sort",
            parameters={
                "by": "price",
                "unknown": True,
            },
        )
    ]

    with pytest.raises(ValueError):
        analyze_dataframe(dataframe, operations)


def test_invalid_operation_object(dataframe):
    with pytest.raises(TypeError):
        analyze_dataframe(dataframe, ["filter"])