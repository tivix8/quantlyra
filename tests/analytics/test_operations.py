import pandas as pd
import pytest

from quantlyra.analytics.operations import (
    calculate_column,
    describe_data,
    filter_rows,
    group_data,
    sort_rows,
)


@pytest.fixture
def dataframe():
    return pd.DataFrame({
        "category": ["A", "B", "A", "B", "A"],
        "price": [100, 200, 150, 300, 250],
        "quantity": [2, 1, 3, 2, 1],
        "name": ["apple", "banana", "apricot", "berry", "avocado"],
    })


def test_filter_greater_than(dataframe):
    result = filter_rows(
        dataframe, "price", "gt", 150
    )

    assert result["price"].tolist() == [200, 300, 250]


def test_filter_contains(dataframe):
    result = filter_rows(
        dataframe, "name", "contains", "ap"
    )

    assert result["name"].tolist() == ["apple", "apricot"]


def test_filter_in(dataframe):
    result = filter_rows(
        dataframe, "category", "in", ["A"]
    )

    assert len(result) == 3


def test_filter_missing_values():
    df = pd.DataFrame({"value": [1, None, 3]})

    result = filter_rows(df, "value", "isna")

    assert len(result) == 1


def test_filter_invalid_operator(dataframe):
    with pytest.raises(ValueError):
        filter_rows(dataframe, "price", "invalid", 100)


def test_filter_missing_column(dataframe):
    with pytest.raises(ValueError):
        filter_rows(dataframe, "unknown", "eq", 100)


def test_sort_ascending(dataframe):
    result = sort_rows(dataframe, "price")

    assert result["price"].tolist() == [100, 150, 200, 250, 300]


def test_sort_descending(dataframe):
    result = sort_rows(
        dataframe,
        "price",
        ascending=False,
    )

    assert result["price"].tolist() == [300, 250, 200, 150, 100]


def test_group_sum(dataframe):
    result = group_data(
        dataframe,
        group_by=["category"],
        aggregations={"price": ["sum"]},
    )

    values = dict(zip(result["category"], result["price_sum"]))

    assert values == {"A": 500, "B": 500}


def test_group_multiple_aggregations(dataframe):
    result = group_data(
        dataframe,
        group_by=["category"],
        aggregations={
            "price": ["sum", "mean"],
            "quantity": ["sum"],
        },
    )

    assert {
        "price_sum",
        "price_mean",
        "quantity_sum",
    }.issubset(result.columns)


def test_group_invalid_aggregation(dataframe):
    with pytest.raises(ValueError):
        group_data(
            dataframe,
            ["category"],
            {"price": ["invalid"]},
        )


def test_calculate_with_scalar(dataframe):
    result = calculate_column(
        dataframe,
        target_column="total",
        left_column="price",
        operator="multiply",
        right_value=2,
    )

    assert result["total"].tolist() == [200, 400, 300, 600, 500]


def test_calculate_with_column(dataframe):
    result = calculate_column(
        dataframe,
        target_column="total",
        left_column="price",
        operator="multiply",
        right_column="quantity",
    )

    assert result["total"].tolist() == [200, 200, 450, 600, 250]


def test_calculate_invalid_operator(dataframe):
    with pytest.raises(ValueError):
        calculate_column(
            dataframe,
            "total",
            "price",
            "power",
            right_value=2,
        )


def test_calculate_non_numeric_column():
    df = pd.DataFrame({"name": ["A", "B"]})

    with pytest.raises(TypeError):
        calculate_column(
            df,
            "result",
            "name",
            "add",
            right_value=2,
        )


def test_describe(dataframe):
    result = describe_data(dataframe)

    assert "mean" in result.index
    assert "price" in result.columns