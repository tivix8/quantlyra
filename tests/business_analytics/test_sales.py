import pandas as pd
import pytest

from quantlyra.business_analytics import (
    SalesColumns,
    calculate_sales_metrics,
    sales_by_dimension,
    sales_over_time,
)


@pytest.fixture
def sales_data():
    return pd.DataFrame({
        "date": [
            "2026-01-01",
            "2026-01-01",
            "2026-01-02",
            "2026-02-01",
        ],
        "order_id": [1, 1, 2, 3],
        "product": ["Apple", "Banana", "Apple", "Orange"],
        "category": ["Fruit", "Fruit", "Fruit", "Fruit"],
        "quantity": [2, 3, 1, 4],
        "price": [100, 50, 100, 75],
    })


@pytest.fixture
def sales_columns():
    return SalesColumns(
        date="date",
        order_id="order_id",
        product="product",
        category="category",
        quantity="quantity",
        unit_price="price",
    )


def test_calculate_sales_metrics(sales_data, sales_columns):
    result = calculate_sales_metrics(sales_data, sales_columns)

    assert result.total_revenue == 750
    assert result.units_sold == 10
    assert result.transactions_count == 3
    assert result.average_order_value == 250
    assert result.rows_count == 4


def test_sales_metrics_without_order_id(sales_data):
    columns = SalesColumns(
        date="date",
        quantity="quantity",
        unit_price="price",
    )

    result = calculate_sales_metrics(sales_data, columns)

    assert result.transactions_count == 4
    assert result.average_order_value is None


def test_sales_by_product(sales_data, sales_columns):
    result = sales_by_dimension(
        sales_data,
        sales_columns,
        "product",
    )

    assert sorted(result["revenue"].tolist(), reverse=True) == [300, 300, 150]


def test_sales_by_category(sales_data, sales_columns):
    result = sales_by_dimension(
        sales_data,
        sales_columns,
        "category",
    )

    assert len(result) == 1
    assert result.iloc[0]["category"] == "Fruit"
    assert result.iloc[0]["quantity_sold"] == 10


def test_sales_by_unconfigured_dimension(sales_data):
    columns = SalesColumns(
        date="date",
        quantity="quantity",
        unit_price="price",
    )

    with pytest.raises(ValueError):
        sales_by_dimension(sales_data, columns, "product")


def test_sales_over_time(sales_data, sales_columns):
    result = sales_over_time(
        sales_data,
        sales_columns,
        frequency="D",
    )

    assert len(result) == 32
    assert result.iloc[0]["revenue"] == 350
    assert result.iloc[1]["revenue"] == 100
    assert result.iloc[-1]["revenue"] == 300


def test_invalid_frequency(sales_data, sales_columns):
    with pytest.raises(ValueError):
        sales_over_time(
            sales_data,
            sales_columns,
            frequency="Y",
        )


def test_negative_quantity(sales_data, sales_columns):
    sales_data.loc[0, "quantity"] = -1

    with pytest.raises(ValueError):
        calculate_sales_metrics(sales_data, sales_columns)


def test_missing_column(sales_data):
    columns = SalesColumns(
        date="date",
        quantity="missing",
        unit_price="price",
    )

    with pytest.raises(KeyError):
        calculate_sales_metrics(sales_data, columns)


def test_invalid_dates(sales_data, sales_columns):
    sales_data.loc[0, "date"] = "invalid"

    with pytest.raises(ValueError):
        sales_over_time(sales_data, sales_columns)
