import pandas as pd
import pytest

from quantlyra.business_analytics import (
    InventoryColumns,
    calculate_inventory_metrics,
    inventory_by_dimension,
)


@pytest.fixture
def inventory_data():
    return pd.DataFrame({
        "product": ["Apple", "Banana", "Orange", "Pear"],
        "category": ["Fruit", "Fruit", "Fruit", "Fruit"],
        "quantity": [10, 3, 0, 20],
        "unit_cost": [50, 30, 40, 25],
        "minimum_quantity": [5, 5, 2, 10],
    })


@pytest.fixture
def inventory_columns():
    return InventoryColumns(
        quantity="quantity",
        unit_cost="unit_cost",
        product="product",
        category="category",
        minimum_quantity="minimum_quantity",
    )


def test_calculate_inventory_metrics(
    inventory_data,
    inventory_columns,
):
    result = calculate_inventory_metrics(
        inventory_data,
        inventory_columns,
    )

    assert result.total_units == 33
    assert result.inventory_value == 1090
    assert result.products_count == 4
    assert result.low_stock_count == 1
    assert result.out_of_stock_count == 1


def test_inventory_without_unit_cost(inventory_data):
    columns = InventoryColumns(
        quantity="quantity",
        product="product",
    )

    result = calculate_inventory_metrics(
        inventory_data,
        columns,
    )

    assert result.inventory_value is None
    assert result.total_units == 33


def test_inventory_without_minimum_quantity(inventory_data):
    columns = InventoryColumns(
        quantity="quantity",
        product="product",
    )

    result = calculate_inventory_metrics(
        inventory_data,
        columns,
        low_stock_threshold=5,
    )

    assert result.low_stock_count == 1
    assert result.out_of_stock_count == 1


def test_inventory_by_product(
    inventory_data,
    inventory_columns,
):
    result = inventory_by_dimension(
        inventory_data,
        inventory_columns,
        "product",
    )

    assert result.iloc[0]["product"] == "Orange"
    assert result.iloc[0]["quantity"] == 0


def test_inventory_by_category(
    inventory_data,
    inventory_columns,
):
    result = inventory_by_dimension(
        inventory_data,
        inventory_columns,
        "category",
    )

    assert len(result) == 1
    assert result.iloc[0]["quantity"] == 33


def test_negative_quantity(
    inventory_data,
    inventory_columns,
):
    inventory_data.loc[0, "quantity"] = -1

    with pytest.raises(ValueError):
        calculate_inventory_metrics(
            inventory_data,
            inventory_columns,
        )


def test_negative_threshold(
    inventory_data,
    inventory_columns,
):
    with pytest.raises(ValueError):
        calculate_inventory_metrics(
            inventory_data,
            inventory_columns,
            low_stock_threshold=-1,
        )


def test_negative_unit_cost(
    inventory_data,
    inventory_columns,
):
    inventory_data.loc[0, "unit_cost"] = -10

    with pytest.raises(ValueError):
        calculate_inventory_metrics(
            inventory_data,
            inventory_columns,
        )


def test_invalid_dimension(
    inventory_data,
    inventory_columns,
):
    with pytest.raises(ValueError):
        inventory_by_dimension(
            inventory_data,
            inventory_columns,
            "supplier",
        )
