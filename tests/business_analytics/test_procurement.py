import pandas as pd
import pytest

from quantlyra.business_analytics import (
    ProcurementColumns,
    calculate_procurement_metrics,
    procurement_by_dimension,
    procurement_over_time,
)


@pytest.fixture
def procurement_data():
    return pd.DataFrame({
        "date": [
            "2026-01-01",
            "2026-01-10",
            "2026-02-01",
        ],
        "supplier": ["A", "B", "A"],
        "product": ["Apple", "Banana", "Apple"],
        "quantity": [10, 20, 5],
        "unit_cost": [50, 30, 60],
    })


@pytest.fixture
def procurement_columns():
    return ProcurementColumns(
        quantity="quantity",
        unit_cost="unit_cost",
        date="date",
        supplier="supplier",
        product="product",
    )


def test_calculate_procurement_metrics(
    procurement_data,
    procurement_columns,
):
    result = calculate_procurement_metrics(
        procurement_data,
        procurement_columns,
    )

    assert result.total_spending == 1400
    assert result.units_purchased == 35
    assert result.purchases_count == 3
    assert result.average_purchase_cost == pytest.approx(1400 / 3)
    assert result.rows_count == 3


def test_procurement_by_supplier(
    procurement_data,
    procurement_columns,
):
    result = procurement_by_dimension(
        procurement_data,
        procurement_columns,
        "supplier",
    )

    assert result.iloc[0]["supplier"] == "A"
    assert result.iloc[0]["total_cost"] == 800
    assert result.iloc[1]["supplier"] == "B"


def test_procurement_by_product(
    procurement_data,
    procurement_columns,
):
    result = procurement_by_dimension(
        procurement_data,
        procurement_columns,
        "product",
    )

    assert result.iloc[0]["product"] == "Apple"
    assert result.iloc[0]["total_cost"] == 800


def test_procurement_over_time(
    procurement_data,
    procurement_columns,
):
    result = procurement_over_time(
        procurement_data,
        procurement_columns,
    )

    assert len(result) == 2
    assert result.iloc[0]["total_cost"] == 1100
    assert result.iloc[1]["total_cost"] == 300


def test_procurement_without_date(procurement_data):
    columns = ProcurementColumns(
        quantity="quantity",
        unit_cost="unit_cost",
    )

    with pytest.raises(ValueError):
        procurement_over_time(
            procurement_data,
            columns,
        )


def test_negative_quantity(
    procurement_data,
    procurement_columns,
):
    procurement_data.loc[0, "quantity"] = -1

    with pytest.raises(ValueError):
        calculate_procurement_metrics(
            procurement_data,
            procurement_columns,
        )


def test_invalid_frequency(
    procurement_data,
    procurement_columns,
):
    with pytest.raises(ValueError):
        procurement_over_time(
            procurement_data,
            procurement_columns,
            frequency="Y",
        )


def test_total_cost_mode():
    dataframe = pd.DataFrame({
        "quantity": [2, 3],
        "total_cost": [100, 150],
    })

    columns = ProcurementColumns(
        quantity="quantity",
        total_cost="total_cost",
    )

    result = calculate_procurement_metrics(dataframe, columns)

    assert result.total_spending == 250
    assert result.units_purchased == 5


def test_both_cost_modes_are_rejected():
    with pytest.raises(ValueError):
        ProcurementColumns(
            quantity="quantity",
            unit_cost="unit_cost",
            total_cost="total_cost",
        )
