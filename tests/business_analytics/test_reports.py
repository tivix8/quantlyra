import pandas as pd
import pytest

from quantlyra.business_analytics import (
    InventoryColumns,
    ProcurementColumns,
    SalesColumns,
    build_business_report,
)


@pytest.fixture
def sales_data():
    return pd.DataFrame({
        "date": ["2026-01-01", "2026-01-02"],
        "quantity": [2, 3],
        "price": [100, 50],
        "order_id": [1, 2],
    })


@pytest.fixture
def procurement_data():
    return pd.DataFrame({
        "quantity": [10, 20],
        "unit_cost": [50, 30],
    })


@pytest.fixture
def inventory_data():
    return pd.DataFrame({
        "product": ["Apple", "Banana"],
        "quantity": [10, 3],
        "unit_cost": [50, 30],
    })


def test_build_complete_report(
    sales_data,
    procurement_data,
    inventory_data,
):
    report = build_business_report(
        sales_dataframe=sales_data,
        sales_columns=SalesColumns(
            date="date",
            quantity="quantity",
            unit_price="price",
            order_id="order_id",
        ),
        procurement_dataframe=procurement_data,
        procurement_columns=ProcurementColumns(
            quantity="quantity",
            unit_cost="unit_cost",
        ),
        inventory_dataframe=inventory_data,
        inventory_columns=InventoryColumns(
            quantity="quantity",
            unit_cost="unit_cost",
            product="product",
        ),
    )

    assert report.sales.total_revenue == 350
    assert report.procurement.total_spending == 1100
    assert report.inventory.total_units == 13


def test_build_sales_only_report(sales_data):
    report = build_business_report(
        sales_dataframe=sales_data,
        sales_columns=SalesColumns(
            date="date",
            quantity="quantity",
            unit_price="price",
        ),
    )

    assert report.sales is not None
    assert report.procurement is None
    assert report.inventory is None


def test_report_requires_at_least_one_dataset():
    with pytest.raises(ValueError):
        build_business_report()


def test_report_requires_matching_sales_arguments(sales_data):
    with pytest.raises(ValueError):
        build_business_report(
            sales_dataframe=sales_data,
        )


def test_report_requires_matching_procurement_arguments(
    procurement_data,
):
    with pytest.raises(ValueError):
        build_business_report(
            procurement_dataframe=procurement_data,
        )


def test_report_requires_matching_inventory_arguments(
    inventory_data,
):
    with pytest.raises(ValueError):
        build_business_report(
            inventory_dataframe=inventory_data,
        )


def test_report_rejects_negative_threshold(inventory_data):
    with pytest.raises(ValueError):
        build_business_report(
            inventory_dataframe=inventory_data,
            inventory_columns=InventoryColumns(
                quantity="quantity",
                product="product",
            ),
            low_stock_threshold=-1,
        )
