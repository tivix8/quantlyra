import pandas as pd

from .inventory import calculate_inventory_metrics
from .models import (
    BusinessAnalyticsReport,
    InventoryColumns,
    ProcurementColumns,
    SalesColumns,
)
from .procurement import calculate_procurement_metrics
from .sales import calculate_sales_metrics


def build_business_report(
    sales_dataframe: pd.DataFrame | None = None,
    sales_columns: SalesColumns | None = None,
    procurement_dataframe: pd.DataFrame | None = None,
    procurement_columns: ProcurementColumns | None = None,
    inventory_dataframe: pd.DataFrame | None = None,
    inventory_columns: InventoryColumns | None = None,
    low_stock_threshold: float = 5,
) -> BusinessAnalyticsReport:
    if low_stock_threshold < 0:
        raise ValueError("Low stock threshold cannot be negative")

    if (sales_dataframe is None) != (sales_columns is None):
        raise ValueError(
            "Sales dataframe and columns must be provided together"
        )

    if (procurement_dataframe is None) != (procurement_columns is None):
        raise ValueError(
            "Procurement dataframe and columns must be provided together"
        )

    if (inventory_dataframe is None) != (inventory_columns is None):
        raise ValueError(
            "Inventory dataframe and columns must be provided together"
        )

    if all(
        dataframe is None
        for dataframe in (
            sales_dataframe,
            procurement_dataframe,
            inventory_dataframe,
        )
    ):
        raise ValueError("At least one analytics dataset is required")

    report = BusinessAnalyticsReport()

    if sales_dataframe is not None:
        report.sales = calculate_sales_metrics(
            sales_dataframe,
            sales_columns,
        )

    if procurement_dataframe is not None:
        report.procurement = calculate_procurement_metrics(
            procurement_dataframe,
            procurement_columns,
        )

    if inventory_dataframe is not None:
        report.inventory = calculate_inventory_metrics(
            inventory_dataframe,
            inventory_columns,
            low_stock_threshold,
        )

    return report
