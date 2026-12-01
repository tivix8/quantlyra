import pandas as pd

from .models import InventoryColumns, InventoryMetrics
from .sales import _numeric_series, _require_columns, _validate_dataframe


def calculate_inventory_metrics(
    dataframe: pd.DataFrame,
    columns: InventoryColumns,
    low_stock_threshold: float = 5,
) -> InventoryMetrics:
    _validate_dataframe(dataframe)

    if low_stock_threshold < 0:
        raise ValueError("Low stock threshold cannot be negative")

    _require_columns(
        dataframe,
        [
            columns.quantity,
            columns.unit_cost,
            columns.product,
            columns.category,
            columns.minimum_quantity,
        ],
    )

    quantity = _numeric_series(dataframe, columns.quantity)

    if (quantity < 0).any():
        raise ValueError("Inventory quantity cannot be negative")

    if columns.minimum_quantity is not None:
        minimum_quantity = _numeric_series(
            dataframe,
            columns.minimum_quantity,
        )

        if (minimum_quantity < 0).any():
            raise ValueError("Minimum quantity cannot be negative")
    else:
        minimum_quantity = pd.Series(
            low_stock_threshold,
            index=dataframe.index,
            dtype=float,
        )

    low_stock_mask = (
        (quantity > 0)
        & (quantity <= minimum_quantity)
    )

    out_of_stock_mask = quantity == 0

    inventory_value = None

    if columns.unit_cost is not None:
        unit_cost = _numeric_series(dataframe, columns.unit_cost)

        if (unit_cost < 0).any():
            raise ValueError("Unit cost cannot be negative")

        inventory_value = float((quantity * unit_cost).sum())

    products_count = (
        int(dataframe[columns.product].nunique())
        if columns.product is not None
        else len(dataframe)
    )

    return InventoryMetrics(
        total_units=float(quantity.sum()),
        inventory_value=inventory_value,
        products_count=products_count,
        low_stock_count=int(low_stock_mask.sum()),
        out_of_stock_count=int(out_of_stock_mask.sum()),
    )


def inventory_by_dimension(
    dataframe: pd.DataFrame,
    columns: InventoryColumns,
    dimension: str = "product",
) -> pd.DataFrame:
    _validate_dataframe(dataframe)

    if dimension not in ("product", "category"):
        raise ValueError("Dimension must be 'product' or 'category'")

    dimension_column = getattr(columns, dimension)

    if dimension_column is None:
        raise ValueError(f"{dimension} column is not configured")

    _require_columns(
        dataframe,
        [dimension_column, columns.quantity, columns.unit_cost],
    )

    quantity = _numeric_series(dataframe, columns.quantity)

    if (quantity < 0).any():
        raise ValueError("Inventory quantity cannot be negative")

    result = pd.DataFrame({
        dimension_column: dataframe[dimension_column],
        "quantity": quantity,
    })

    aggregations = {
        "quantity": ("quantity", "sum"),
    }

    if columns.unit_cost is not None:
        unit_cost = _numeric_series(dataframe, columns.unit_cost)

        if (unit_cost < 0).any():
            raise ValueError("Unit cost cannot be negative")

        result["inventory_value"] = quantity * unit_cost
        aggregations["inventory_value"] = ("inventory_value", "sum")

    return (
        result.groupby(dimension_column, dropna=False)
        .agg(**aggregations)
        .sort_values("quantity", ascending=True)
        .reset_index()
    )
