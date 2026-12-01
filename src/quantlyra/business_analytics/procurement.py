import pandas as pd

from .models import ProcurementColumns, ProcurementMetrics
from .sales import _numeric_series, _require_columns, _validate_dataframe


def _procurement_values(
    dataframe: pd.DataFrame,
    columns: ProcurementColumns,
) -> tuple[pd.Series, pd.Series]:
    quantity = _numeric_series(dataframe, columns.quantity)

    if (quantity < 0).any():
        raise ValueError("Procurement quantity cannot be negative")

    if columns.total_cost is not None:
        total_cost = _numeric_series(dataframe, columns.total_cost)
    else:
        unit_cost = _numeric_series(dataframe, columns.unit_cost)

        if (unit_cost < 0).any():
            raise ValueError("Unit cost cannot be negative")

        total_cost = quantity * unit_cost

    if (total_cost < 0).any():
        raise ValueError("Total cost cannot be negative")

    return quantity, total_cost


def calculate_procurement_metrics(
    dataframe: pd.DataFrame,
    columns: ProcurementColumns,
) -> ProcurementMetrics:
    _validate_dataframe(dataframe)

    _require_columns(
        dataframe,
        [
            columns.quantity,
            columns.unit_cost,
            columns.total_cost,
        ],
    )

    quantity, total_cost = _procurement_values(dataframe, columns)

    total_spending = float(total_cost.sum())

    return ProcurementMetrics(
        total_spending=total_spending,
        units_purchased=float(quantity.sum()),
        purchases_count=len(dataframe),
        average_purchase_cost=total_spending / len(dataframe),
        rows_count=len(dataframe),
    )


def procurement_by_dimension(
    dataframe: pd.DataFrame,
    columns: ProcurementColumns,
    dimension: str,
) -> pd.DataFrame:
    _validate_dataframe(dataframe)

    if dimension not in ("supplier", "product"):
        raise ValueError("Dimension must be 'supplier' or 'product'")

    dimension_column = getattr(columns, dimension)

    if dimension_column is None:
        raise ValueError(f"{dimension} column is not configured")

    _require_columns(
        dataframe,
        [
            dimension_column,
            columns.quantity,
            columns.unit_cost,
            columns.total_cost,
        ],
    )

    quantity, total_cost = _procurement_values(dataframe, columns)

    result = pd.DataFrame({
        dimension_column: dataframe[dimension_column],
        "quantity_purchased": quantity,
        "total_cost": total_cost,
    })

    return (
        result.groupby(dimension_column, dropna=False)
        .agg(
            quantity_purchased=("quantity_purchased", "sum"),
            total_cost=("total_cost", "sum"),
        )
        .sort_values("total_cost", ascending=False)
        .reset_index()
    )


def procurement_over_time(
    dataframe: pd.DataFrame,
    columns: ProcurementColumns,
    frequency: str = "M",
) -> pd.DataFrame:
    _validate_dataframe(dataframe)

    if columns.date is None:
        raise ValueError("Date column is not configured")

    frequency_aliases = {
    "D": "D",
    "W": "W",
    "M": "ME",
        "ME": "ME",
    }

    if frequency not in frequency_aliases:
        raise ValueError("Frequency must be 'D', 'W', 'M' or 'ME'")

    frequency = frequency_aliases[frequency]
    _require_columns(
        dataframe,
        [
            columns.date,
            columns.quantity,
            columns.unit_cost,
            columns.total_cost,
        ],
    )

    dates = pd.to_datetime(
    dataframe[columns.date],
    format="mixed",
    errors="coerce",
    )

    if dates.isna().any():
        raise ValueError("Date column contains invalid or missing values")

    quantity, total_cost = _procurement_values(dataframe, columns)

    result = pd.DataFrame({
        "date": dates,
        "quantity_purchased": quantity,
        "total_cost": total_cost,
    })

    return (
        result.set_index("date")
        .resample(frequency)
        .agg(
            quantity_purchased=("quantity_purchased", "sum"),
            total_cost=("total_cost", "sum"),
        )
        .reset_index()
    )
