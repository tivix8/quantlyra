import pandas as pd

from .models import SalesColumns, SalesMetrics


def _validate_dataframe(dataframe: pd.DataFrame) -> None:
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")

    if dataframe.empty:
        raise ValueError("DataFrame is empty")


def _require_columns(
    dataframe: pd.DataFrame,
    columns: list[str | None]
) -> None:
    missing = [
        column for column in columns
        if column is not None and column not in dataframe.columns
    ]

    if missing:
        raise KeyError(f"Missing columns: {missing}")


def _numeric_series(
    dataframe: pd.DataFrame,
    column: str
) -> pd.Series:
    values = pd.to_numeric(dataframe[column], errors="coerce")

    if values.isna().any():
        raise ValueError(
            f"Column '{column}' contains missing or non-numeric values"
        )

    if not values.map(lambda value: pd.notna(value) and abs(value) != float("inf")).all():
        raise ValueError(f"Column '{column}' contains infinite values")

    return values.astype(float)


def _sales_values(
    dataframe: pd.DataFrame,
    columns: SalesColumns
) -> tuple[pd.Series, pd.Series]:
    quantity = _numeric_series(dataframe, columns.quantity)

    if (quantity < 0).any():
        raise ValueError("Sales quantity cannot be negative")

    if columns.revenue is not None:
        revenue = _numeric_series(dataframe, columns.revenue)
    else:
        price = _numeric_series(dataframe, columns.unit_price)

        if (price < 0).any():
            raise ValueError("Unit price cannot be negative")

        revenue = quantity * price

    if (revenue < 0).any():
        raise ValueError("Revenue cannot be negative")

    return quantity, revenue


def calculate_sales_metrics(
    dataframe: pd.DataFrame,
    columns: SalesColumns
) -> SalesMetrics:
    _validate_dataframe(dataframe)

    _require_columns(
        dataframe,
        [
            columns.quantity,
            columns.date,
            columns.order_id,
            columns.unit_price,
            columns.revenue,
        ],
    )

    quantity, revenue = _sales_values(dataframe, columns)

    transactions_count = (
        int(dataframe[columns.order_id].nunique())
        if columns.order_id is not None
        else len(dataframe)
    )

    total_revenue = float(revenue.sum())

    average_order_value = (
        total_revenue / transactions_count
        if columns.order_id is not None and transactions_count > 0
        else None
    )

    return SalesMetrics(
        total_revenue=total_revenue,
        units_sold=float(quantity.sum()),
        transactions_count=transactions_count,
        average_order_value=average_order_value,
        rows_count=len(dataframe),
    )


def sales_by_dimension(
    dataframe: pd.DataFrame,
    columns: SalesColumns,
    dimension: str
) -> pd.DataFrame:
    _validate_dataframe(dataframe)

    if dimension not in ("product", "category"):
        raise ValueError("Dimension must be 'product' or 'category'")

    dimension_column = getattr(columns, dimension)

    if dimension_column is None:
        raise ValueError(f"{dimension} column is not configured")

    _require_columns(
        dataframe,
        [dimension_column, columns.quantity, columns.unit_price, columns.revenue],
    )

    quantity, revenue = _sales_values(dataframe, columns)

    result = pd.DataFrame({
        dimension_column: dataframe[dimension_column],
        "quantity_sold": quantity,
        "revenue": revenue,
    })

    return (
        result.groupby(dimension_column, dropna=False)
        .agg(
            quantity_sold=("quantity_sold", "sum"),
            revenue=("revenue", "sum"),
        )
        .sort_values("revenue", ascending=False)
        .reset_index()
    )


def sales_over_time(
    dataframe: pd.DataFrame,
    columns: SalesColumns,
    frequency: str = "D",
) -> pd.DataFrame:
    _validate_dataframe(dataframe)

    _require_columns(
        dataframe,
        [columns.date, columns.quantity, columns.unit_price, columns.revenue],
    )

    frequency_aliases = {
    "D": "D",
    "W": "W",
    "M": "ME",
    "ME": "ME",
    }

    if frequency not in frequency_aliases:
        raise ValueError("Frequency must be 'D', 'W', 'M' or 'ME'")

    frequency = frequency_aliases[frequency]

    dates = pd.to_datetime(
    dataframe[columns.date],
    format="mixed",
    errors="coerce",
    )

    if dates.isna().any():
        raise ValueError("Date column contains invalid or missing values")

    quantity, revenue = _sales_values(dataframe, columns)

    result = pd.DataFrame({
        "date": dates,
        "quantity_sold": quantity,
        "revenue": revenue,
    })

    result = (
        result.set_index("date")
        .resample(frequency)
        .agg(
            quantity_sold=("quantity_sold", "sum"),
            revenue=("revenue", "sum"),
        )
        .reset_index()
    )

    return result
