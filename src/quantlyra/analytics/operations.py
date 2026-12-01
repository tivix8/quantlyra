from typing import Any

import pandas as pd
from pandas.api import types as ptypes


def _validate_column(
    dataframe: pd.DataFrame,
    column: str,
) -> None:
    if column not in dataframe.columns:
        raise ValueError(f"Column '{column}' not found")


def filter_rows(
    dataframe: pd.DataFrame,
    column: str,
    operator: str,
    value: Any = None,
) -> pd.DataFrame:
    _validate_column(dataframe, column)

    series = dataframe[column]

    if operator == "isna":
        mask = series.isna()

    elif operator == "notna":
        mask = series.notna()

    elif operator == "in":
        if not isinstance(value, (list, tuple, set)):
            raise TypeError("Value for 'in' must be a collection")
        mask = series.isin(value)

    elif operator == "not_in":
        if not isinstance(value, (list, tuple, set)):
            raise TypeError("Value for 'not_in' must be a collection")
        mask = ~series.isin(value)

    elif operator in {"contains", "startswith", "endswith"}:
        if not isinstance(value, str):
            raise TypeError(f"Value for '{operator}' must be a string")

        text = series.astype("string")

        if operator == "contains":
            mask = text.str.contains(value, regex=False, na=False)
        elif operator == "startswith":
            mask = text.str.startswith(value, na=False)
        else:
            mask = text.str.endswith(value, na=False)

    else:
        comparisons = {
            "eq": lambda: series == value,
            "ne": lambda: series != value,
            "gt": lambda: series > value,
            "ge": lambda: series >= value,
            "lt": lambda: series < value,
            "le": lambda: series <= value,
        }

        if operator not in comparisons:
            raise ValueError(f"Unsupported filter operator: {operator}")

        mask = comparisons[operator]()

    return dataframe.loc[mask.fillna(False)].copy()


def sort_rows(
    dataframe: pd.DataFrame,
    by: str | list[str],
    ascending: bool | list[bool] = True,
    na_position: str = "last",
) -> pd.DataFrame:
    columns = [by] if isinstance(by, str) else by

    if not columns:
        raise ValueError("At least one sorting column is required")

    for column in columns:
        _validate_column(dataframe, column)

    if na_position not in {"first", "last"}:
        raise ValueError("na_position must be 'first' or 'last'")

    return dataframe.sort_values(
        by=columns,
        ascending=ascending,
        na_position=na_position,
    ).copy()


def group_data(
    dataframe: pd.DataFrame,
    group_by: list[str],
    aggregations: dict[str, list[str]],
) -> pd.DataFrame:
    if not group_by:
        raise ValueError("At least one grouping column is required")

    if not aggregations:
        raise ValueError("At least one aggregation is required")

    for column in group_by:
        _validate_column(dataframe, column)

    allowed_functions = {
        "sum",
        "mean",
        "median",
        "min",
        "max",
        "count",
        "nunique",
    }

    normalized_aggregations = {}

    for column, functions in aggregations.items():
        _validate_column(dataframe, column)

        if not functions:
            raise ValueError(
                f"At least one aggregation is required for '{column}'"
            )

        for function in functions:
            if function not in allowed_functions:
                raise ValueError(
                    f"Unsupported aggregation: {function}"
                )

        normalized_aggregations[column] = functions

    grouped = dataframe.groupby(
        group_by,
        dropna=False,
        sort=False,
    ).agg(normalized_aggregations)

    grouped.columns = [
        f"{column}_{function}"
        for column, function in grouped.columns
    ]

    return grouped.reset_index()


def calculate_column(
    dataframe: pd.DataFrame,
    target_column: str,
    left_column: str,
    operator: str,
    right_value: Any = None,
    right_column: str | None = None,
) -> pd.DataFrame:
    _validate_column(dataframe, left_column)

    if right_column is not None:
        _validate_column(dataframe, right_column)

    if right_column is not None and right_value is not None:
        raise ValueError(
            "Specify either right_column or right_value, not both"
        )

    if right_column is None and right_value is None:
        raise ValueError(
            "Either right_column or right_value must be provided"
        )

    left = dataframe[left_column]
    right = (
        dataframe[right_column]
        if right_column is not None
        else right_value
    )

    if (
        not ptypes.is_numeric_dtype(left.dtype)
        or ptypes.is_bool_dtype(left.dtype)
    ):
        raise TypeError("Left column must have a numeric dtype")

    if right_column is not None:
        if (
            not ptypes.is_numeric_dtype(right.dtype)
            or ptypes.is_bool_dtype(right.dtype)
        ):
            raise TypeError("Right column must have a numeric dtype")
    elif not isinstance(right_value, (int, float)):
        raise TypeError("Right value must be numeric")

    operations = {
        "add": lambda: left + right,
        "subtract": lambda: left - right,
        "multiply": lambda: left * right,
        "divide": lambda: left / right,
    }

    if operator not in operations:
        raise ValueError(
            f"Unsupported calculation operator: {operator}"
        )

    result = dataframe.copy(deep=True)
    result[target_column] = operations[operator]()

    return result


def describe_data(
    dataframe: pd.DataFrame,
    include: str | list[str] | None = None,
) -> pd.DataFrame:
    if dataframe.empty:
        raise ValueError("Cannot describe an empty DataFrame")

    return dataframe.describe(include=include)