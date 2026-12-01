from copy import deepcopy

import pandas as pd

from .models import (
    AnalyticsOperation,
    AnalyticsResult,
    AnalyticsStep,
)
from .operations import (
    calculate_column,
    describe_data,
    filter_rows,
    group_data,
    sort_rows,
)


def _execute_operation(
    dataframe: pd.DataFrame,
    operation: AnalyticsOperation,
) -> pd.DataFrame:
    parameters = dict(operation.parameters)
    operation_type = operation.operation_type
    column = operation.column

    if operation_type == "filter":
        if column is None:
            raise ValueError("Column is required for filter")

        if "operator" not in parameters:
            raise ValueError("Parameter 'operator' is required")

        result = filter_rows(
            dataframe,
            column=column,
            operator=parameters.pop("operator"),
            value=parameters.pop("value", None),
        )

    elif operation_type == "sort":
        if "by" not in parameters:
            raise ValueError("Parameter 'by' is required")

        result = sort_rows(
            dataframe,
            by=parameters.pop("by"),
            ascending=parameters.pop("ascending", True),
            na_position=parameters.pop("na_position", "last"),
        )

    elif operation_type == "group":
        if "group_by" not in parameters:
            raise ValueError("Parameter 'group_by' is required")

        if "aggregations" not in parameters:
            raise ValueError("Parameter 'aggregations' is required")

        result = group_data(
            dataframe,
            group_by=parameters.pop("group_by"),
            aggregations=parameters.pop("aggregations"),
        )

    elif operation_type == "calculate":
        if column is None:
            raise ValueError(
                "Column is required for calculate"
            )

        required = {"left_column", "operator"}

        if not required.issubset(parameters):
            raise ValueError(
                "Parameters 'left_column' and 'operator' are required"
            )

        result = calculate_column(
            dataframe,
            target_column=column,
            left_column=parameters.pop("left_column"),
            operator=parameters.pop("operator"),
            right_value=parameters.pop("right_value", None),
            right_column=parameters.pop("right_column", None),
        )

    elif operation_type == "describe":
        result = describe_data(
            dataframe,
            include=parameters.pop("include", None),
        )

    else:
        raise ValueError(
            f"Unsupported analytics operation: {operation_type}"
        )

    if parameters:
        raise ValueError(
            f"Unexpected parameters for {operation_type}: "
            f"{list(parameters.keys())}"
        )

    return result


def analyze_dataframe(
    dataframe: pd.DataFrame,
    operations: list[AnalyticsOperation],
) -> AnalyticsResult:
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError(
            "dataframe must be a pandas DataFrame"
        )

    original_dataframe = dataframe.copy(deep=True)
    current_dataframe = dataframe.copy(deep=True)

    history: list[AnalyticsStep] = []

    for operation in operations:
        if not isinstance(operation, AnalyticsOperation):
            raise TypeError(
                "Each operation must be an AnalyticsOperation instance"
            )

        rows_before = len(current_dataframe)

        current_dataframe = _execute_operation(
            current_dataframe,
            operation,
        )

        history.append(
            AnalyticsStep(
                operation=deepcopy(operation),
                rows_before=rows_before,
                rows_after=len(current_dataframe),
                description=f"Executed {operation.operation_type}",
            )
        )

    return AnalyticsResult(
        original_dataframe=original_dataframe,
        result_dataframe=current_dataframe,
        history=history,
    )