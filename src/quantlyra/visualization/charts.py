from typing import Any

import numpy as np
import pandas as pd

from quantlyra.visualization.models import (
    AggregationType,
    ChartConfig,
    ChartResult,
    ChartType,
)


def _to_python(value: Any) -> Any:
    if value is None or pd.isna(value):
        return None

    if isinstance(value, np.generic):
        return _to_python(value.item())

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    if isinstance(value, (pd.Timedelta,)):
        return str(value)

    if isinstance(value, dict):
        return {
            str(key): _to_python(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple, np.ndarray)):
        return [_to_python(item) for item in value]

    if isinstance(value, (str, int, float, bool)):
        return value

    return str(value)


def _validate_dataframe(
    dataframe: pd.DataFrame,
    config: ChartConfig,
) -> None:
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("dataframe must be a pandas DataFrame")

    if dataframe.empty:
        raise ValueError("dataframe cannot be empty")

    if not isinstance(config, ChartConfig):
        raise TypeError("config must be a ChartConfig instance")

    if not dataframe.columns.is_unique:
        raise ValueError("DataFrame columns must be unique")

    required_columns = []

    if config.x_column is not None:
        required_columns.append(config.x_column)

    required_columns.extend(config.y_columns)

    if config.color_column is not None:
        required_columns.append(config.color_column)

    missing_columns = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Columns not found in DataFrame: {missing_columns}"
        )


def _require_columns(
    config: ChartConfig,
    require_x: bool = True,
    min_y: int = 1,
) -> None:
    if require_x and config.x_column is None:
        raise ValueError("x_column is required for this chart type")

    if len(config.y_columns) < min_y:
        raise ValueError(
            f"At least {min_y} y_column(s) required"
        )


def _aggregate(
    dataframe: pd.DataFrame,
    config: ChartConfig,
) -> pd.DataFrame:
    if config.aggregation is None:
        return dataframe.copy()

    if config.x_column is None:
        raise ValueError(
            "x_column is required when aggregation is enabled"
        )

    aggregation_functions = {
        AggregationType.SUM: "sum",
        AggregationType.MEAN: "mean",
        AggregationType.MEDIAN: "median",
        AggregationType.COUNT: "count",
        AggregationType.MIN: "min",
        AggregationType.MAX: "max",
    }

    aggregation = aggregation_functions[config.aggregation]

    columns = list(config.y_columns)

    if config.color_column is not None:
        columns.append(config.color_column)

    result = (
        dataframe
        .groupby(config.x_column, dropna=False)[columns]
        .agg(aggregation)
        .reset_index()
    )

    return result


def _sort_and_limit(
    dataframe: pd.DataFrame,
    config: ChartConfig,
) -> pd.DataFrame:
    result = dataframe.copy()

    if config.sort_ascending is not None:
        if config.x_column is not None:
            result = result.sort_values(
                by=config.x_column,
                ascending=config.sort_ascending,
                kind="stable",
            )

    if config.limit is not None:
        result = result.head(config.limit)

    return result


def _build_standard_chart(
    dataframe: pd.DataFrame,
    config: ChartConfig,
) -> ChartResult:
    _require_columns(config)

    result_data = _aggregate(dataframe, config)
    result_data = _sort_and_limit(result_data, config)

    columns = [config.x_column, *config.y_columns]

    if config.color_column is not None:
        columns.append(config.color_column)

    records = result_data[columns].to_dict(orient="records")

    return ChartResult(
        chart_type=config.chart_type,
        data=[
            {
                key: _to_python(value)
                for key, value in record.items()
            }
            for record in records
        ],
        title=config.title,
        x_label=config.x_column,
        y_label=", ".join(config.y_columns),
        series=config.y_columns,
        metadata={
            "row_count": len(records),
            "color_column": config.color_column,
            "aggregation": (
                config.aggregation.value
                if config.aggregation is not None
                else None
            ),
        },
    )


def _build_scatter_chart(
    dataframe: pd.DataFrame,
    config: ChartConfig,
) -> ChartResult:
    _require_columns(config)

    columns = [config.x_column, *config.y_columns]

    if config.color_column is not None:
        columns.append(config.color_column)

    result_data = dataframe[columns].copy()

    for column in [config.x_column, *config.y_columns]:
        result_data[column] = pd.to_numeric(
            result_data[column],
            errors="coerce",
        )

    result_data = result_data.dropna(
        subset=[config.x_column, *config.y_columns]
    )

    result_data = _sort_and_limit(result_data, config)

    records = [
        {
            key: _to_python(value)
            for key, value in record.items()
        }
        for record in result_data.to_dict(orient="records")
    ]

    return ChartResult(
        chart_type=ChartType.SCATTER,
        data=records,
        title=config.title,
        x_label=config.x_column,
        y_label=", ".join(config.y_columns),
        series=config.y_columns,
        metadata={
            "row_count": len(records),
            "color_column": config.color_column,
        },
    )


def _build_histogram(
    dataframe: pd.DataFrame,
    config: ChartConfig,
) -> ChartResult:
    _require_columns(config, require_x=False)

    if len(config.y_columns) != 1:
        raise ValueError(
            "Histogram requires exactly one y_column"
        )

    column = config.y_columns[0]

    values = pd.to_numeric(
        dataframe[column],
        errors="coerce",
    ).dropna()

    if values.empty:
        raise ValueError(
            "Histogram requires at least one numeric value"
        )

    bins = config.options.get("bins", 10)

    if (
        isinstance(bins, bool)
        or not isinstance(bins, int)
        or bins <= 0
    ):
        raise ValueError("bins must be a positive integer")

    counts, edges = np.histogram(values, bins=bins)

    records = [
        {
            "bin_start": _to_python(edges[index]),
            "bin_end": _to_python(edges[index + 1]),
            "count": int(counts[index]),
        }
        for index in range(len(counts))
    ]

    return ChartResult(
        chart_type=ChartType.HISTOGRAM,
        data=records,
        title=config.title,
        x_label=column,
        y_label="Frequency",
        series=["count"],
        metadata={
            "bins": bins,
            "total_values": len(values),
        },
    )


def _build_box_chart(
    dataframe: pd.DataFrame,
    config: ChartConfig,
) -> ChartResult:
    _require_columns(config, require_x=False)

    records = []

    for column in config.y_columns:
        values = pd.to_numeric(
            dataframe[column],
            errors="coerce",
        ).dropna()

        if values.empty:
            continue

        quantiles = values.quantile(
            [0.25, 0.5, 0.75]
        )

        records.append({
            "column": column,
            "min": _to_python(values.min()),
            "q1": _to_python(quantiles.loc[0.25]),
            "median": _to_python(quantiles.loc[0.5]),
            "q3": _to_python(quantiles.loc[0.75]),
            "max": _to_python(values.max()),
            "count": len(values),
        })

    if not records:
        raise ValueError(
            "Box plot requires at least one numeric value"
        )

    return ChartResult(
        chart_type=ChartType.BOX,
        data=records,
        title=config.title,
        x_label="Columns",
        y_label="Values",
        series=config.y_columns,
        metadata={
            "column_count": len(records),
        },
    )


def _build_pie_chart(
    dataframe: pd.DataFrame,
    config: ChartConfig,
) -> ChartResult:
    _require_columns(config)

    if len(config.y_columns) != 1:
        raise ValueError(
            "Pie chart requires exactly one y_column"
        )

    x_column = config.x_column
    y_column = config.y_columns[0]

    result_data = dataframe[
        [x_column, y_column]
    ].copy()

    result_data[y_column] = pd.to_numeric(
        result_data[y_column],
        errors="coerce",
    )

    result_data = result_data.dropna(
        subset=[x_column, y_column]
    )

    aggregation_functions = {
        AggregationType.SUM: "sum",
        AggregationType.MEAN: "mean",
        AggregationType.MEDIAN: "median",
        AggregationType.COUNT: "count",
        AggregationType.MIN: "min",
        AggregationType.MAX: "max",
    }

    aggregation = config.aggregation or AggregationType.SUM

    result_data = (
        result_data
        .groupby(x_column, dropna=False)[y_column]
        .agg(aggregation_functions[aggregation])
        .reset_index()
    )

    result_data = _sort_and_limit(result_data, config)

    records = [
        {
            "label": _to_python(record[x_column]),
            "value": _to_python(record[y_column]),
        }
        for record in result_data.to_dict(orient="records")
    ]

    return ChartResult(
        chart_type=ChartType.PIE,
        data=records,
        title=config.title,
        x_label=x_column,
        y_label=y_column,
        series=[y_column],
        metadata={
            "category_count": len(records),
            "aggregation": aggregation.value,
        },
    )


def _build_heatmap(
    dataframe: pd.DataFrame,
    config: ChartConfig,
) -> ChartResult:
    _require_columns(config, require_x=False, min_y=2)

    numeric_data = dataframe[
        config.y_columns
    ].apply(
        pd.to_numeric,
        errors="coerce",
    )

    correlation = numeric_data.corr()

    records = []

    for row_name in correlation.index:
        for column_name in correlation.columns:
            value = correlation.loc[row_name, column_name]

            records.append({
                "x": str(column_name),
                "y": str(row_name),
                "value": _to_python(value),
            })

    return ChartResult(
        chart_type=ChartType.HEATMAP,
        data=records,
        title=config.title or "Correlation matrix",
        x_label="Features",
        y_label="Features",
        series=config.y_columns,
        metadata={
            "matrix_size": len(config.y_columns),
            "method": "pearson",
        },
    )


def build_chart(
    dataframe: pd.DataFrame,
    config: ChartConfig,
) -> ChartResult:
    _validate_dataframe(dataframe, config)

    builders = {
        ChartType.LINE: _build_standard_chart,
        ChartType.BAR: _build_standard_chart,
        ChartType.AREA: _build_standard_chart,
        ChartType.SCATTER: _build_scatter_chart,
        ChartType.HISTOGRAM: _build_histogram,
        ChartType.BOX: _build_box_chart,
        ChartType.PIE: _build_pie_chart,
        ChartType.HEATMAP: _build_heatmap,
    }

    builder = builders[config.chart_type]

    return builder(dataframe, config)
