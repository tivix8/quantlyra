import numpy as np
import pandas as pd
import pytest

from quantlyra.visualization.charts import build_chart
from quantlyra.visualization.models import (
    AggregationType,
    ChartConfig,
    ChartResult,
    ChartType,
)


@pytest.fixture
def dataframe():
    return pd.DataFrame({
        "category": ["A", "B", "A", "C", "B", "C"],
        "sales": [100, 200, 150, 300, 250, 350],
        "profit": [20, 40, 30, 60, 50, 70],
        "quantity": [2, 4, 3, 6, 5, 7],
    })


def test_build_line_chart(dataframe):
    config = ChartConfig(
        chart_type=ChartType.LINE,
        x_column="category",
        y_columns=["sales"],
    )

    result = build_chart(dataframe, config)

    assert isinstance(result, ChartResult)
    assert result.chart_type == ChartType.LINE
    assert len(result.data) == len(dataframe)
    assert result.series == ["sales"]


def test_build_bar_chart_with_aggregation(dataframe):
    config = ChartConfig(
        chart_type=ChartType.BAR,
        x_column="category",
        y_columns=["sales"],
        aggregation=AggregationType.SUM,
    )

    result = build_chart(dataframe, config)

    assert len(result.data) == 3

    sales_by_category = {
        row["category"]: row["sales"]
        for row in result.data
    }

    assert sales_by_category == {
        "A": 250,
        "B": 450,
        "C": 650,
    }


def test_build_area_chart(dataframe):
    config = ChartConfig(
        chart_type=ChartType.AREA,
        x_column="category",
        y_columns=["sales", "profit"],
    )

    result = build_chart(dataframe, config)

    assert result.chart_type == ChartType.AREA
    assert len(result.data) == len(dataframe)
    assert result.series == ["sales", "profit"]


def test_build_scatter_chart(dataframe):
    config = ChartConfig(
        chart_type=ChartType.SCATTER,
        x_column="sales",
        y_columns=["profit"],
    )

    result = build_chart(dataframe, config)

    assert result.chart_type == ChartType.SCATTER
    assert len(result.data) == len(dataframe)
    assert result.data[0]["sales"] == 100


def test_scatter_removes_non_numeric_values():
    df = pd.DataFrame({
        "x": ["1", "2", "invalid", "4"],
        "y": [10, 20, 30, None],
    })

    config = ChartConfig(
        chart_type=ChartType.SCATTER,
        x_column="x",
        y_columns=["y"],
    )

    result = build_chart(df, config)

    assert len(result.data) == 2


def test_build_histogram(dataframe):
    config = ChartConfig(
        chart_type=ChartType.HISTOGRAM,
        y_columns=["sales"],
        options={"bins": 3},
    )

    result = build_chart(dataframe, config)

    assert result.chart_type == ChartType.HISTOGRAM
    assert len(result.data) == 3
    assert sum(row["count"] for row in result.data) == 6


def test_histogram_rejects_invalid_bins(dataframe):
    config = ChartConfig(
        chart_type=ChartType.HISTOGRAM,
        y_columns=["sales"],
        options={"bins": 0},
    )

    with pytest.raises(ValueError, match="bins"):
        build_chart(dataframe, config)


def test_build_box_chart(dataframe):
    config = ChartConfig(
        chart_type=ChartType.BOX,
        y_columns=["sales", "profit"],
    )

    result = build_chart(dataframe, config)

    assert result.chart_type == ChartType.BOX
    assert len(result.data) == 2

    sales = next(
        row for row in result.data
        if row["column"] == "sales"
    )

    assert sales["median"] == 225
    assert sales["count"] == 6


def test_build_pie_chart(dataframe):
    config = ChartConfig(
        chart_type=ChartType.PIE,
        x_column="category",
        y_columns=["sales"],
    )

    result = build_chart(dataframe, config)

    assert result.chart_type == ChartType.PIE
    assert len(result.data) == 3

    total = sum(row["value"] for row in result.data)

    assert total == 1350


def test_build_heatmap(dataframe):
    config = ChartConfig(
        chart_type=ChartType.HEATMAP,
        y_columns=["sales", "profit", "quantity"],
    )

    result = build_chart(dataframe, config)

    assert result.chart_type == ChartType.HEATMAP
    assert len(result.data) == 9
    assert result.metadata["matrix_size"] == 3


def test_heatmap_values_are_correlations(dataframe):
    config = ChartConfig(
        chart_type=ChartType.HEATMAP,
        y_columns=["sales", "profit"],
    )

    result = build_chart(dataframe, config)

    diagonal = [
        row["value"]
        for row in result.data
        if row["x"] == row["y"]
    ]

    assert all(value == pytest.approx(1.0) for value in diagonal)


def test_chart_sorting_and_limit(dataframe):
    config = ChartConfig(
        chart_type=ChartType.BAR,
        x_column="sales",
        y_columns=["profit"],
        sort_ascending=False,
        limit=2,
    )

    result = build_chart(dataframe, config)

    assert len(result.data) == 2
    assert result.data[0]["sales"] == 350
    assert result.data[1]["sales"] == 300


def test_chart_rejects_missing_column(dataframe):
    config = ChartConfig(
        chart_type=ChartType.BAR,
        x_column="category",
        y_columns=["revenue"],
    )

    with pytest.raises(ValueError, match="Columns not found"):
        build_chart(dataframe, config)


def test_chart_rejects_empty_dataframe():
    config = ChartConfig(
        chart_type=ChartType.LINE,
        x_column="date",
        y_columns=["sales"],
    )

    with pytest.raises(ValueError, match="empty"):
        build_chart(pd.DataFrame(), config)


def test_chart_rejects_missing_x_column(dataframe):
    config = ChartConfig(
        chart_type=ChartType.LINE,
        y_columns=["sales"],
    )

    with pytest.raises(ValueError, match="x_column"):
        build_chart(dataframe, config)


def test_chart_rejects_non_dataframe():
    config = ChartConfig(
        chart_type=ChartType.LINE,
        x_column="date",
        y_columns=["sales"],
    )

    with pytest.raises(TypeError, match="DataFrame"):
        build_chart([{"date": "2026-01-01", "sales": 100}], config)


def test_chart_rejects_invalid_config(dataframe):
    with pytest.raises(TypeError, match="ChartConfig"):
        build_chart(dataframe, {"chart_type": "line"})


def test_chart_handles_missing_values():
    df = pd.DataFrame({
        "category": ["A", "B", "C"],
        "sales": [100.0, np.nan, 300.0],
    })

    config = ChartConfig(
        chart_type=ChartType.LINE,
        x_column="category",
        y_columns=["sales"],
    )

    result = build_chart(df, config)

    assert len(result.data) == 3
    assert result.data[1]["sales"] is None
