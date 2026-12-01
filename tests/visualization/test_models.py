import pytest

from quantlyra.visualization.models import (
    AggregationType,
    ChartConfig,
    ChartResult,
    ChartType,
)


def test_chart_config_creation():
    config = ChartConfig(
        chart_type=ChartType.BAR,
        x_column="category",
        y_columns=["sales"],
        title="Sales by category",
    )

    assert config.chart_type == ChartType.BAR
    assert config.x_column == "category"
    assert config.y_columns == ["sales"]


def test_chart_config_accepts_string_enum_values():
    config = ChartConfig(
        chart_type="line",
        x_column="date",
        y_columns=["sales"],
        aggregation="sum",
    )

    assert config.chart_type == ChartType.LINE
    assert config.aggregation == AggregationType.SUM


def test_chart_config_rejects_invalid_chart_type():
    with pytest.raises(ValueError, match="Unsupported chart type"):
        ChartConfig(chart_type="unknown")


def test_chart_config_rejects_empty_column_names():
    with pytest.raises(ValueError, match="non-empty strings"):
        ChartConfig(
            chart_type=ChartType.BAR,
            y_columns=["sales", ""],
        )


def test_chart_config_rejects_duplicate_columns():
    with pytest.raises(ValueError, match="duplicates"):
        ChartConfig(
            chart_type=ChartType.LINE,
            y_columns=["sales", "sales"],
        )


def test_chart_config_rejects_invalid_aggregation():
    with pytest.raises(ValueError, match="Unsupported aggregation"):
        ChartConfig(
            chart_type=ChartType.BAR,
            aggregation="unknown",
        )


def test_chart_config_rejects_invalid_limit():
    with pytest.raises(ValueError, match="positive integer"):
        ChartConfig(
            chart_type=ChartType.BAR,
            limit=0,
        )


def test_chart_config_rejects_multiple_pie_values():
    with pytest.raises(ValueError, match="only one value column"):
        ChartConfig(
            chart_type=ChartType.PIE,
            y_columns=["sales", "profit"],
        )


def test_chart_config_rejects_multiple_histogram_values():
    with pytest.raises(ValueError, match="only one value column"):
        ChartConfig(
            chart_type=ChartType.HISTOGRAM,
            y_columns=["sales", "profit"],
        )


def test_chart_result_creation():
    result = ChartResult(
        chart_type=ChartType.BAR,
        data=[
            {"category": "A", "sales": 100},
            {"category": "B", "sales": 200},
        ],
        title="Sales",
        x_label="Category",
        y_label="Revenue",
        series=["sales"],
    )

    assert result.chart_type == ChartType.BAR
    assert len(result.data) == 2
    assert result.series == ["sales"]


def test_chart_result_accepts_string_chart_type():
    result = ChartResult(
        chart_type="line",
        data=[],
    )

    assert result.chart_type == ChartType.LINE


def test_chart_result_rejects_invalid_data():
    with pytest.raises(ValueError, match="Every data item"):
        ChartResult(
            chart_type=ChartType.BAR,
            data=[{"sales": 100}, "invalid"],
        )


def test_chart_result_rejects_invalid_series():
    with pytest.raises(ValueError, match="non-empty strings"):
        ChartResult(
            chart_type=ChartType.LINE,
            data=[],
            series=["sales", ""],
        )


def test_chart_result_rejects_invalid_metadata():
    with pytest.raises(ValueError, match="metadata must be a dictionary"):
        ChartResult(
            chart_type=ChartType.LINE,
            data=[],
            metadata=[],
        )
