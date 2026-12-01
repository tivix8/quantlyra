import pandas as pd
import pytest

from quantlyra.visualization.engine import VisualizationEngine
from quantlyra.visualization.models import (
    ChartConfig,
    ChartResult,
    ChartType,
)


@pytest.fixture
def dataframe():
    return pd.DataFrame({
        "date": ["2026-01-01", "2026-01-02", "2026-01-03"],
        "sales": [100, 200, 300],
        "profit": [20, 40, 60],
    })


@pytest.fixture
def engine():
    return VisualizationEngine()


def test_build_chart(engine, dataframe):
    config = ChartConfig(
        chart_type=ChartType.LINE,
        x_column="date",
        y_columns=["sales"],
    )

    result = engine.build(dataframe, config)

    assert isinstance(result, ChartResult)
    assert result.chart_type == ChartType.LINE
    assert len(result.data) == 3


def test_build_many(engine, dataframe):
    configs = [
        ChartConfig(
            chart_type=ChartType.LINE,
            x_column="date",
            y_columns=["sales"],
        ),
        ChartConfig(
            chart_type=ChartType.BAR,
            x_column="date",
            y_columns=["profit"],
        ),
    ]

    results = engine.build_many(dataframe, configs)

    assert len(results) == 2
    assert results[0].chart_type == ChartType.LINE
    assert results[1].chart_type == ChartType.BAR


def test_build_many_returns_chart_results(engine, dataframe):
    configs = [
        ChartConfig(
            chart_type=ChartType.LINE,
            x_column="date",
            y_columns=["sales"],
        ),
    ]

    results = engine.build_many(dataframe, configs)

    assert all(
        isinstance(result, ChartResult)
        for result in results
    )


def test_build_many_rejects_empty_configs(engine, dataframe):
    with pytest.raises(ValueError, match="empty"):
        engine.build_many(dataframe, [])


def test_build_many_rejects_invalid_dataframe(engine):
    config = ChartConfig(
        chart_type=ChartType.LINE,
        x_column="date",
        y_columns=["sales"],
    )

    with pytest.raises(TypeError, match="DataFrame"):
        engine.build_many([], [config])


def test_build_many_rejects_invalid_config_type(engine, dataframe):
    with pytest.raises(TypeError, match="ChartConfig"):
        engine.build_many(dataframe, [{"chart_type": "line"}])


def test_build_many_rejects_non_sequence_configs(engine, dataframe):
    with pytest.raises(TypeError, match="sequence"):
        engine.build_many(dataframe, None)
