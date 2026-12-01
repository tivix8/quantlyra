from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ChartType(str, Enum):
    LINE = "line"
    BAR = "bar"
    SCATTER = "scatter"
    HISTOGRAM = "histogram"
    BOX = "box"
    PIE = "pie"
    AREA = "area"
    HEATMAP = "heatmap"


class AggregationType(str, Enum):
    SUM = "sum"
    MEAN = "mean"
    MEDIAN = "median"
    COUNT = "count"
    MIN = "min"
    MAX = "max"


@dataclass
class ChartConfig:
    chart_type: ChartType
    x_column: str | None = None
    y_columns: list[str] = field(default_factory=list)
    title: str | None = None
    color_column: str | None = None
    aggregation: AggregationType | None = None
    sort_ascending: bool | None = None
    limit: int | None = None
    options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.chart_type, ChartType):
            try:
                self.chart_type = ChartType(self.chart_type)
            except (TypeError, ValueError):
                raise ValueError("Unsupported chart type")

        if self.x_column is not None:
            if not isinstance(self.x_column, str) or not self.x_column.strip():
                raise ValueError("x_column must be a non-empty string")

        if not isinstance(self.y_columns, list):
            raise ValueError("y_columns must be a list")

        if any(
            not isinstance(column, str) or not column.strip()
            for column in self.y_columns
        ):
            raise ValueError("y_columns must contain non-empty strings")

        if len(self.y_columns) != len(set(self.y_columns)):
            raise ValueError("y_columns must not contain duplicates")

        if self.title is not None:
            if not isinstance(self.title, str) or not self.title.strip():
                raise ValueError("title must be a non-empty string")

        if self.color_column is not None:
            if (
                not isinstance(self.color_column, str)
                or not self.color_column.strip()
            ):
                raise ValueError("color_column must be a non-empty string")

        if self.aggregation is not None:
            if not isinstance(self.aggregation, AggregationType):
                try:
                    self.aggregation = AggregationType(self.aggregation)
                except (TypeError, ValueError):
                    raise ValueError("Unsupported aggregation type")

        if self.sort_ascending is not None:
            if not isinstance(self.sort_ascending, bool):
                raise ValueError("sort_ascending must be a boolean")

        if self.limit is not None:
            if (
                isinstance(self.limit, bool)
                or not isinstance(self.limit, int)
                or self.limit < 1
            ):
                raise ValueError("limit must be a positive integer")

        if not isinstance(self.options, dict):
            raise ValueError("options must be a dictionary")

        if self.chart_type == ChartType.PIE and len(self.y_columns) > 1:
            raise ValueError("Pie charts support only one value column")

        if self.chart_type == ChartType.HISTOGRAM and len(self.y_columns) > 1:
            raise ValueError("Histograms support only one value column")


@dataclass
class ChartResult:
    chart_type: ChartType
    data: list[dict[str, Any]]
    title: str | None = None
    x_label: str | None = None
    y_label: str | None = None
    series: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.chart_type, ChartType):
            try:
                self.chart_type = ChartType(self.chart_type)
            except (TypeError, ValueError):
                raise ValueError("Unsupported chart type")

        if not isinstance(self.data, list):
            raise ValueError("data must be a list")

        if any(not isinstance(item, dict) for item in self.data):
            raise ValueError("Every data item must be a dictionary")

        if not isinstance(self.series, list):
            raise ValueError("series must be a list")

        if any(
            not isinstance(name, str) or not name.strip()
            for name in self.series
        ):
            raise ValueError("series must contain non-empty strings")

        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be a dictionary")

        for attribute in ("title", "x_label", "y_label"):
            value = getattr(self, attribute)
            if value is not None and (
                not isinstance(value, str) or not value.strip()
            ):
                raise ValueError(f"{attribute} must be a non-empty string")
