from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

import pandas as pd


@dataclass
class AnalyticsOperation:
    operation_type: str
    operation_id: str = field(
        default_factory=lambda: str(uuid4())
    )
    column: str | None = None
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass
class AnalyticsStep:
    operation: AnalyticsOperation
    rows_before: int
    rows_after: int
    description: str


@dataclass
class AnalyticsResult:
    original_dataframe: pd.DataFrame
    result_dataframe: pd.DataFrame
    history: list[AnalyticsStep] = field(default_factory=list)

    @property
    def operations_count(self) -> int:
        return len(self.history)