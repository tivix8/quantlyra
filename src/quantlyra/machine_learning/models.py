from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import pandas as pd


class MLTaskType(str, Enum):
    REGRESSION = "regression"
    CLASSIFICATION = "classification"


@dataclass
class MLModelConfig:
    task_type: MLTaskType
    target_column: str
    feature_columns: list[str] | None = None
    parameters: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.task_type, MLTaskType):
            raise ValueError("Invalid ML task type")

        if not isinstance(self.target_column, str) or not self.target_column.strip():
            raise ValueError("Target column cannot be empty")

        if self.feature_columns is not None:
            if not self.feature_columns:
                raise ValueError("Feature columns cannot be empty")

            if self.target_column in self.feature_columns:
                raise ValueError(
                    "Target column cannot be used as a feature"
                )

            if len(self.feature_columns) != len(set(self.feature_columns)):
                raise ValueError("Feature columns must be unique")

            if any(
                not isinstance(column, str) or not column.strip()
                for column in self.feature_columns
            ):
                raise ValueError("Feature names must be non-empty strings")


@dataclass
class MLTrainingConfig:
    test_size: float = 0.2
    random_state: int = 42
    shuffle: bool = True
    cross_validation: int = 0

    def __post_init__(self) -> None:
        if not 0 < self.test_size < 1:
            raise ValueError("Test size must be between 0 and 1")

        if self.cross_validation < 0:
            raise ValueError("Cross-validation must be non-negative")

        if self.cross_validation == 1:
            raise ValueError(
                "Cross-validation requires at least 2 folds"
            )


@dataclass
class MLTrainingResult:
    model: Any
    task_type: MLTaskType
    target_column: str
    feature_columns: list[str]
    selected_algorithm: str
    metrics: dict[str, float]
    training_rows: int
    testing_rows: int
    predictions: pd.Series | None = None
    feature_importance: dict[str, float] | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.training_rows < 1:
            raise ValueError("Training rows must be positive")

        if self.testing_rows < 1:
            raise ValueError("Testing rows must be positive")

        if not self.target_column:
            raise ValueError("Target column cannot be empty")

        if not self.feature_columns:
            raise ValueError("Feature columns cannot be empty")

        if not self.selected_algorithm:
            raise ValueError("Selected algorithm cannot be empty")

        if not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            for value in self.metrics.values()
        ):
            raise ValueError("Metrics must contain numeric values")
