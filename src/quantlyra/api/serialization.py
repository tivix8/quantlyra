from datetime import date, datetime
from math import isfinite
import numpy as np
import pandas as pd
from dataclasses import asdict
from typing import Any

from quantlyra.api.schemas import (
    DatasetUploadResponse,
    TableInfo,
    QualityRuleRequest,
    CleaningOperationRequest,
    CleaningStepResponse,
    CleaningResultResponse,
    RelationshipResponse,
    TableRefResponse,
    RelationshipEventResponse,
    AnalyticsResultResponse,
    AnalyticsStepResponse,
    BusinessMetricsResponse,
    BusinessTableResponse,
    BusinessReportResponse,
    ChartResultResponse,
    VisualizationBatchResponse,
    MLModelResponse,
    MLModelListResponse,
    MLPredictionRowResponse,
    MLProbabilityRowResponse,
    MLTrainingResponse,
    MLPredictionResponse,
    MLAnomalyRowResponse,
    MLAnomalyDetectionResponse,
    MLClusteringRowResponse,
    MLClusteringResponse,
    MLForecastPointResponse,
    MLForecastResponse,
)

from quantlyra.data_quality import Severity
from quantlyra.data_quality.rules import (
    MissingValuesRule,
    DuplicateRowsRule,
    NumericRangeRule,
    CategoricalRule,
    DataTypeRule,
    UniqueValuesRule,
)

from quantlyra.data_cleaning import (
    CleaningOperation,
    CleaningResult,
    CleaningStep,
)

from quantlyra.data_integration import (
    RelationshipEvent,
    TableRelationship,
)
from quantlyra.analytics import AnalyticsResult
from quantlyra.visualization import ChartResult

from quantlyra.machine_learning import (
    MLTrainingResult,
    MLPredictionResult,
    AnomalyDetectionResult,
    ClusteringResult,
    ForecastingResult,
    ModelRegistryEntry,
)

def serialize_value(value):
    if value is None or value is pd.NA or value is pd.NaT:
        return None

    if isinstance(value, np.generic):
        value = value.item()

    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()

    if isinstance(value, float) and not isfinite(value):
        return None

    if isinstance(value, dict):
        return {
            str(key): serialize_value(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [serialize_value(item) for item in value]

    try:
        missing = pd.isna(value)
        if isinstance(missing, (bool, np.bool_)) and missing:
            return None
    except (TypeError, ValueError):
        pass

    return value

def build_dataset_response(source) -> DatasetUploadResponse:
    tables = [
        TableInfo(
            name=table_name,
            rows=len(dataframe),
            columns=[str(column) for column in dataframe.columns],
        )
        for table_name, dataframe in source.tables.items()
    ]

    return DatasetUploadResponse(
        file_id=source.file_id,
        name=source.name,
        format=source.format,
        tables=tables,
    )

def build_quality_rules(
    rules: list[QualityRuleRequest],
) -> list:
    result = []

    for rule in rules:
        severity = Severity(rule.severity)

        common = {
            "rule_id": rule.rule_id,
            "severity": severity,
            "description": rule.description,
        }

        if rule.rule_type == "missing_values":
            if rule.column is None:
                raise ValueError(
                    f"Rule '{rule.rule_id}': column is required"
                )

            if rule.max_missing_percentage is None:
                raise ValueError(
                    f"Rule '{rule.rule_id}': "
                    "max_missing_percentage is required"
                )

            result.append(
                MissingValuesRule(
                    **common,
                    column=rule.column,
                    max_missing_percentage=rule.max_missing_percentage,
                )
            )

        elif rule.rule_type == "duplicate_rows":
            result.append(
                DuplicateRowsRule(
                    **common,
                    columns=rule.columns,
                )
            )

        elif rule.rule_type == "numeric_range":
            if rule.column is None:
                raise ValueError(
                    f"Rule '{rule.rule_id}': column is required"
                )

            if (
                rule.min_value is None
                and rule.max_value is None
            ):
                raise ValueError(
                    f"Rule '{rule.rule_id}': "
                    "at least one of min_value or max_value is required"
                )

            result.append(
                NumericRangeRule(
                    **common,
                    column=rule.column,
                    min_value=rule.min_value,
                    max_value=rule.max_value,
                )
            )

        elif rule.rule_type == "categorical":
            if rule.column is None:
                raise ValueError(
                    f"Rule '{rule.rule_id}': column is required"
                )

            if rule.allowed_values is None:
                raise ValueError(
                    f"Rule '{rule.rule_id}': allowed_values is required"
                )

            result.append(
                CategoricalRule(
                    **common,
                    column=rule.column,
                    allowed_values=set(rule.allowed_values),
                )
            )

        elif rule.rule_type == "data_type":
            if rule.column is None:
                raise ValueError(
                    f"Rule '{rule.rule_id}': column is required"
                )

            if not rule.expected_dtype:
                raise ValueError(
                    f"Rule '{rule.rule_id}': expected_dtype is required"
                )

            result.append(
                DataTypeRule(
                    **common,
                    column=rule.column,
                    expected_dtype=rule.expected_dtype,
                )
            )

        elif rule.rule_type == "unique_values":
            if rule.column is None:
                raise ValueError(
                    f"Rule '{rule.rule_id}': column is required"
                )

            result.append(
                UniqueValuesRule(
                    **common,
                    column=rule.column,
                )
            )

    return result

def build_cleaning_operations(
    operations: list[CleaningOperationRequest],
) -> list[CleaningOperation]:
    return [
        CleaningOperation(
            operation_type=operation.operation_type,
            column=operation.column,
            parameters=dict(operation.parameters),
        )
        for operation in operations
    ]


def build_cleaning_history(
    history: list[CleaningStep],
) -> list[CleaningStepResponse]:
    return [
        CleaningStepResponse(
            operation_id=step.operation.operation_id,
            operation_type=step.operation.operation_type,
            column=step.operation.column,
            parameters=step.operation.parameters,
            affected_rows=step.affected_rows,
            description=step.description,
            executed_at=step.executed_at,
        )
        for step in history
    ]


def build_cleaning_response(
    table_name: str,
    result: CleaningResult,
) -> CleaningResultResponse:
    dataframe = result.cleaned_dataframe

    return CleaningResultResponse(
        table_name=table_name,
        row_count=len(dataframe),
        columns=[str(column) for column in dataframe.columns],
        operations_count=result.operations_count,
        total_affected_rows=result.total_affected_rows,
        history=build_cleaning_history(result.history),
    )

def build_relationship_response(
    relationship: TableRelationship,
) -> RelationshipResponse:
    return RelationshipResponse(
        relationship_id=relationship.relationship_id,
        left_table=TableRefResponse(
            source_id=relationship.left_table.source_id,
            table_name=relationship.left_table.table_name,
        ),
        right_table=TableRefResponse(
            source_id=relationship.right_table.source_id,
            table_name=relationship.right_table.table_name,
        ),
        key_pairs=[
            {
                "left_column": pair.left_column,
                "right_column": pair.right_column,
            }
            for pair in relationship.key_pairs
        ],
        status=relationship.status.value,
        cardinality=(
            relationship.cardinality.value
            if relationship.cardinality is not None
            else None
        ),
        origin=relationship.origin.value,
        score=relationship.score,
        evidence=relationship.evidence,
        is_stale=relationship.is_stale,
    )


def build_relationship_event_response(
    event: RelationshipEvent,
) -> RelationshipEventResponse:
    return RelationshipEventResponse(
        event_id=event.event_id,
        relationship_id=event.relationship_id,
        event_type=event.event_type,
        previous_status=(
            event.previous_status.value
            if event.previous_status is not None
            else None
        ),
        new_status=(
            event.new_status.value
            if event.new_status is not None
            else None
        ),
        origin=event.origin.value,
        timestamp=event.timestamp,
        details=event.details,
    )

def build_analytics_response(
    table_name: str,
    result: AnalyticsResult,
    limit: int,
    offset: int,
) -> AnalyticsResultResponse:
    dataframe = result.result_dataframe

    total_rows = len(dataframe)
    page = dataframe.iloc[offset:offset + limit]

    records = [
        {
            str(column): serialize_value(value)
            for column, value in row.items()
        }
        for _, row in page.iterrows()
    ]

    index = [
        serialize_value(value)
        for value in page.index.tolist()
    ]

    history = [
        AnalyticsStepResponse(
            operation_id=step.operation.operation_id,
            operation_type=step.operation.operation_type,
            column=step.operation.column,
            parameters=serialize_value(
                step.operation.parameters
            ),
            rows_before=step.rows_before,
            rows_after=step.rows_after,
            description=step.description,
        )
        for step in result.history
    ]

    return AnalyticsResultResponse(
        table_name=table_name,
        row_count=total_rows,
        column_count=len(dataframe.columns),
        columns=[str(column) for column in dataframe.columns],
        limit=limit,
        offset=offset,
        data=records,
        index=index,
        operations_count=result.operations_count,
        history=history,
    )

def build_business_metrics_response(
    table_name: str,
    metrics: Any,
) -> BusinessMetricsResponse:
    return BusinessMetricsResponse(
        table_name=table_name,
        metrics=serialize_value(asdict(metrics)),
    )


def build_business_table_response(
    table_name: str,
    dataframe: pd.DataFrame,
) -> BusinessTableResponse:
    records = dataframe.to_dict(orient="records")

    data = [
        {
            str(column): serialize_value(value)
            for column, value in record.items()
        }
        for record in records
    ]

    return BusinessTableResponse(
        table_name=table_name,
        row_count=len(dataframe),
        column_count=len(dataframe.columns),
        columns=[str(column) for column in dataframe.columns],
        data=data,
    )


def build_business_report_response(
    report: Any,
) -> BusinessReportResponse:
    return BusinessReportResponse(
        sales=(
            serialize_value(asdict(report.sales))
            if report.sales is not None
            else None
        ),
        procurement=(
            serialize_value(asdict(report.procurement))
            if report.procurement is not None
            else None
        ),
        inventory=(
            serialize_value(asdict(report.inventory))
            if report.inventory is not None
            else None
        ),
        details=serialize_value(report.details),
    )

def build_chart_response(
    result: ChartResult,
) -> ChartResultResponse:
    return ChartResultResponse(
        chart_type=result.chart_type.value,
        data=serialize_value(result.data),
        title=result.title,
        x_label=result.x_label,
        y_label=result.y_label,
        series=result.series,
        metadata=serialize_value(result.metadata),
    )


def build_visualization_batch_response(
    table_name: str,
    results: list[ChartResult],
) -> VisualizationBatchResponse:
    return VisualizationBatchResponse(
        table_name=table_name,
        results=[
            build_chart_response(result)
            for result in results
        ],
    )


def build_ml_model_response(
    entry: ModelRegistryEntry,
) -> MLModelResponse:
    return MLModelResponse(
        model_id=entry.model_id,
        name=entry.name,
        created_at=entry.created_at,
        task_type=entry.task_type,
        target_column=entry.target_column,
        feature_columns=entry.feature_columns,
        algorithm=entry.algorithm,
        metrics=serialize_value(entry.metrics),
        training_rows=entry.training_rows,
        testing_rows=entry.testing_rows,
        description=entry.description,
        tags=entry.tags or [],
    )


def build_ml_model_list_response(
    entries: list[ModelRegistryEntry],
) -> MLModelListResponse:
    return MLModelListResponse(
        total=len(entries),
        models=[
            build_ml_model_response(entry)
            for entry in entries
        ],
    )


def _build_ml_prediction_rows(
    predictions: pd.Series | None,
) -> list[MLPredictionRowResponse]:
    if predictions is None:
        return []

    return [
        MLPredictionRowResponse(
            index=serialize_value(index),
            prediction=serialize_value(value),
        )
        for index, value in predictions.items()
    ]


def build_ml_training_response(
    entry: ModelRegistryEntry,
    result: MLTrainingResult,
) -> MLTrainingResponse:
    return MLTrainingResponse(
        model=build_ml_model_response(entry),
        predictions=_build_ml_prediction_rows(result.predictions),
        feature_importance=serialize_value(
            result.feature_importance
        ),
        details=serialize_value(result.details),
    )


def build_ml_prediction_response(
    result: MLPredictionResult,
) -> MLPredictionResponse:
    probabilities = None

    if result.probabilities is not None:
        probabilities = [
            MLProbabilityRowResponse(
                index=serialize_value(index),
                probabilities={
                    str(column): float(value)
                    for column, value in row.items()
                },
            )
            for index, row in result.probabilities.iterrows()
        ]

    return MLPredictionResponse(
        rows_count=result.rows_count,
        predictions=_build_ml_prediction_rows(
            result.predictions
        ),
        probabilities=probabilities,
    )


def build_ml_anomaly_response(
    table_name: str,
    result: AnomalyDetectionResult,
) -> MLAnomalyDetectionResponse:
    rows = []

    for index in result.anomalies.index:
        rows.append(
            MLAnomalyRowResponse(
                index=serialize_value(index),
                is_anomaly=bool(result.anomalies.loc[index]),
                anomaly_score=float(
                    result.anomaly_scores.loc[index]
                ),
            )
        )

    return MLAnomalyDetectionResponse(
        table_name=table_name,
        rows_count=len(result.anomalies),
        anomalies_count=result.anomalies_count,
        normal_rows_count=result.normal_rows_count,
        method=result.method,
        details=serialize_value(result.details),
        results=rows,
    )


def build_ml_clustering_response(
    table_name: str,
    result: ClusteringResult,
) -> MLClusteringResponse:
    rows = [
        MLClusteringRowResponse(
            index=serialize_value(index),
            cluster=int(label),
        )
        for index, label in result.labels.items()
    ]

    return MLClusteringResponse(
        table_name=table_name,
        rows_count=len(result.labels),
        clusters_count=result.clusters_count,
        noise_count=result.noise_count,
        method=result.method,
        cluster_sizes={
            str(cluster): int(size)
            for cluster, size in result.cluster_sizes.items()
        },
        silhouette_score=serialize_value(
            result.silhouette_score
        ),
        details=serialize_value(result.details),
        results=rows,
    )


def _build_forecast_points(
    series: pd.Series,
) -> list[MLForecastPointResponse]:
    return [
        MLForecastPointResponse(
            index=serialize_value(index),
            value=serialize_value(value),
        )
        for index, value in series.items()
    ]


def build_ml_forecast_response(
    table_name: str,
    result: ForecastingResult,
) -> MLForecastResponse:
    return MLForecastResponse(
        table_name=table_name,
        forecast_periods=result.forecast_periods,
        forecast=_build_forecast_points(result.forecast),
        actual=_build_forecast_points(result.actual),
        predictions=_build_forecast_points(result.predictions),
        metrics=serialize_value(result.metrics),
        selected_algorithm=result.selected_algorithm,
        lag_count=result.lag_count,
        frequency=result.frequency,
        date_column=result.date_column,
        target_column=result.target_column,
        details=serialize_value(result.details),
    )
