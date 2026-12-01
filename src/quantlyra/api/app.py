from tempfile import NamedTemporaryFile, TemporaryDirectory
from datetime import date, datetime
from math import isfinite
from pathlib import Path
import os

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from typing import Any, Literal
from pydantic import BaseModel, Field

from quantlyra.data_processing import DatasetCollection, load_file, profile_dataframe
from quantlyra.data_quality import (
    Severity,
    check_dataframe,
)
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
    clean_dataframe,
    undo_last_operation,
)
from quantlyra.data_integration import (
    ColumnPair,
    RelationshipCardinality,
    RelationshipEvent,
    RelationshipGraph,
    RelationshipManager,
    RelationshipOrigin,
    RelationshipStatus,
    RelationshipStorage,
    TableRef,
    TableRelationship,
    match_columns,
    detect_relationships,
)

MAX_UPLOAD_SIZE = 50 * 1024 * 1024

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xlsm"}


class HealthResponse(BaseModel):
    status: str
    application: str
    version: str


class TableInfo(BaseModel):
    name: str
    rows: int
    columns: list[str]


class DatasetUploadResponse(BaseModel):
    file_id: str
    name: str
    format: str
    tables: list[TableInfo]


class TableDataResponse(BaseModel):
    file_id: str
    table_name: str
    total_rows: int
    limit: int
    offset: int
    data: list[dict[str, object]]


class NumericStatsResponse(BaseModel):
    min_value: float | None = None
    max_value: float | None = None
    mean: float | None = None
    median: float | None = None
    std: float | None = None
    quantiles: dict[str, float | None]


class CategoricalStatsResponse(BaseModel):
    top_values: dict[str, int]


class DatetimeStatsResponse(BaseModel):
    min_date: str | None = None
    max_date: str | None = None
    date_range: str | None = None


class ColumnProfileResponse(BaseModel):
    name: str
    dtype: str
    non_null_count: int
    missing_count: int
    missing_percentage: float
    unique_count: int
    unique_percentage: float
    numeric_stats: NumericStatsResponse | None = None
    categorical_stats: CategoricalStatsResponse | None = None
    datetime_stats: DatetimeStatsResponse | None = None

class TableProfileResponse(BaseModel):
    table_name: str
    row_count: int
    column_count: int
    duplicate_rows: int
    memory_usage: int
    columns: list[ColumnProfileResponse]

class QualityRuleRequest(BaseModel):
    rule_id: str = Field(min_length=1)
    severity: Literal["error", "warning", "info"] = "error"
    description: str = ""

    rule_type: Literal[
        "missing_values",
        "duplicate_rows",
        "numeric_range",
        "categorical",
        "data_type",
        "unique_values",
    ]

    column: str | None = None
    columns: list[str] | None = None

    max_missing_percentage: float | None = Field(
        default=None,
        ge=0,
        le=100,
    )

    min_value: float | None = None
    max_value: float | None = None

    allowed_values: list[Any] | None = None
    expected_dtype: str | None = None


class QualityCheckRequest(BaseModel):
    rules: list[QualityRuleRequest]


class QualityIssueResponse(BaseModel):
    rule_id: str
    severity: str
    message: str
    affected_rows: int
    column: str | None
    row_indices: list[Any]


class QualityReportResponse(BaseModel):
    table_name: str
    row_count: int
    checked_rules: int
    error_count: int
    warning_count: int
    info_count: int
    is_valid: bool
    issues: list[QualityIssueResponse]


class CleaningOperationRequest(BaseModel):
    operation_type: Literal[
        "drop_missing_values",
        "fill_missing_values",
        "drop_duplicates",
        "convert_dtype",
        "normalize_text",
        "clip_numeric_values",
    ]
    column: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)


class CleaningRequest(BaseModel):
    operations: list[CleaningOperationRequest] = Field(min_length=1)


class CleaningStepResponse(BaseModel):
    operation_id: str
    operation_type: str
    column: str | None
    parameters: dict[str, Any]
    affected_rows: int
    description: str
    executed_at: datetime


class CleaningResultResponse(BaseModel):
    table_name: str
    row_count: int
    columns: list[str]
    operations_count: int
    total_affected_rows: int
    history: list[CleaningStepResponse]

class CleaningHistoryResponse(BaseModel):
    table_name: str
    operations_count: int
    total_affected_rows: int
    history: list[CleaningStepResponse]

class RelationshipDetectionRequest(BaseModel):
    left_file_id: str = Field(min_length=1)
    left_table_name: str = Field(min_length=1)
    right_file_id: str = Field(min_length=1)
    right_table_name: str = Field(min_length=1)

    min_name_similarity: float = Field(
        default=55.0,
        ge=0,
        le=100,
    )


class TableRefResponse(BaseModel):
    source_id: str
    table_name: str


class RelationshipResponse(BaseModel):
    relationship_id: str

    left_table: TableRefResponse
    right_table: TableRefResponse

    key_pairs: list[dict[str, str]]

    status: str
    cardinality: str | None
    origin: str

    score: float | None
    evidence: list[str]

    is_stale: bool


class RelationshipEventResponse(BaseModel):
    event_id: str
    relationship_id: str

    event_type: str
    previous_status: str | None
    new_status: str | None

    origin: str
    timestamp: str
    details: str | None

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

def create_app(data_dir: str | Path | None = None,) -> FastAPI:
    app = FastAPI(
        title="Quantlyra API",
        description="API for tabular data processing and analytics",
        version="0.1.0",
    )

    app.state.datasets = DatasetCollection()
    app.state.cleaning_results = {}

    if data_dir is None:
        app.state.relationship_temp_dir = TemporaryDirectory()
        storage_directory = Path(
            app.state.relationship_temp_dir.name
        )
    else:
        storage_directory = Path(data_dir)
        storage_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    relationship_storage_path = (
        storage_directory / "relationships.json"
    )

    app.state.relationship_storage = RelationshipStorage(
        relationship_storage_path
    )

    app.state.relationship_manager = RelationshipManager(
        app.state.relationship_storage
    )

    app.state.relationship_graph = RelationshipGraph(
        app.state.relationship_manager
    )

    @app.get(
        "/health",
        response_model=HealthResponse,
        tags=["System"],
    )
    def health_check() -> HealthResponse:
        return HealthResponse(
            status="healthy",
            application="Quantlyra",
            version="0.1.0",
        )

    @app.post(
        "/datasets/upload",
        response_model=DatasetUploadResponse,
        tags=["Datasets"],
    )
    def upload_dataset(
        file: UploadFile = File(...),
    ) -> DatasetUploadResponse:
        filename = file.filename

        if not filename:
            raise HTTPException(
                status_code=400,
                detail="Filename is required",
            )

        safe_filename = filename.replace("\\", "/").split("/")[-1]
        extension = Path(safe_filename).suffix.lower()

        if extension not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file format: {extension}",
            )

        temporary_path = None

        try:
            with NamedTemporaryFile(
                suffix=extension,
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                total_size = 0

                while chunk := file.file.read(1024 * 1024):
                    total_size += len(chunk)

                    if total_size > MAX_UPLOAD_SIZE:
                        raise HTTPException(
                            status_code=413,
                            detail="File exceeds the 50 MB limit",
                        )

                    temporary_file.write(chunk)

            if total_size == 0:
                raise HTTPException(
                    status_code=400,
                    detail="Uploaded file is empty",
                )

            try:
                source = load_file(temporary_path)
            except Exception as error:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unable to process uploaded file: {error}",
                ) from error

            source.name = safe_filename
            source.original_path = None

            if extension == ".csv":
                source.tables = {
                    Path(safe_filename).stem: next(
                        iter(source.tables.values())
                    )
                }

            app.state.datasets.add_source(source)

            return build_dataset_response(source)

        finally:
            file.file.close()

            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    @app.get(
        "/datasets",
        response_model=list[DatasetUploadResponse],
        tags=["Datasets"],
    )
    def get_datasets() -> list[DatasetUploadResponse]:
        return [
            build_dataset_response(source)
            for source in app.state.datasets.sources.values()
        ]

    @app.get(
        "/datasets/{file_id}",
        response_model=DatasetUploadResponse,
        tags=["Datasets"],
    )
    def get_dataset(file_id: str) -> DatasetUploadResponse:
        try:
            source = app.state.datasets.get_source(file_id)
        except KeyError as error:
            raise HTTPException(
                status_code=404,
                detail="Dataset not found",
            ) from error

        return build_dataset_response(source)

    @app.get(
        "/datasets/{file_id}/tables/{table_name}",
        response_model=TableDataResponse,
        tags=["Datasets"],
    )
    def get_table_data(
        file_id: str,
        table_name: str,
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> TableDataResponse:
        try:
            source = app.state.datasets.get_source(file_id)
        except KeyError as error:
            raise HTTPException(
                status_code=404,
                detail="Dataset not found",
            ) from error

        try:
            dataframe = app.state.datasets.get_table(
                file_id,
                table_name,
            )
        except KeyError as error:
            raise HTTPException(
                status_code=404,
                detail="Table not found",
            ) from error

        selected_rows = dataframe.iloc[offset:offset + limit]
        records = selected_rows.to_dict(orient="records")

        data = [
            {
                str(column): serialize_value(value)
                for column, value in record.items()
            }
            for record in records
        ]

        return TableDataResponse(
            file_id=source.file_id,
            table_name=table_name,
            total_rows=len(dataframe),
            limit=limit,
            offset=offset,
            data=data,
        )


    @app.get(
        "/datasets/{file_id}/tables/{table_name}/profile",
        response_model=TableProfileResponse,
        tags=["Profiling"],
    )
    def get_table_profile(
        file_id: str,
        table_name: str,
    ) -> TableProfileResponse:
        try:
            dataframe = app.state.datasets.get_table(
                file_id,
                table_name,
            )
        except KeyError as error:
            raise HTTPException(
                status_code=404,
                detail="Dataset or table not found",
            ) from error

        profile = profile_dataframe(
            dataframe=dataframe,
            table_name=table_name,
        )

        columns = []

        for column in profile.columns:
            numeric_stats = None
            categorical_stats = None
            datetime_stats = None

            if column.numeric_stats is not None:
                numeric_stats = NumericStatsResponse(
                    min_value=column.numeric_stats.min_value,
                    max_value=column.numeric_stats.max_value,
                    mean=column.numeric_stats.mean,
                    median=column.numeric_stats.median,
                    std=column.numeric_stats.std,
                    quantiles=column.numeric_stats.quantiles,
                )

            if column.categorical_stats is not None:
                categorical_stats = CategoricalStatsResponse(
                    top_values={
                        str(value): count
                        for value, count in column.categorical_stats.top_values.items()
                    }
                )

            if column.datetime_stats is not None:
                datetime_stats = DatetimeStatsResponse(
                    min_date=(
                        column.datetime_stats.min_date.isoformat()
                        if column.datetime_stats.min_date is not None
                        else None
                    ),
                    max_date=(
                        column.datetime_stats.max_date.isoformat()
                        if column.datetime_stats.max_date is not None
                        else None
                    ),
                    date_range=(
                        str(column.datetime_stats.date_range)
                        if column.datetime_stats.date_range is not None
                        else None
                    ),
                )

            columns.append(
                ColumnProfileResponse(
                    name=column.name,
                    dtype=column.dtype,
                    non_null_count=column.non_null_count,
                    missing_count=column.missing_count,
                    missing_percentage=column.missing_percentage,
                    unique_count=column.unique_count,
                    unique_percentage=column.unique_percentage,
                    numeric_stats=numeric_stats,
                    categorical_stats=categorical_stats,
                    datetime_stats=datetime_stats,
                )
            )

        return TableProfileResponse(
            table_name=profile.table_name,
            row_count=profile.row_count,
            column_count=profile.column_count,
            duplicate_rows=profile.duplicate_rows,
            memory_usage=profile.memory_usage,
            columns=columns,
        )


    @app.post(
        "/datasets/{file_id}/tables/{table_name}/quality/check",
        response_model=QualityReportResponse,
        tags=["Data Quality"],
    )
    def check_table_quality(
        file_id: str,
        table_name: str,
        request: QualityCheckRequest,
    ) -> QualityReportResponse:
        try:
            source = app.state.datasets.get_source(file_id)
        except KeyError as error:
            raise HTTPException(
                status_code=404,
                detail="Dataset not found",
            ) from error

        try:
            dataframe = app.state.datasets.get_table(
                file_id,
                table_name,
            )
        except KeyError as error:
            raise HTTPException(
                status_code=404,
                detail="Table not found",
            ) from error

        try:
            rules = build_quality_rules(request.rules)

            report = check_dataframe(
                dataframe=dataframe,
                rules=rules,
                table_name=table_name,
            )
        except (ValueError, TypeError) as error:
            raise HTTPException(
                status_code=400,
                detail=str(error),
            ) from error

        return QualityReportResponse(
            table_name=report.table_name,
            row_count=report.row_count,
            checked_rules=report.checked_rules,
            error_count=report.error_count,
            warning_count=report.warning_count,
            info_count=report.info_count,
            is_valid=report.is_valid,
            issues=[
                QualityIssueResponse(
                    rule_id=issue.rule_id,
                    severity=issue.severity.value,
                    message=issue.message,
                    affected_rows=issue.affected_rows,
                    column=issue.column,
                    row_indices=issue.row_indices,
                )
                for issue in report.issues
            ],
        )


    @app.post(
        "/datasets/{file_id}/tables/{table_name}/clean",
        response_model=CleaningResultResponse,
        tags=["Data Cleaning"],
    )
    def clean_table(
        file_id: str,
        table_name: str,
        request: CleaningRequest,
    ) -> CleaningResultResponse:
        try:
            source = app.state.datasets.get_source(file_id)
        except KeyError as error:
            raise HTTPException(
                status_code=404,
                detail="Dataset not found",
            ) from error

        try:
            dataframe = app.state.datasets.get_table(
                file_id,
                table_name,
            )
        except KeyError as error:
            raise HTTPException(
                status_code=404,
                detail="Table not found",
            ) from error

        try:
            operations = build_cleaning_operations(
                request.operations
            )

            new_result = clean_dataframe(
                dataframe=dataframe,
                operations=operations,
            )

        except (ValueError, TypeError) as error:
            raise HTTPException(
                status_code=400,
                detail=str(error),
            ) from error

        key = (file_id, table_name)
        previous_result = app.state.cleaning_results.get(key)

        if previous_result is not None:
            result = CleaningResult(
                original_dataframe=previous_result.original_dataframe,
                cleaned_dataframe=new_result.cleaned_dataframe,
                history=(
                    previous_result.history + new_result.history
                ),
            )
        else:
            result = new_result

        source.tables[table_name] = result.cleaned_dataframe
        app.state.cleaning_results[key] = result

        return build_cleaning_response(
            table_name=table_name,
            result=result,
        )

    @app.get(
        "/datasets/{file_id}/tables/{table_name}/cleaning-history",
        response_model=CleaningHistoryResponse,
        tags=["Data Cleaning"],
    )
    def get_cleaning_history(
        file_id: str,
        table_name: str,
    ) -> CleaningHistoryResponse:
        try:
            app.state.datasets.get_source(file_id)
        except KeyError as error:
            raise HTTPException(
                status_code=404,
                detail="Dataset not found",
            ) from error

        try:
            app.state.datasets.get_table(
                file_id,
                table_name,
            )
        except KeyError as error:
            raise HTTPException(
                status_code=404,
                detail="Table not found",
            ) from error

        result = app.state.cleaning_results.get(
            (file_id, table_name)
        )

        if result is None:
            return CleaningHistoryResponse(
                table_name=table_name,
                operations_count=0,
                total_affected_rows=0,
                history=[],
            )

        return CleaningHistoryResponse(
            table_name=table_name,
            operations_count=result.operations_count,
            total_affected_rows=result.total_affected_rows,
            history=build_cleaning_history(result.history),
        )

    @app.post(
        "/datasets/{file_id}/tables/{table_name}/undo",
        response_model=CleaningResultResponse,
        tags=["Data Cleaning"],
    )
    def undo_table_cleaning(
        file_id: str,
        table_name: str,
    ) -> CleaningResultResponse:
        try:
            source = app.state.datasets.get_source(file_id)
        except KeyError as error:
            raise HTTPException(
                status_code=404,
                detail="Dataset not found",
            ) from error

        try:
            app.state.datasets.get_table(
                file_id,
                table_name,
            )
        except KeyError as error:
            raise HTTPException(
                status_code=404,
                detail="Table not found",
            ) from error

        key = (file_id, table_name)
        result = app.state.cleaning_results.get(key)

        if result is None or not result.history:
            raise HTTPException(
                status_code=400,
                detail="No cleaning operations to undo",
            )

        restored_result = undo_last_operation(result)

        source.tables[table_name] = (
            restored_result.cleaned_dataframe
        )

        if restored_result.history:
            app.state.cleaning_results[key] = restored_result
        else:
            del app.state.cleaning_results[key]

        return build_cleaning_response(
            table_name=table_name,
            result=restored_result,
        )
    
    @app.post(
    "/relationships/detect",
    response_model=list[RelationshipResponse],
    tags=["Data Integration"],
    )
        
    def detect_table_relationships(
        request: RelationshipDetectionRequest,
    ) -> list[RelationshipResponse]:

        if (
            request.left_file_id == request.right_file_id
            and request.left_table_name == request.right_table_name
        ):
            raise HTTPException(
                status_code=400,
                detail="Cannot detect relationships within the same table",
            )

        try:
            app.state.datasets.get_source(request.left_file_id)
            app.state.datasets.get_source(request.right_file_id)
        except KeyError as error:
            raise HTTPException(
                status_code=404,
                detail="Dataset not found",
            ) from error

        try:
            left_dataframe = app.state.datasets.get_table(
                request.left_file_id,
                request.left_table_name,
            )

            right_dataframe = app.state.datasets.get_table(
                request.right_file_id,
                request.right_table_name,
            )

            matches = match_columns(
                left=left_dataframe,
                right=right_dataframe,
                min_name_similarity=request.min_name_similarity,
            )

            compatible_matches = [
                match
                for match in matches
                if match.type_compatible
            ]

            detections = detect_relationships(
                left=left_dataframe,
                right=right_dataframe,
                matches=compatible_matches,
            )

            detected_relationships = []

            for match, detection in zip(
                compatible_matches,
                detections,
            ):
                key_pair = ColumnPair(
                    left_column=detection.left_column,
                    right_column=detection.right_column,
                )

                key_pairs = [key_pair]

                fingerprint = (
                    RelationshipManager.build_key_schema_fingerprint(
                        left=left_dataframe,
                        right=right_dataframe,
                        key_pairs=key_pairs,
                    )
                )

                relationship = TableRelationship(
                    left_table=TableRef(
                        source_id=request.left_file_id,
                        table_name=request.left_table_name,
                    ),
                    right_table=TableRef(
                        source_id=request.right_file_id,
                        table_name=request.right_table_name,
                    ),
                    key_pairs=key_pairs,
                    cardinality=detection.cardinality,
                    origin=RelationshipOrigin.AUTOMATIC,
                    score=round(
                        match.score * detection.score,
                        4,
                    ),
                    evidence=(
                        match.evidence + detection.evidence
                    ),
                    key_schema_fingerprint=fingerprint,
                )

                saved_relationship = (
                    app.state.relationship_manager.add_relationship(
                        relationship
                    )
                )

                detected_relationships.append(
                    build_relationship_response(
                        saved_relationship
                    )
                )

            return detected_relationships

        except KeyError as error:
            raise HTTPException(
                status_code=404,
                detail="Table not found",
            ) from error

        except (ValueError, TypeError) as error:
            raise HTTPException(
                status_code=400,
                detail=str(error),
            ) from error

    @app.get(
        "/relationships",
        response_model=list[RelationshipResponse],
        tags=["Data Integration"],
    )
    def get_relationships(
        status: RelationshipStatus | None = None,
        include_stale: bool = Query(default=False),
    ) -> list[RelationshipResponse]:

        relationships = (
            app.state.relationship_manager.get_relationships(
                status=status,
                include_stale=include_stale,
            )
        )

        return [
            build_relationship_response(relationship)
            for relationship in relationships
        ]

    @app.get(
        "/relationships/{relationship_id}",
        response_model=RelationshipResponse,
        tags=["Data Integration"],
    )
    def get_relationship(
        relationship_id: str,
    ) -> RelationshipResponse:

        try:
            relationship = (
                app.state.relationship_manager.get_relationship(
                    relationship_id
                )
            )
        except KeyError as error:
            raise HTTPException(
                status_code=404,
                detail="Relationship not found",
            ) from error

        return build_relationship_response(relationship)

    @app.post(
        "/relationships/{relationship_id}/confirm",
        response_model=RelationshipResponse,
        tags=["Data Integration"],
    )
    def confirm_relationship(
        relationship_id: str,
    ) -> RelationshipResponse:

        try:
            relationship = (
                app.state.relationship_manager.confirm_relationship(
                    relationship_id
                )
            )

            app.state.relationship_graph.sync(
                app.state.relationship_manager
            )

        except KeyError as error:
            raise HTTPException(
                status_code=404,
                detail="Relationship not found",
            ) from error

        except ValueError as error:
            raise HTTPException(
                status_code=409,
                detail=str(error),
            ) from error

        return build_relationship_response(relationship)

    @app.post(
        "/relationships/{relationship_id}/reject",
        response_model=RelationshipResponse,
        tags=["Data Integration"],
    )
    def reject_relationship(
        relationship_id: str,
    ) -> RelationshipResponse:

        try:
            relationship = (
                app.state.relationship_manager.reject_relationship(
                    relationship_id
                )
            )

            app.state.relationship_graph.sync(
                app.state.relationship_manager
            )

        except KeyError as error:
            raise HTTPException(
                status_code=404,
                detail="Relationship not found",
            ) from error

        except ValueError as error:
            raise HTTPException(
                status_code=409,
                detail=str(error),
            ) from error

        return build_relationship_response(relationship)

    @app.get(
        "/relationships/{relationship_id}/history",
        response_model=list[RelationshipEventResponse],
        tags=["Data Integration"],
    )
    def get_relationship_history(
        relationship_id: str,
    ) -> list[RelationshipEventResponse]:

        try:
            app.state.relationship_manager.get_relationship(
                relationship_id
            )
        except KeyError as error:
            raise HTTPException(
                status_code=404,
                detail="Relationship not found",
            ) from error

        events = app.state.relationship_manager.get_history(
            relationship_id
        )

        return [
            build_relationship_event_response(event)
            for event in events
        ]
    
    return app


app = create_app(
    data_dir=os.getenv(
        "QUANTLYRA_DATA_DIR",
        str(Path.home() / ".quantlyra" / "data"),
    )
)
