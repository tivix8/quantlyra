from datetime import datetime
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

class AnalyticsOperationRequest(BaseModel):
    operation_type: Literal[
        "filter",
        "sort",
        "group",
        "calculate",
        "describe",
    ]
    column: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)


class AnalyticsRequest(BaseModel):
    operations: list[AnalyticsOperationRequest] = Field(min_length=1)


class AnalyticsStepResponse(BaseModel):
    operation_id: str
    operation_type: str
    column: str | None
    parameters: dict[str, Any]
    rows_before: int
    rows_after: int
    description: str


class AnalyticsResultResponse(BaseModel):
    table_name: str
    row_count: int
    column_count: int
    columns: list[str]
    limit: int
    offset: int
    data: list[dict[str, Any]]
    index: list[Any]
    operations_count: int
    history: list[AnalyticsStepResponse]
class SalesColumnsRequest(BaseModel):
    quantity: str
    date: str
    order_id: str | None = None
    unit_price: str | None = None
    revenue: str | None = None
    product: str | None = None
    category: str | None = None


class ProcurementColumnsRequest(BaseModel):
    quantity: str
    unit_cost: str | None = None
    date: str | None = None
    supplier: str | None = None
    product: str | None = None
    total_cost: str | None = None


class InventoryColumnsRequest(BaseModel):
    quantity: str
    unit_cost: str | None = None
    product: str | None = None
    category: str | None = None
    minimum_quantity: str | None = None


class SalesMetricsRequest(BaseModel):
    columns: SalesColumnsRequest


class SalesDimensionRequest(BaseModel):
    columns: SalesColumnsRequest
    dimension: Literal["product", "category"]


class SalesOverTimeRequest(BaseModel):
    columns: SalesColumnsRequest
    frequency: Literal["D", "W", "M", "ME"] = "D"


class ProcurementMetricsRequest(BaseModel):
    columns: ProcurementColumnsRequest


class ProcurementDimensionRequest(BaseModel):
    columns: ProcurementColumnsRequest
    dimension: Literal["supplier", "product"]


class ProcurementOverTimeRequest(BaseModel):
    columns: ProcurementColumnsRequest
    frequency: Literal["D", "W", "M", "ME"] = "M"


class InventoryMetricsRequest(BaseModel):
    columns: InventoryColumnsRequest
    low_stock_threshold: float = Field(default=5, ge=0)


class InventoryDimensionRequest(BaseModel):
    columns: InventoryColumnsRequest
    dimension: Literal["product", "category"] = "product"


class BusinessMetricsResponse(BaseModel):
    table_name: str
    metrics: dict[str, Any]


class BusinessTableResponse(BaseModel):
    table_name: str
    row_count: int
    column_count: int
    columns: list[str]
    data: list[dict[str, Any]]


class BusinessDatasetReference(BaseModel):
    file_id: str
    table_name: str


class SalesReportRequest(BaseModel):
    source: BusinessDatasetReference
    columns: SalesColumnsRequest


class ProcurementReportRequest(BaseModel):
    source: BusinessDatasetReference
    columns: ProcurementColumnsRequest


class InventoryReportRequest(BaseModel):
    source: BusinessDatasetReference
    columns: InventoryColumnsRequest


class BusinessReportRequest(BaseModel):
    sales: SalesReportRequest | None = None
    procurement: ProcurementReportRequest | None = None
    inventory: InventoryReportRequest | None = None
    low_stock_threshold: float = Field(default=5, ge=0)


class BusinessReportResponse(BaseModel):
    sales: dict[str, Any] | None = None
    procurement: dict[str, Any] | None = None
    inventory: dict[str, Any] | None = None
    details: dict[str, Any] | None = None

class ChartConfigRequest(BaseModel):
    chart_type: Literal[
        "line",
        "bar",
        "scatter",
        "histogram",
        "box",
        "pie",
        "area",
        "heatmap",
    ]

    x_column: str | None = None
    y_columns: list[str] = Field(default_factory=list)
    title: str | None = None
    color_column: str | None = None

    aggregation: Literal[
        "sum",
        "mean",
        "median",
        "count",
        "min",
        "max",
    ] | None = None

    sort_ascending: bool | None = None
    limit: int | None = Field(default=None, ge=1)
    options: dict[str, Any] = Field(default_factory=dict)


class VisualizationRequest(BaseModel):
    config: ChartConfigRequest


class VisualizationBatchRequest(BaseModel):
    configs: list[ChartConfigRequest] = Field(min_length=1)


class ChartResultResponse(BaseModel):
    chart_type: str
    data: list[dict[str, Any]]
    title: str | None = None
    x_label: str | None = None
    y_label: str | None = None
    series: list[str]
    metadata: dict[str, Any]


class VisualizationBatchResponse(BaseModel):
    table_name: str
    results: list[ChartResultResponse]


class MLTrainingRequest(BaseModel):
    task_type: Literal["regression", "classification"]
    target_column: str = Field(min_length=1)
    feature_columns: list[str] | None = None

    test_size: float = Field(default=0.2, gt=0, lt=1)
    random_state: int = 42
    shuffle: bool = True
    cross_validation: int = Field(default=0, ge=0)

    model_name: str = Field(min_length=1)
    description: str = ""
    tags: list[str] = Field(default_factory=list)


class MLPredictionRequest(BaseModel):
    include_probabilities: bool = False


class MLAnomalyDetectionRequest(BaseModel):
    method: Literal["isolation_forest", "iqr"] = "isolation_forest"
    contamination: float = Field(default=0.05, gt=0, le=0.5)
    threshold: float = Field(default=1.5, gt=0)
    random_state: int = 42


class MLClusteringRequest(BaseModel):
    method: Literal["kmeans", "dbscan"] = "kmeans"
    n_clusters: int = Field(default=3, ge=2)
    eps: float = Field(default=0.5, gt=0)
    min_samples: int = Field(default=5, ge=1)
    random_state: int = 42


class MLForecastRequest(BaseModel):
    date_column: str = Field(min_length=1)
    target_column: str = Field(min_length=1)
    horizon: int = Field(gt=0)
    lag_count: int = Field(default=5, ge=1)
    test_size: float = Field(default=0.2, gt=0, lt=1)
    random_state: int = 42


class MLModelResponse(BaseModel):
    model_id: str
    name: str
    created_at: str
    task_type: str
    target_column: str
    feature_columns: list[str]
    algorithm: str
    metrics: dict[str, float]
    training_rows: int
    testing_rows: int
    description: str
    tags: list[str]


class MLModelListResponse(BaseModel):
    total: int
    models: list[MLModelResponse]


class MLPredictionRowResponse(BaseModel):
    index: Any
    prediction: Any


class MLProbabilityRowResponse(BaseModel):
    index: Any
    probabilities: dict[str, float]


class MLTrainingResponse(BaseModel):
    model: MLModelResponse
    predictions: list[MLPredictionRowResponse]
    feature_importance: dict[str, float] | None
    details: dict[str, Any]


class MLPredictionResponse(BaseModel):
    rows_count: int
    predictions: list[MLPredictionRowResponse]
    probabilities: list[MLProbabilityRowResponse] | None = None


class MLAnomalyRowResponse(BaseModel):
    index: Any
    is_anomaly: bool
    anomaly_score: float


class MLAnomalyDetectionResponse(BaseModel):
    table_name: str
    rows_count: int
    anomalies_count: int
    normal_rows_count: int
    method: str
    details: dict[str, Any]
    results: list[MLAnomalyRowResponse]


class MLClusteringRowResponse(BaseModel):
    index: Any
    cluster: int


class MLClusteringResponse(BaseModel):
    table_name: str
    rows_count: int
    clusters_count: int
    noise_count: int
    method: str
    cluster_sizes: dict[str, int]
    silhouette_score: float | None
    details: dict[str, Any]
    results: list[MLClusteringRowResponse]


class MLForecastPointResponse(BaseModel):
    index: Any
    value: Any


class MLForecastResponse(BaseModel):
    table_name: str
    forecast_periods: int
    forecast: list[MLForecastPointResponse]
    actual: list[MLForecastPointResponse]
    predictions: list[MLForecastPointResponse]
    metrics: dict[str, float]
    selected_algorithm: str
    lag_count: int
    frequency: str
    date_column: str
    target_column: str
    details: dict[str, Any]
