from tempfile import TemporaryDirectory
from pathlib import Path
import os
from fastapi import FastAPI

from quantlyra.api.schemas import (
    HealthResponse,
    TableInfo,
    DatasetUploadResponse,
    TableDataResponse,
    NumericStatsResponse,
    CategoricalStatsResponse,
    DatetimeStatsResponse,
    ColumnProfileResponse,
    TableProfileResponse,
    QualityRuleRequest,
    QualityCheckRequest,
    QualityIssueResponse,
    QualityReportResponse,
    CleaningOperationRequest,
    CleaningRequest,
    CleaningStepResponse,
    CleaningResultResponse,
    CleaningHistoryResponse,
    RelationshipDetectionRequest,
    TableRefResponse,
    RelationshipResponse,
    RelationshipEventResponse,
)

from quantlyra.api.serialization import (
    serialize_value,
    build_dataset_response,
    build_quality_rules,
    build_cleaning_operations,
    build_cleaning_history,
    build_cleaning_response,
    build_relationship_response,
    build_relationship_event_response,
)

from quantlyra.data_processing import (
    DatasetCollection,
    load_file,
    profile_dataframe,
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
from quantlyra.machine_learning import MLEngine, ModelRegistry

from quantlyra.api.routes.health import router as health_router
from quantlyra.api.routes.datasets import router as datasets_router
from quantlyra.api.routes.quality import router as quality_router
from quantlyra.api.routes.cleaning import router as cleaning_router
from quantlyra.api.routes.relationships import router as relationships_router
from quantlyra.api.routes.analytics import router as analytics_router
from quantlyra.api.routes.business_analytics import router as business_analytics_router
from quantlyra.api.routes.visualization import router as visualization_router
from quantlyra.api.routes.machine_learning import router as machine_learning_router
MAX_UPLOAD_SIZE = 50 * 1024 * 1024

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xlsm"}


def create_app(data_dir: str | Path | None = None) -> FastAPI:
    app = FastAPI(
        title="Quantlyra API",
        description="API for tabular data processing and analytics",
        version="0.1.0",
    )
    
    app.state.datasets = DatasetCollection()
    app.state.cleaning_results = {}
    app.state.ml_engine = MLEngine()

    app.include_router(health_router)
    app.include_router(datasets_router)
    app.include_router(quality_router)
    app.include_router(cleaning_router)
    app.include_router(relationships_router)
    app.include_router(analytics_router)
    app.include_router(business_analytics_router)
    app.include_router(visualization_router)
    app.include_router(machine_learning_router)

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

    app.state.model_registry = ModelRegistry(
        storage_directory / "machine_learning"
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
    return app


app = create_app(
    data_dir=os.getenv(
        "QUANTLYRA_DATA_DIR",
        str(Path.home() / ".quantlyra" / "data"),
    )
)
