
from fastapi import APIRouter, HTTPException, Request

from quantlyra.machine_learning import (
    MLTaskType,
    MLModelConfig,
    MLTrainingConfig,
    MLEngineRequest,
    MLOperation,
)

from quantlyra.api.schemas import (
    MLTrainingRequest,
    MLTrainingResponse,
    MLModelResponse,
    MLModelListResponse,
    MLPredictionRequest,
    MLPredictionResponse,
    MLAnomalyDetectionRequest,
    MLAnomalyDetectionResponse,
    MLClusteringRequest,
    MLClusteringResponse,
    MLForecastRequest,
    MLForecastResponse,
)

from quantlyra.api.serialization import (
    build_ml_training_response,
    build_ml_model_response,
    build_ml_model_list_response,
    build_ml_prediction_response,
    build_ml_anomaly_response,
    build_ml_clustering_response,
    build_ml_forecast_response,
)


router = APIRouter(tags=["Machine Learning"])


def _get_dataframe(
    request: Request,
    file_id: str,
    table_name: str,
):
    datasets = request.app.state.datasets

    try:
        datasets.get_source(file_id)
    except KeyError as error:
        raise HTTPException(
            status_code=404,
            detail="Dataset not found",
        ) from error

    try:
        return datasets.get_table(file_id, table_name)
    except KeyError as error:
        raise HTTPException(
            status_code=404,
            detail="Table not found",
        ) from error


def _get_model_registry(request: Request):
    return request.app.state.model_registry


def _execute_ml_operation(
    request: Request,
    dataframe,
    operation: MLOperation,
    options: dict | None = None,
    training_result=None,
):
    engine_request = MLEngineRequest(
        operation=operation,
        training_result=training_result,
        options=options or {},
    )

    try:
        return request.app.state.ml_engine.execute(
            dataframe,
            engine_request,
        )
    except (ValueError, TypeError, KeyError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

@router.post(
    "/datasets/{file_id}/tables/{table_name}/machine-learning/train",
    response_model=MLTrainingResponse,
)
def train_table_model(
    file_id: str,
    table_name: str,
    body: MLTrainingRequest,
    request: Request,
) -> MLTrainingResponse:
    dataframe = _get_dataframe(
        request,
        file_id,
        table_name,
    )

    try:
        model_config = MLModelConfig(
            task_type=MLTaskType(body.task_type),
            target_column=body.target_column,
            feature_columns=body.feature_columns,
        )

        training_config = MLTrainingConfig(
            test_size=body.test_size,
            random_state=body.random_state,
            shuffle=body.shuffle,
            cross_validation=body.cross_validation,
        )

        engine_request = MLEngineRequest(
            operation=MLOperation.TRAIN,
            model_config=model_config,
            training_config=training_config,
        )

        result = request.app.state.ml_engine.execute(
            dataframe,
            engine_request,
        )

        entry = _get_model_registry(request).register_model(
            training_result=result,
            name=body.model_name,
            description=body.description,
            tags=body.tags,
        )

    except (ValueError, TypeError, KeyError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    return build_ml_training_response(
        entry=entry,
        result=result,
    )

@router.get(
    "/machine-learning/models",
    response_model=MLModelListResponse,
)
def list_ml_models(
    request: Request,
) -> MLModelListResponse:
    try:
        entries = _get_model_registry(request).list_models()
    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    return build_ml_model_list_response(entries)


@router.get(
    "/machine-learning/models/{model_id}",
    response_model=MLModelResponse,
)
def get_ml_model(
    model_id: str,
    request: Request,
) -> MLModelResponse:
    try:
        entry = _get_model_registry(request).get_entry(model_id)
    except KeyError as error:
        raise HTTPException(
            status_code=404,
            detail="Model not found",
        ) from error
    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    return build_ml_model_response(entry)


@router.delete(
    "/machine-learning/models/{model_id}",
)
def delete_ml_model(
    model_id: str,
    request: Request,
) -> dict[str, str | bool]:
    try:
        _get_model_registry(request).delete_model(model_id)
    except KeyError as error:
        raise HTTPException(
            status_code=404,
            detail="Model not found",
        ) from error
    except (ValueError, TypeError, OSError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    return {
        "model_id": model_id,
        "deleted": True,
    }

@router.post(
    "/datasets/{file_id}/tables/{table_name}/machine-learning/models/{model_id}/predict",
    response_model=MLPredictionResponse,
)
def predict_table_values(
    file_id: str,
    table_name: str,
    model_id: str,
    body: MLPredictionRequest,
    request: Request,
) -> MLPredictionResponse:
    dataframe = _get_dataframe(
        request,
        file_id,
        table_name,
    )

    try:
        training_result = _get_model_registry(request).get_model(
            model_id
        )
    except KeyError as error:
        raise HTTPException(
            status_code=404,
            detail="Model not found",
        ) from error
    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    result = _execute_ml_operation(
        request=request,
        dataframe=dataframe,
        operation=MLOperation.PREDICT,
        training_result=training_result,
        options={
            "include_probabilities": body.include_probabilities,
        },
    )

    return build_ml_prediction_response(result)

@router.post(
    "/datasets/{file_id}/tables/{table_name}/machine-learning/anomalies/detect",
    response_model=MLAnomalyDetectionResponse,
)
def detect_table_anomalies(
    file_id: str,
    table_name: str,
    body: MLAnomalyDetectionRequest,
    request: Request,
) -> MLAnomalyDetectionResponse:
    dataframe = _get_dataframe(
        request,
        file_id,
        table_name,
    )

    result = _execute_ml_operation(
        request=request,
        dataframe=dataframe,
        operation=MLOperation.ANOMALY_DETECTION,
        options={
            "method": body.method,
            "contamination": body.contamination,
            "threshold": body.threshold,
            "random_state": body.random_state,
        },
    )

    return build_ml_anomaly_response(
        table_name=table_name,
        result=result,
    )

@router.post(
    "/datasets/{file_id}/tables/{table_name}/machine-learning/clustering/run",
    response_model=MLClusteringResponse,
)
def run_table_clustering(
    file_id: str,
    table_name: str,
    body: MLClusteringRequest,
    request: Request,
) -> MLClusteringResponse:
    dataframe = _get_dataframe(
        request,
        file_id,
        table_name,
    )

    result = _execute_ml_operation(
        request=request,
        dataframe=dataframe,
        operation=MLOperation.CLUSTERING,
        options={
            "method": body.method,
            "n_clusters": body.n_clusters,
            "eps": body.eps,
            "min_samples": body.min_samples,
            "random_state": body.random_state,
        },
    )

    return build_ml_clustering_response(
        table_name=table_name,
        result=result,
    )

@router.post(
    "/datasets/{file_id}/tables/{table_name}/machine-learning/forecast",
    response_model=MLForecastResponse,
)
def forecast_table_values(
    file_id: str,
    table_name: str,
    body: MLForecastRequest,
    request: Request,
) -> MLForecastResponse:
    dataframe = _get_dataframe(
        request,
        file_id,
        table_name,
    )

    result = _execute_ml_operation(
        request=request,
        dataframe=dataframe,
        operation=MLOperation.FORECAST,
        options={
            "date_column": body.date_column,
            "target_column": body.target_column,
            "horizon": body.horizon,
            "lag_count": body.lag_count,
            "test_size": body.test_size,
            "random_state": body.random_state,
        },
    )

    return build_ml_forecast_response(
        table_name=table_name,
        result=result,
    )
