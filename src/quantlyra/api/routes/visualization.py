from fastapi import APIRouter, HTTPException, Request

from quantlyra.api.schemas import (
    VisualizationRequest,
    VisualizationBatchRequest,
    ChartResultResponse,
    VisualizationBatchResponse,
)

from quantlyra.api.serialization import (
    build_chart_response,
    build_visualization_batch_response,
)

from quantlyra.visualization import (
    ChartConfig,
    VisualizationEngine,
)


router = APIRouter(tags=["Visualization"])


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


def _build_config(body) -> ChartConfig:
    return ChartConfig(
        chart_type=body.chart_type,
        x_column=body.x_column,
        y_columns=body.y_columns,
        title=body.title,
        color_column=body.color_column,
        aggregation=body.aggregation,
        sort_ascending=body.sort_ascending,
        limit=body.limit,
        options=body.options,
    )


@router.post(
    "/datasets/{file_id}/tables/{table_name}/visualization/build",
    response_model=ChartResultResponse,
)
def build_table_visualization(
    file_id: str,
    table_name: str,
    body: VisualizationRequest,
    request: Request,
) -> ChartResultResponse:
    dataframe = _get_dataframe(
        request,
        file_id,
        table_name,
    )

    try:
        config = _build_config(body.config)

        result = VisualizationEngine().build(
            dataframe=dataframe,
            config=config,
        )

    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    return build_chart_response(result)


@router.post(
    "/datasets/{file_id}/tables/{table_name}/visualization/build-many",
    response_model=VisualizationBatchResponse,
)
def build_multiple_visualizations(
    file_id: str,
    table_name: str,
    body: VisualizationBatchRequest,
    request: Request,
) -> VisualizationBatchResponse:
    dataframe = _get_dataframe(
        request,
        file_id,
        table_name,
    )

    try:
        configs = [
            _build_config(config)
            for config in body.configs
        ]

        results = VisualizationEngine().build_many(
            dataframe=dataframe,
            configs=configs,
        )

    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    return build_visualization_batch_response(
        table_name=table_name,
        results=results,
    )