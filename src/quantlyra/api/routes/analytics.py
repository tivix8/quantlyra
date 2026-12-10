from fastapi import APIRouter, HTTPException, Query, Request

from quantlyra.analytics import (
    AnalyticsOperation,
    analyze_dataframe,
)

from quantlyra.api.schemas import (
    AnalyticsRequest,
    AnalyticsResultResponse,
)

from quantlyra.api.serialization import (
    build_analytics_response,
)


router = APIRouter(tags=["Analytics"])

@router.post(
    "/datasets/{file_id}/tables/{table_name}/analytics/run",
    response_model=AnalyticsResultResponse,
)
def run_table_analytics(
    file_id: str,
    table_name: str,
    http_request: Request,
    body: AnalyticsRequest,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> AnalyticsResultResponse:
    try:
        http_request.app.state.datasets.get_source(file_id)
    except KeyError as error:
        raise HTTPException(
            status_code=404,
            detail="Dataset not found",
        ) from error

    try:
        dataframe = http_request.app.state.datasets.get_table(
            file_id,
            table_name,
        )
    except KeyError as error:
        raise HTTPException(
            status_code=404,
            detail="Table not found",
        ) from error

    operations = [
        AnalyticsOperation(
            operation_type=operation.operation_type,
            column=operation.column,
            parameters=dict(operation.parameters),
        )
        for operation in body.operations
    ]

    try:
        result = analyze_dataframe(
            dataframe,
            operations,
        )
    except (ValueError, TypeError, KeyError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    return build_analytics_response(
        table_name=table_name,
        result=result,
        limit=limit,
        offset=offset,
    )
