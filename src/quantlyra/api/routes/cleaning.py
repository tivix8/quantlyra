from fastapi import APIRouter, HTTPException, Request

from quantlyra.api.serialization import (
    build_cleaning_history, 
    build_cleaning_operations,
    build_cleaning_response,
)
from quantlyra.data_cleaning import (
    CleaningResult,
    clean_dataframe,
    undo_last_operation,
)
from quantlyra.api.schemas import (
    CleaningRequest,
    CleaningResultResponse,
    CleaningHistoryResponse,
)

router = APIRouter()

@router.post(
    "/datasets/{file_id}/tables/{table_name}/clean",
    response_model=CleaningResultResponse,
    tags=["Data Cleaning"],
)
def clean_table(
    file_id: str,
    table_name: str,
    request: Request,
    body: CleaningRequest,
) -> CleaningResultResponse:
    try:
        source = request.app.state.datasets.get_source(file_id)
    except KeyError as error:
        raise HTTPException(
            status_code=404,
            detail="Dataset not found",
        ) from error

    try:
        dataframe = request.app.state.datasets.get_table(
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
            body.operations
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
    previous_result = request.app.state.cleaning_results.get(key)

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
    request.app.state.cleaning_results[key] = result

    return build_cleaning_response(
        table_name=table_name,
        result=result,
    )

@router.get(
    "/datasets/{file_id}/tables/{table_name}/cleaning-history",
    response_model=CleaningHistoryResponse,
    tags=["Data Cleaning"],
)
def get_cleaning_history(
    file_id: str,
    table_name: str,
    request: Request,
) -> CleaningHistoryResponse:
    try:
        request.app.state.datasets.get_source(file_id)
    except KeyError as error:
        raise HTTPException(
            status_code=404,
            detail="Dataset not found",
        ) from error

    try:
        request.app.state.datasets.get_table(
            file_id,
            table_name,
        )
    except KeyError as error:
        raise HTTPException(
            status_code=404,
            detail="Table not found",
        ) from error

    result = request.app.state.cleaning_results.get(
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

@router.post(
    "/datasets/{file_id}/tables/{table_name}/undo",
    response_model=CleaningResultResponse,
    tags=["Data Cleaning"],
)
def undo_table_cleaning(
    file_id: str,
    table_name: str,
    request: Request,
) -> CleaningResultResponse:
    try:
        source = request.app.state.datasets.get_source(file_id)
    except KeyError as error:
        raise HTTPException(
            status_code=404,
            detail="Dataset not found",
        ) from error

    try:
        request.app.state.datasets.get_table(
            file_id,
            table_name,
        )
    except KeyError as error:
        raise HTTPException(
            status_code=404,
            detail="Table not found",
        ) from error

    key = (file_id, table_name)
    result = request.app.state.cleaning_results.get(key)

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
        request.app.state.cleaning_results[key] = restored_result
    else:
        del request.app.state.cleaning_results[key]

    return build_cleaning_response(
        table_name=table_name,
        result=restored_result,
    )
