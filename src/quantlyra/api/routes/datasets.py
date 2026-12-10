from tempfile import NamedTemporaryFile
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile

from quantlyra.api.schemas import (
    DatasetUploadResponse,
    TableDataResponse,
    TableProfileResponse,
    NumericStatsResponse,
    CategoricalStatsResponse,
    DatetimeStatsResponse,
    ColumnProfileResponse,
)

from quantlyra.api.serialization import (
    serialize_value,
    build_dataset_response,
)

from quantlyra.data_processing import load_file, profile_dataframe


MAX_UPLOAD_SIZE = 50 * 1024 * 1024
SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xlsm"}

router = APIRouter()

@router.post(
    "/datasets/upload",
    response_model=DatasetUploadResponse,
    tags=["Datasets"],
)
def upload_dataset(
    request: Request,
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

        request.app.state.datasets.add_source(source)

        return build_dataset_response(source)

    finally:
        file.file.close()

        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

@router.get(
    "/datasets",
    response_model=list[DatasetUploadResponse],
    tags=["Datasets"],
)
def get_datasets(request: Request,) -> list[DatasetUploadResponse]:
    return [
        build_dataset_response(source)
        for source in request.app.state.datasets.sources.values()
    ]

@router.get(
    "/datasets/{file_id}",
    response_model=DatasetUploadResponse,
    tags=["Datasets"],
)
def get_dataset(file_id: str, request: Request) -> DatasetUploadResponse:
    try:
        source = request.app.state.datasets.get_source(file_id)
    except KeyError as error:
        raise HTTPException(
            status_code=404,
            detail="Dataset not found",
        ) from error

    return build_dataset_response(source)

@router.get(
    "/datasets/{file_id}/tables/{table_name}",
    response_model=TableDataResponse,
    tags=["Datasets"],
)
def get_table_data(
    request: Request,
    file_id: str,
    table_name: str,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> TableDataResponse:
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


@router.get(
    "/datasets/{file_id}/tables/{table_name}/profile",
    response_model=TableProfileResponse,
    tags=["Profiling"],
)
def get_table_profile(
    file_id: str,
    table_name: str,
    request: Request,
) -> TableProfileResponse:
    try:
        dataframe = request.app.state.datasets.get_table(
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