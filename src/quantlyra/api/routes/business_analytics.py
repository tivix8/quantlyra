from fastapi import APIRouter, HTTPException, Request

from quantlyra.business_analytics import (
    InventoryColumns,
    ProcurementColumns,
    SalesColumns,
    build_business_report,
    calculate_inventory_metrics,
    calculate_procurement_metrics,
    calculate_sales_metrics,
    inventory_by_dimension,
    procurement_by_dimension,
    procurement_over_time,
    sales_by_dimension,
    sales_over_time,
)

from quantlyra.api.schemas import (
    BusinessMetricsResponse,
    BusinessTableResponse,
    BusinessReportRequest,
    BusinessReportResponse,
    SalesMetricsRequest,
    SalesDimensionRequest,
    SalesOverTimeRequest,
    ProcurementMetricsRequest,
    ProcurementDimensionRequest,
    ProcurementOverTimeRequest,
    InventoryMetricsRequest,
    InventoryDimensionRequest,
)

from quantlyra.api.serialization import (
    build_business_metrics_response,
    build_business_table_response,
    build_business_report_response,
)


router = APIRouter(tags=["Business Analytics"])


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


def _handle_business_error(error: Exception) -> HTTPException:
    return HTTPException(
        status_code=400,
        detail=str(error),
    )


# SALES


@router.post(
    "/datasets/{file_id}/tables/{table_name}/business-analytics/sales/metrics",
    response_model=BusinessMetricsResponse,
)
def get_sales_metrics(
    file_id: str,
    table_name: str,
    request: Request,
    body: SalesMetricsRequest,
) -> BusinessMetricsResponse:
    dataframe = _get_dataframe(
        request,
        file_id,
        table_name,
    )

    try:
        columns = SalesColumns(**body.columns.model_dump())

        metrics = calculate_sales_metrics(
            dataframe,
            columns,
        )

        return build_business_metrics_response(
            table_name,
            metrics,
        )

    except (ValueError, TypeError, KeyError) as error:
        raise _handle_business_error(error) from error


@router.post(
    "/datasets/{file_id}/tables/{table_name}/business-analytics/sales/by-dimension",
    response_model=BusinessTableResponse,
)
def get_sales_by_dimension(
    file_id: str,
    table_name: str,
    request: Request,
    body: SalesDimensionRequest,
) -> BusinessTableResponse:
    dataframe = _get_dataframe(
        request,
        file_id,
        table_name,
    )

    try:
        columns = SalesColumns(**body.columns.model_dump())

        result = sales_by_dimension(
            dataframe,
            columns,
            body.dimension,
        )

        return build_business_table_response(
            table_name,
            result,
        )

    except (ValueError, TypeError, KeyError) as error:
        raise _handle_business_error(error) from error


@router.post(
    "/datasets/{file_id}/tables/{table_name}/business-analytics/sales/over-time",
    response_model=BusinessTableResponse,
)
def get_sales_over_time(
    file_id: str,
    table_name: str,
    request: Request,
    body: SalesOverTimeRequest,
) -> BusinessTableResponse:
    dataframe = _get_dataframe(
        request,
        file_id,
        table_name,
    )

    try:
        columns = SalesColumns(**body.columns.model_dump())

        result = sales_over_time(
            dataframe,
            columns,
            frequency=body.frequency,
        )

        return build_business_table_response(
            table_name,
            result,
        )

    except (ValueError, TypeError, KeyError) as error:
        raise _handle_business_error(error) from error


# PROCUREMENT


@router.post(
    "/datasets/{file_id}/tables/{table_name}/business-analytics/procurement/metrics",
    response_model=BusinessMetricsResponse,
)
def get_procurement_metrics(
    file_id: str,
    table_name: str,
    request: Request,
    body: ProcurementMetricsRequest,
) -> BusinessMetricsResponse:
    dataframe = _get_dataframe(
        request,
        file_id,
        table_name,
    )

    try:
        columns = ProcurementColumns(
            **body.columns.model_dump()
        )

        metrics = calculate_procurement_metrics(
            dataframe,
            columns,
        )

        return build_business_metrics_response(
            table_name,
            metrics,
        )

    except (ValueError, TypeError, KeyError) as error:
        raise _handle_business_error(error) from error


@router.post(
    "/datasets/{file_id}/tables/{table_name}/business-analytics/procurement/by-dimension",
    response_model=BusinessTableResponse,
)
def get_procurement_by_dimension(
    file_id: str,
    table_name: str,
    request: Request,
    body: ProcurementDimensionRequest,
) -> BusinessTableResponse:
    dataframe = _get_dataframe(
        request,
        file_id,
        table_name,
    )

    try:
        columns = ProcurementColumns(
            **body.columns.model_dump()
        )

        result = procurement_by_dimension(
            dataframe,
            columns,
            body.dimension,
        )

        return build_business_table_response(
            table_name,
            result,
        )

    except (ValueError, TypeError, KeyError) as error:
        raise _handle_business_error(error) from error


@router.post(
    "/datasets/{file_id}/tables/{table_name}/business-analytics/procurement/over-time",
    response_model=BusinessTableResponse,
)
def get_procurement_over_time(
    file_id: str,
    table_name: str,
    request: Request,
    body: ProcurementOverTimeRequest,
) -> BusinessTableResponse:
    dataframe = _get_dataframe(
        request,
        file_id,
        table_name,
    )

    try:
        columns = ProcurementColumns(
            **body.columns.model_dump()
        )

        result = procurement_over_time(
            dataframe,
            columns,
            frequency=body.frequency,
        )

        return build_business_table_response(
            table_name,
            result,
        )

    except (ValueError, TypeError, KeyError) as error:
        raise _handle_business_error(error) from error


# INVENTORY


@router.post(
    "/datasets/{file_id}/tables/{table_name}/business-analytics/inventory/metrics",
    response_model=BusinessMetricsResponse,
)
def get_inventory_metrics(
    file_id: str,
    table_name: str,
    request: Request,
    body: InventoryMetricsRequest,
) -> BusinessMetricsResponse:
    dataframe = _get_dataframe(
        request,
        file_id,
        table_name,
    )

    try:
        columns = InventoryColumns(
            **body.columns.model_dump()
        )

        metrics = calculate_inventory_metrics(
            dataframe,
            columns,
            low_stock_threshold=body.low_stock_threshold,
        )

        return build_business_metrics_response(
            table_name,
            metrics,
        )

    except (ValueError, TypeError, KeyError) as error:
        raise _handle_business_error(error) from error


@router.post(
    "/datasets/{file_id}/tables/{table_name}/business-analytics/inventory/by-dimension",
    response_model=BusinessTableResponse,
)
def get_inventory_by_dimension(
    file_id: str,
    table_name: str,
    request: Request,
    body: InventoryDimensionRequest,
) -> BusinessTableResponse:
    dataframe = _get_dataframe(
        request,
        file_id,
        table_name,
    )

    try:
        columns = InventoryColumns(
            **body.columns.model_dump()
        )

        result = inventory_by_dimension(
            dataframe,
            columns,
            dimension=body.dimension,
        )

        return build_business_table_response(
            table_name,
            result,
        )

    except (ValueError, TypeError, KeyError) as error:
        raise _handle_business_error(error) from error


# COMBINED BUSINESS REPORT


@router.post(
    "/business-analytics/report",
    response_model=BusinessReportResponse,
)
def get_business_report(
    request: Request,
    body: BusinessReportRequest,
) -> BusinessReportResponse:
    sales_dataframe = None
    sales_columns = None

    procurement_dataframe = None
    procurement_columns = None

    inventory_dataframe = None
    inventory_columns = None

    try:
        if body.sales is not None:
            sales_dataframe = _get_dataframe(
                request,
                body.sales.source.file_id,
                body.sales.source.table_name,
            )
            sales_columns = SalesColumns(
                **body.sales.columns.model_dump()
            )

        if body.procurement is not None:
            procurement_dataframe = _get_dataframe(
                request,
                body.procurement.source.file_id,
                body.procurement.source.table_name,
            )
            procurement_columns = ProcurementColumns(
                **body.procurement.columns.model_dump()
            )

        if body.inventory is not None:
            inventory_dataframe = _get_dataframe(
                request,
                body.inventory.source.file_id,
                body.inventory.source.table_name,
            )
            inventory_columns = InventoryColumns(
                **body.inventory.columns.model_dump()
            )

        report = build_business_report(
            sales_dataframe=sales_dataframe,
            sales_columns=sales_columns,
            procurement_dataframe=procurement_dataframe,
            procurement_columns=procurement_columns,
            inventory_dataframe=inventory_dataframe,
            inventory_columns=inventory_columns,
            low_stock_threshold=body.low_stock_threshold,
        )

        return build_business_report_response(report)

    except HTTPException:
        raise

    except (ValueError, TypeError, KeyError) as error:
        raise _handle_business_error(error) from error