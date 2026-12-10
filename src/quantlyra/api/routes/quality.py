from fastapi import APIRouter, HTTPException, Request

from quantlyra.data_quality import check_dataframe
from quantlyra.api.serialization import build_quality_rules
from quantlyra.api.schemas import (
    QualityCheckRequest,
    QualityIssueResponse,
    QualityReportResponse,
)

router = APIRouter()


@router.post(
    "/datasets/{file_id}/tables/{table_name}/quality/check",
    response_model=QualityReportResponse,
    tags=["Data Quality"],
)
def check_table_quality(
    file_id: str,
    table_name: str,
    request: Request,
    body: QualityCheckRequest,
) -> QualityReportResponse:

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
        rules = build_quality_rules(body.rules)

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
