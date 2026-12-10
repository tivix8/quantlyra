from fastapi import APIRouter, HTTPException, Query, Request

from quantlyra.api.schemas import (
    RelationshipDetectionRequest,
    RelationshipResponse,
    RelationshipEventResponse,
)

from quantlyra.api.serialization import (
    build_relationship_response,
    build_relationship_event_response,
)

from quantlyra.data_integration import (
    ColumnPair,
    RelationshipManager,
    RelationshipOrigin,
    RelationshipStatus,
    TableRef,
    TableRelationship,
    match_columns,
    detect_relationships,
)

router = APIRouter()

@router.post(
    "/relationships/detect",
    response_model=list[RelationshipResponse],
    tags=["Data Integration"],
)
        
def detect_table_relationships(
    request: Request,
    body: RelationshipDetectionRequest,
) -> list[RelationshipResponse]:

    if (
        body.left_file_id == body.right_file_id
        and body.left_table_name == body.right_table_name
    ):
        raise HTTPException(
            status_code=400,
            detail="Cannot detect relationships within the same table",
        )

    try:
        request.app.state.datasets.get_source(body.left_file_id)
        request.app.state.datasets.get_source(body.right_file_id)
    except KeyError as error:
        raise HTTPException(
            status_code=404,
            detail="Dataset not found",
        ) from error

    try:
        left_dataframe = request.app.state.datasets.get_table(
            body.left_file_id,
            body.left_table_name,
        )

        right_dataframe = request.app.state.datasets.get_table(
            body.right_file_id,
            body.right_table_name,
        )

        matches = match_columns(
            left=left_dataframe,
            right=right_dataframe,
            min_name_similarity=body.min_name_similarity,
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
                    source_id=body.left_file_id,
                    table_name=body.left_table_name,
                ),
                right_table=TableRef(
                    source_id=body.right_file_id,
                    table_name=body.right_table_name,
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
                request.app.state.relationship_manager.add_relationship(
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

@router.get(
    "/relationships",
    response_model=list[RelationshipResponse],
    tags=["Data Integration"],
)
def get_relationships(
    request: Request,
    status: RelationshipStatus | None = None,
    include_stale: bool = Query(default=False),
) -> list[RelationshipResponse]:

    relationships = (
        request.app.state.relationship_manager.get_relationships(
            status=status,
            include_stale=include_stale,
        )
    )

    return [
        build_relationship_response(relationship)
        for relationship in relationships
    ]

@router.get(
    "/relationships/{relationship_id}",
    response_model=RelationshipResponse,
    tags=["Data Integration"],
)
def get_relationship(
    relationship_id: str,
    request: Request,
) -> RelationshipResponse:

    try:
        relationship = (
            request.app.state.relationship_manager.get_relationship(
                relationship_id
            )
        )
    except KeyError as error:
        raise HTTPException(
            status_code=404,
            detail="Relationship not found",
        ) from error

    return build_relationship_response(relationship)

@router.post(
    "/relationships/{relationship_id}/confirm",
    response_model=RelationshipResponse,
    tags=["Data Integration"],
)
def confirm_relationship(
    relationship_id: str,
    request: Request,
) -> RelationshipResponse:

    try:
        relationship = (
            request.app.state.relationship_manager.confirm_relationship(
                relationship_id
            )
        )

        request.app.state.relationship_graph.sync(
            request.app.state.relationship_manager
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

@router.post(
    "/relationships/{relationship_id}/reject",
    response_model=RelationshipResponse,
    tags=["Data Integration"],
)
def reject_relationship(
    relationship_id: str,
    request: Request,
) -> RelationshipResponse:

    try:
        relationship = (
            request.app.state.relationship_manager.reject_relationship(
                relationship_id
            )
        )

        request.app.state.relationship_graph.sync(
            request.app.state.relationship_manager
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

@router.get(
    "/relationships/{relationship_id}/history",
    response_model=list[RelationshipEventResponse],
    tags=["Data Integration"],
)
def get_relationship_history(
    relationship_id: str,
    request: Request,
) -> list[RelationshipEventResponse]:

    try:
        request.app.state.relationship_manager.get_relationship(
            relationship_id
        )
    except KeyError as error:
        raise HTTPException(
            status_code=404,
            detail="Relationship not found",
        ) from error

    events = request.app.state.relationship_manager.get_history(
        relationship_id
    )

    return [
        build_relationship_event_response(event)
        for event in events
    ]