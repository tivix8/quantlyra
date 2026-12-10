from fastapi import APIRouter
from quantlyra.api.schemas import HealthResponse

router = APIRouter()

@router.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
)
def health_check() -> HealthResponse:
    return HealthResponse(
        status="healthy",
        application="Quantlyra",
        version="0.1.0",
    )