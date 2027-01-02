"""Process health and model readiness routes."""

from fastapi import APIRouter, Request

from src.api import __version__
from src.api.dependencies import ModelNotReadyError
from src.api.schemas import ErrorResponse, HealthResponse, ReadinessResponse


router = APIRouter(tags=["health"])
APPLICATION_NAME = "AQI Forecast API"


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Check process health",
)
def health() -> HealthResponse:
    """Report that the API process is responsive, independently of model state."""
    return HealthResponse(
        status="ok",
        application=APPLICATION_NAME,
        version=__version__,
    )


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    responses={503: {"model": ErrorResponse, "description": "Model is not ready."}},
    summary="Check model readiness",
)
def readiness(request: Request) -> ReadinessResponse:
    """Return 503 until the app-scoped prediction service is initialized."""
    initialized = getattr(request.app.state, "prediction_service", None) is not None
    if not initialized:
        raise ModelNotReadyError("Prediction service is not initialized.")
    return ReadinessResponse(ready=True, model_initialized=True)
