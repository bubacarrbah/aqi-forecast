"""Candidate 03 metadata route."""

from fastapi import APIRouter, Depends, Request

from src.api.dependencies import PredictionService, get_prediction_service
from src.api.schemas import ErrorResponse, ModelInfoResponse


router = APIRouter(prefix="/model", tags=["model"])


@router.get(
    "/info",
    response_model=ModelInfoResponse,
    responses={503: {"model": ErrorResponse, "description": "Model is not ready."}},
    summary="Describe the loaded Candidate 03 model",
)
def model_info(
    request: Request,
    _service: PredictionService = Depends(get_prediction_service),
) -> ModelInfoResponse:
    """Return frozen model metadata without exposing artifact paths."""
    return request.app.state.model_info
