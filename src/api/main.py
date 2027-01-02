"""FastAPI application factory and ASGI entry point."""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from typing import Callable

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.api import __version__
from src.api.dependencies import (
    ModelNotReadyError,
    PredictionService,
    build_prediction_service,
)
from src.api.routes import health, model, predictions, automatic, manual, history
from src.forecasting.forecast_repository import ForecastRepository
from src.api.schemas import (
    ErrorDetail,
    ErrorResponse,
    ModelInfoResponse,
    TrainingDateRange,
    ValidationIssue,
)
from src.models.candidate_03 import (
    CANDIDATE_ID,
    ESTIMATOR_CONFIGURATION,
    FEATURE_NAMES,
    MODEL_NAME,
    MODEL_VERSION,
    TARGET_COLUMN,
)
from src.models.candidate_03_inference import configured_artifact_paths
from src.serving.prediction_service import (
    InvalidObservationInputError,
    PredictionError,
)


LOGGER = logging.getLogger(__name__)
APPLICATION_NAME = "AQI Forecast API"
APPLICATION_DESCRIPTION = (
    "Controlled demonstration/development REST API for next-day Delhi station AQI "
    "forecasts using the packaged Candidate 03 model. Not hardened for unrestricted "
    "public exposure."
)


def _default_model_info() -> ModelInfoResponse:
    return ModelInfoResponse(
        model_name=MODEL_NAME,
        model_version=MODEL_VERSION,
        candidate_id=CANDIDATE_ID,
        target_column=TARGET_COLUMN,
        feature_count=len(FEATURE_NAMES),
        ordered_feature_names=list(FEATURE_NAMES),
        estimator_configuration=dict(ESTIMATOR_CONFIGURATION),
    )


def _model_info_from_manifest() -> ModelInfoResponse:
    """Supplement frozen code metadata with available training dates from manifest."""
    _, manifest_path = configured_artifact_paths()
    with manifest_path.open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    info = _default_model_info()
    training = manifest.get("training") if isinstance(manifest, dict) else None
    if not isinstance(training, dict):
        return info
    origin = training.get("origin_date_range")
    target = training.get("target_date_range")
    if not isinstance(origin, dict) or not isinstance(target, dict):
        return info
    try:
        info.training_date_range = TrainingDateRange(
            origin_start=origin["start"],
            origin_end=origin["end"],
            target_start=target["start"],
            target_end=target["end"],
        )
    except (KeyError, TypeError, ValueError):
        LOGGER.warning("Candidate 03 manifest has no usable training date range.")
    return info


def create_app(
    *,
    prediction_service: PredictionService | None = None,
    service_factory: Callable[[], PredictionService] | None = None,
    model_info_loader: Callable[[], ModelInfoResponse] | None = None,
) -> FastAPI:
    """Create an isolated app with injectable app-scoped prediction service."""
    if prediction_service is not None and service_factory is not None:
        raise ValueError("Provide either prediction_service or service_factory, not both.")

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.prediction_service = None
        application.state.forecast_repository = ForecastRepository()
        application.state.observations_provider = None
        application.state.model_info = _default_model_info()
        try:
            if prediction_service is not None:
                if not isinstance(prediction_service, PredictionService):
                    raise TypeError(
                        "prediction_service does not implement the service contract."
                    )
                application.state.prediction_service = prediction_service
            if service_factory is not None:
                LOGGER.info("Initializing Candidate 03 prediction service.")
                loaded_service = service_factory()
                if not isinstance(loaded_service, PredictionService):
                    raise TypeError(
                        "The service factory did not return a prediction service."
                    )
                metadata = (
                    model_info_loader()
                    if model_info_loader is not None
                    else _default_model_info()
                )
                application.state.prediction_service = loaded_service
                application.state.model_info = metadata
                LOGGER.info("Candidate 03 prediction service is ready.")
        except Exception:
            application.state.prediction_service = None
            LOGGER.exception("Candidate 03 application initialization failed.")
            raise
        try:
            yield
        finally:
            application.state.prediction_service = None
            LOGGER.info("AQI Forecast API application shutdown complete.")

    application = FastAPI(
        title=APPLICATION_NAME,
        description=APPLICATION_DESCRIPTION,
        version=__version__,
        lifespan=lifespan,
    )
    application.include_router(health.router)
    application.include_router(model.router)
    application.include_router(predictions.router)
    application.include_router(automatic.router)
    application.include_router(manual.router)
    application.include_router(history.router)

    @application.exception_handler(RequestValidationError)
    async def request_validation_error(
        _request: Request, error: RequestValidationError
    ) -> JSONResponse:
        details = [
            ValidationIssue(
                location=[
                    str(part) if not isinstance(part, int) else part
                    for part in item["loc"]
                ],
                message=item["msg"],
                code=item["type"],
            )
            for item in error.errors()
        ]
        LOGGER.warning("Request validation rejected at the API boundary.")
        return JSONResponse(
            status_code=422,
            content=ErrorResponse(
                error=ErrorDetail(
                    code="request_validation_error",
                    message="Request validation failed.",
                    details=details,
                )
            ).model_dump(mode="json"),
        )

    @application.exception_handler(ModelNotReadyError)
    async def model_not_ready(
        _request: Request, _error: ModelNotReadyError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=ErrorResponse(
                error=ErrorDetail(
                    code="model_not_ready",
                    message="The prediction model is not ready.",
                )
            ).model_dump(mode="json"),
        )

    @application.exception_handler(InvalidObservationInputError)
    async def invalid_observation(
        _request: Request, _error: InvalidObservationInputError
    ) -> JSONResponse:
        LOGGER.warning("Live feature preparation rejected observation input.")
        return JSONResponse(
            status_code=422,
            content=ErrorResponse(
                error=ErrorDetail(
                    code="invalid_observation_input",
                    message="Observation input is invalid for forecasting.",
                )
            ).model_dump(mode="json"),
        )

    @application.exception_handler(PredictionError)
    async def prediction_error(
        _request: Request, error: PredictionError
    ) -> JSONResponse:
        LOGGER.error(
            "Candidate 03 prediction failed.",
            exc_info=(type(error), error, error.__traceback__),
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=ErrorResponse(
                error=ErrorDetail(
                    code="prediction_failed",
                    message="The prediction could not be completed.",
                )
            ).model_dump(mode="json"),
        )

    @application.exception_handler(Exception)
    async def unexpected_error(_request: Request, error: Exception) -> JSONResponse:
        LOGGER.error(
            "Unexpected AQI Forecast API error.",
            exc_info=(type(error), error, error.__traceback__),
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=ErrorResponse(
                error=ErrorDetail(
                    code="internal_error",
                    message="An internal server error occurred.",
                )
            ).model_dump(mode="json"),
        )

    return application


app = create_app(
    service_factory=build_prediction_service,
    model_info_loader=_model_info_from_manifest,
)
