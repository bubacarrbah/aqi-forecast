"""Application dependencies and explicit runtime policy configuration."""

from __future__ import annotations

import os
from datetime import timedelta
from typing import Protocol, runtime_checkable

import pandas as pd
from fastapi import Request

from src.features.build_live_features import EligibilityPolicy
from src.serving.prediction_service import Candidate03PredictionService
from src.data.observations_provider import CPCBObservationsProvider
from src.forecasting.forecast_repository import ForecastRepository
from src.models.candidate_03_inference import configured_artifact_paths


@runtime_checkable
class PredictionService(Protocol):
    """Minimum service contract consumed by API routes."""

    def predict(
        self,
        *,
        historical_hourly_observations: pd.DataFrame,
        latest_hourly_observations: pd.DataFrame,
        forecast_date: object,
    ) -> object: ...


class ModelNotReadyError(RuntimeError):
    """Raised when a route needs a service that has not initialized."""


def _required_environment(name: str) -> str:
    value = os.environ.get(name)
    if value is None or not value.strip():
        raise RuntimeError(f"Required API configuration {name} is not set.")
    return value


def _parse_boolean(name: str) -> bool:
    value = _required_environment(name).casefold()
    if value not in {"true", "false"}:
        raise RuntimeError(f"{name} must be 'true' or 'false'.")
    return value == "true"


def configured_eligibility_policy() -> EligibilityPolicy:
    """Build policy only from operator-supplied values; no API-side defaults."""
    try:
        maximum_age_minutes = float(
            _required_environment("AQI_MAX_LATEST_OBSERVATION_AGE_MINUTES")
        )
        minimum_hourly_bins = int(
            _required_environment("AQI_MIN_CURRENT_DAY_HOURLY_OBSERVATIONS")
        )
        minimum_context_days = int(
            _required_environment("AQI_MIN_HISTORICAL_CONTEXT_DAYS")
        )
        maximum_warmup_gap_minutes = float(
            _required_environment("AQI_MAX_CPCB_WARMUP_GAP_MINUTES")
        )
    except ValueError as error:
        raise RuntimeError("API eligibility configuration has an invalid number.") from error

    return EligibilityPolicy(
        max_latest_observation_age=timedelta(minutes=maximum_age_minutes),
        minimum_current_day_hourly_observations=minimum_hourly_bins,
        require_valid_current_day_aqi=_parse_boolean(
            "AQI_REQUIRE_VALID_CURRENT_DAY_AQI"
        ),
        minimum_historical_context_days=minimum_context_days,
        max_cpcb_warmup_observation_gap=timedelta(
            minutes=maximum_warmup_gap_minutes
        ),
    )


def build_prediction_service() -> Candidate03PredictionService:
    """Load the packaged model through the existing serving service factory."""
    model_path, manifest_path = configured_artifact_paths()
    return Candidate03PredictionService.from_artifacts(
        eligibility_policy=configured_eligibility_policy(),
        model_path=model_path,
        manifest_path=manifest_path,
    )


def get_prediction_service(request: Request) -> PredictionService:
    """Retrieve the initialized app-scoped service or mark the app unready."""
    service = getattr(request.app.state, "prediction_service", None)
    if service is None:
        raise ModelNotReadyError("Prediction service is not initialized.")
    if not isinstance(service, PredictionService):
        raise ModelNotReadyError("Prediction service is not initialized.")
    return service


def get_observations_provider(request: Request) -> CPCBObservationsProvider:
    provider = getattr(request.app.state, "observations_provider", None)
    if provider is None:
        provider = CPCBObservationsProvider()
        request.app.state.observations_provider = provider
    return provider


def get_forecast_repository(request: Request) -> ForecastRepository:
    repository = getattr(request.app.state, "forecast_repository", None)
    if repository is None:
        repository = ForecastRepository()
        request.app.state.forecast_repository = repository
    return repository
