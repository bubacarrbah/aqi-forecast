"""Candidate 03 prediction route."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends

from src.api.dependencies import PredictionService, get_prediction_service
from src.api.schemas import (
    ForecastMetadata,
    ForecastModelSummary,
    ErrorResponse,
    PredictionItem,
    PredictionRequest,
    PredictionResponse,
    PredictionSummary,
    StationEligibility,
)
from src.features.build_live_features import INDIA_TIMEZONE
from src.models.candidate_03 import CANDIDATE_ID, MODEL_NAME, MODEL_VERSION
from src.models.candidate_03_inference import PREDICTION_COLUMN
from src.serving.prediction_service import PredictionServiceResult


router = APIRouter(tags=["predictions"])


def _observation_frame(records: list[Any]) -> pd.DataFrame:
    """Convert validated schema records using exact source column aliases."""
    return pd.DataFrame(
        [record.model_dump(by_alias=True) for record in records]
    )


def _json_value(value: Any) -> Any:
    """Convert pandas/NumPy values to JSON-safe Python values."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return None if pd.isna(value) else value.isoformat()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, (str, int, float, bool)):
        return value
    if pd.isna(value):
        return None
    return value


def _frame_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {str(key): _json_value(value) for key, value in row.items()}
        for row in frame.to_dict(orient="records")
    ]


def _prediction_items(frame: pd.DataFrame) -> list[PredictionItem]:
    records: list[PredictionItem] = []
    for row in frame.to_dict(orient="records"):
        origin = pd.Timestamp(row["forecast_origin_date"])
        target = pd.Timestamp(row["target_date"])
        if origin.tzinfo is not None:
            origin = origin.tz_convert(INDIA_TIMEZONE)
        if target.tzinfo is not None:
            target = target.tz_convert(INDIA_TIMEZONE)
        records.append(
            PredictionItem(
                station_id=str(row["station_id"]),
                forecast_origin_date=origin.date(),
                target_date=target.date(),
                predicted_aqi=float(row[PREDICTION_COLUMN]),
            )
        )
    return records


def _eligibility_items(frame: pd.DataFrame) -> list[StationEligibility]:
    return [
        StationEligibility.model_validate(record)
        for record in _frame_records(frame)
    ]


@router.post(
    "/predictions",
    response_model=PredictionResponse,
    responses={
        422: {"model": ErrorResponse, "description": "Invalid request or observation input."},
        500: {"model": ErrorResponse, "description": "Prediction or internal failure."},
        503: {"model": ErrorResponse, "description": "Model is not ready."},
    },
    summary="Forecast next-day AQI",
)
def predict(
    payload: PredictionRequest,
    service: PredictionService = Depends(get_prediction_service),
) -> PredictionResponse:
    """Predict next-day AQI using the initialized Candidate 03 service."""
    result = service.predict(
        historical_hourly_observations=_observation_frame(
            payload.historical_hourly_observations
        ),
        latest_hourly_observations=_observation_frame(
            payload.latest_hourly_observations
        ),
        forecast_date=payload.forecast_date,
    )
    if not isinstance(result, PredictionServiceResult):
        raise TypeError("Prediction service returned an unsupported result type.")

    predictions = _prediction_items(result.predictions)
    eligibility = _eligibility_items(result.eligibility)
    eligible_count = sum(item.eligible for item in eligibility)
    origin_date = payload.forecast_date
    return PredictionResponse(
        forecast=ForecastMetadata(
            forecast_origin_date=origin_date,
            target_date=origin_date + timedelta(days=1),
        ),
        model=ForecastModelSummary(
            model_name=MODEL_NAME,
            model_version=MODEL_VERSION,
            candidate_id=CANDIDATE_ID,
        ),
        summary=PredictionSummary(
            eligible_station_count=eligible_count,
            ineligible_station_count=len(eligibility) - eligible_count,
            prediction_count=len(predictions),
        ),
        predictions=predictions,
        eligibility=eligibility,
    )
