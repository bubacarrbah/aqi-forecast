"""Shared deterministic fixtures for API tests."""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.models.candidate_03_inference import PREDICTION_COLUMN
from src.serving.prediction_service import PredictionServiceResult


IST = "Asia/Kolkata"
FORECAST_DATE = date(2024, 1, 10)


def observation(station_id: str, timestamp: str) -> dict[str, Any]:
    return {
        "station_id": station_id,
        "station_name": f"Station {station_id}",
        "agency": "CPCB",
        "timestamp": timestamp,
        "PM2.5 (µg/m³)": 22.5,
        "PM10 (µg/m³)": 55.0,
        "NO2 (µg/m³)": 18.0,
        "SO2 (µg/m³)": 10.0,
        "CO (mg/m³)": 0.4,
        "Ozone (µg/m³)": 25.0,
        "NH3 (µg/m³)": 12.0,
        "AT (°C)": 24.0,
        "RH (%)": 45.0,
        "WS (m/s)": 1.5,
    }


def request_payload(
    station_ids: tuple[str, ...] = ("station-01",),
) -> dict[str, Any]:
    historical = [
        observation(station_id, "2024-01-09T23:00:00+05:30")
        for station_id in station_ids
    ]
    latest = [
        observation(station_id, "2024-01-10T23:00:00+05:30")
        for station_id in station_ids
    ]
    return {
        "forecast_date": FORECAST_DATE.isoformat(),
        "historical_hourly_observations": historical,
        "latest_hourly_observations": latest,
    }


def eligibility_rows(
    station_ids: tuple[str, ...] = ("station-01",),
    *,
    ineligible_ids: tuple[str, ...] = (),
) -> pd.DataFrame:
    rows = []
    for station_id in station_ids:
        eligible = station_id not in ineligible_ids
        rows.append(
            {
                "station_id": station_id,
                "forecast_date": pd.Timestamp(FORECAST_DATE, tz=IST),
                "eligible": eligible,
                "eligibility_reasons": [] if eligible else ["no_current_day_observations"],
                "latest_observation_timestamp": pd.Timestamp(
                    "2024-01-10T23:00:00", tz=IST
                )
                if eligible
                else pd.NaT,
                "latest_observation_age_minutes": 0.0 if eligible else float("nan"),
                "current_day_hourly_bins": 24 if eligible else 0,
                "current_day_missing_hourly_bins": 0 if eligible else 24,
                "current_day_aqi": 110.0 if eligible else float("nan"),
                "current_day_aqi_status": "valid" if eligible else None,
                "valid_current_day_pollutant_count": 4 if eligible else None,
                "historical_context_days_observed": 7 if eligible else 0,
                "historical_context_missing_dates": [],
                "cpcb_warmup_available": eligible,
                "cpcb_warmup_dates_checked": ["2024-01-10"] if eligible else [],
                "cpcb_warmup_incomplete_dates": [],
                "cpcb_warmup_worst_gap_window_start": pd.NaT,
                "cpcb_warmup_worst_gap_window_end": pd.NaT,
                "cpcb_warmup_max_observation_gap_minutes": (
                    60.0 if eligible else float("nan")
                ),
                "cpcb_warmup_max_allowed_gap_minutes": 120.0,
                "rows_excluded_after_forecast_cutoff": 0,
                "missing_predictor_count": 0,
            }
        )
    return pd.DataFrame(rows)


def service_result(
    station_ids: tuple[str, ...] = ("station-01",),
    *,
    ineligible_ids: tuple[str, ...] = (),
) -> PredictionServiceResult:
    eligible_ids = [station for station in station_ids if station not in ineligible_ids]
    predictions = pd.DataFrame(
        {
            "station_id": eligible_ids,
            "forecast_origin_date": [
                pd.Timestamp(FORECAST_DATE, tz=IST) for _ in eligible_ids
            ],
            "target_date": [
                pd.Timestamp("2024-01-11", tz=IST) for _ in eligible_ids
            ],
            PREDICTION_COLUMN: [123.5 + index for index, _ in enumerate(eligible_ids)],
        },
        columns=[
            "station_id",
            "forecast_origin_date",
            "target_date",
            PREDICTION_COLUMN,
        ],
    )
    return PredictionServiceResult(
        predictions=predictions,
        eligibility=eligibility_rows(
            station_ids, ineligible_ids=ineligible_ids
        ),
    )


class FakePredictionService:
    def __init__(
        self,
        result: PredictionServiceResult | None = None,
        error: Exception | None = None,
    ) -> None:
        self.result = result or service_result()
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def predict(
        self,
        *,
        historical_hourly_observations: pd.DataFrame,
        latest_hourly_observations: pd.DataFrame,
        forecast_date: object,
    ) -> PredictionServiceResult:
        self.calls.append(
            {
                "historical": historical_hourly_observations.copy(),
                "latest": latest_hourly_observations.copy(),
                "forecast_date": forecast_date,
            }
        )
        if self.error is not None:
            raise self.error
        return self.result


@pytest.fixture
def fake_service() -> FakePredictionService:
    return FakePredictionService()


@pytest.fixture
def client_for():
    """Create a context-managed client around an injected service."""

    def create(service: FakePredictionService | None = None) -> TestClient:
        return TestClient(create_app(prediction_service=service))

    return create
