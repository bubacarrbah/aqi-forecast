"""Tests for the dedicated manual what-if API route."""

from __future__ import annotations

import math
from datetime import timedelta

import numpy as np
import pandas as pd

from src.features.build_live_features import EligibilityPolicy
from src.models.candidate_03 import FEATURE_NAMES
from src.models.candidate_03_inference import PREDICTION_COLUMN
from src.serving.prediction_service import PredictionServiceResult


class ManualFakeService:
    def predict(self, **_kwargs):
        raise AssertionError("Manual route must not use hourly observation inference.")

    def predict_manual(self, feature_values):
        assert list(feature_values) == list(FEATURE_NAMES)
        return 123.25


class ScenarioExampleService(ManualFakeService):
    eligibility_policy = EligibilityPolicy(
        max_latest_observation_age=timedelta(hours=2),
        minimum_current_day_hourly_observations=20,
        require_valid_current_day_aqi=True,
        minimum_historical_context_days=5,
    )


class ScenarioExampleProvider:
    def __init__(self) -> None:
        self.frame = _scenario_observations()

    def forecast_context(self, station_id, forecast_date):
        day = pd.Timestamp(forecast_date, tz="Asia/Kolkata").normalize()
        station = self.frame.loc[self.frame["station_id"] == station_id]
        local_dates = station["timestamp"].dt.normalize()
        return (
            station.loc[local_dates < day].copy(),
            station.loc[local_dates == day].copy(),
        )


class ScenarioExecutionService(ScenarioExampleService):
    def predict(
        self,
        *,
        historical_hourly_observations,
        latest_hourly_observations,
        forecast_date,
    ):
        from src.features.build_live_features import build_live_features

        features, eligibility = build_live_features(
            historical_hourly_observations,
            latest_hourly_observations,
            forecast_date,
            self.eligibility_policy,
        )
        predictions = pd.DataFrame(
            [
                {
                    "station_id": row["station_id"],
                    "forecast_origin_date": row["date"],
                    "target_date": row["date"] + pd.Timedelta(days=1),
                    PREDICTION_COLUMN: 120.0,
                }
                for row in features.to_dict(orient="records")
            ]
        )
        return PredictionServiceResult(predictions, eligibility)


def _scenario_observations() -> pd.DataFrame:
    timestamps = pd.date_range(
        "2024-01-02 00:00",
        "2024-01-10 23:00",
        freq="h",
        tz="Asia/Kolkata",
    )
    rows = []
    for station_id in ("working", "partial", "empty"):
        frame = pd.DataFrame(
            {
                "station_id": station_id,
                "station_name": f"Station {station_id}",
                "agency": "CPCB",
                "timestamp": timestamps,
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
        )
        if station_id == "working":
            frame.loc[frame["timestamp"] == timestamps[-1], [
                "PM2.5 (µg/m³)",
                "PM10 (µg/m³)",
                "NO2 (µg/m³)",
                "SO2 (µg/m³)",
                "CO (mg/m³)",
                "Ozone (µg/m³)",
                "NH3 (µg/m³)",
                "AT (°C)",
                "RH (%)",
                "WS (m/s)",
            ]] = np.nan
        elif station_id == "partial":
            latest_day = frame["timestamp"].dt.date == pd.Timestamp("2024-01-10").date()
            frame.loc[latest_day, ["AT (°C)", "WS (m/s)"]] = np.nan
        else:
            latest_day = frame["timestamp"].dt.date == pd.Timestamp("2024-01-10").date()
            frame.loc[latest_day, [
                "PM2.5 (µg/m³)",
                "PM10 (µg/m³)",
                "NO2 (µg/m³)",
                "SO2 (µg/m³)",
                "CO (mg/m³)",
                "Ozone (µg/m³)",
                "NH3 (µg/m³)",
                "AT (°C)",
                "RH (%)",
                "WS (m/s)",
            ]] = np.nan
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def test_valid_manual_request_returns_manual_label(client_for) -> None:
    payload = {"forecast_inputs": {name: 1.0 for name in FEATURE_NAMES}}
    with client_for(ManualFakeService()) as client:
        response = client.post("/predictions/manual", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction_mode"] == "manual_what_if"
    assert body["submitted_feature_count"] == 41
    assert body["ordered_feature_names"] == list(FEATURE_NAMES)
    assert body["predicted_aqi"] == 123.25
    assert body["category"] == "Moderate"


def test_manual_request_rejects_missing_and_extra_features(client_for) -> None:
    missing = {name: 1.0 for name in FEATURE_NAMES[:-1]}
    extra = {name: 1.0 for name in FEATURE_NAMES}
    extra["unexpected"] = 1.0
    with client_for(ManualFakeService()) as client:
        missing_response = client.post(
            "/predictions/manual", json={"forecast_inputs": missing}
        )
        extra_response = client.post(
            "/predictions/manual", json={"forecast_inputs": extra}
        )
    assert missing_response.status_code == 422
    assert extra_response.status_code == 422


def test_manual_request_rejects_nan_and_numeric_strings(client_for) -> None:
    payload = {"forecast_inputs": {name: 1.0 for name in FEATURE_NAMES}}
    payload["forecast_inputs"][FEATURE_NAMES[0]] = math.nan
    with client_for(ManualFakeService()) as client:
        nan_response = client.post(
            "/predictions/manual",
            content=__import__("json").dumps(payload),
            headers={"content-type": "application/json"},
        )
    payload = {"forecast_inputs": {name: 1.0 for name in FEATURE_NAMES}}
    payload["forecast_inputs"][FEATURE_NAMES[0]] = "1.0"
    with client_for(ManualFakeService()) as client:
        string_response = client.post(
            "/predictions/manual", json=payload
        )
    assert nan_response.status_code == 422
    assert string_response.status_code == 422


def test_scenario_example_uses_latest_row_with_finite_source_values(client_for) -> None:
    from fastapi.testclient import TestClient
    from src.api.main import create_app

    app = create_app(prediction_service=ScenarioExampleService())
    with TestClient(app) as client:
        app.state.observations_provider = ScenarioExampleProvider()
        response = client.get(
            "/predictions/manual/scenario/example",
            params={
                "station_id": "working",
                "forecast_origin_date": "2024-01-10",
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["source_measurement_timestamp"] == "2024-01-10T22:00:00+05:30"
    assert body["actual_input_values"]["PM2.5 (µg/m³)"] == 22.5
    assert body["eligible"] is True
    assert body["missing_predictors"] == []
    assert len(body["engineered_feature_vector"]) == 41


def test_scenario_example_explains_incomplete_vector_and_no_source_values(client_for) -> None:
    from fastapi.testclient import TestClient
    from src.api.main import create_app

    app = create_app(prediction_service=ScenarioExampleService())
    with TestClient(app) as client:
        app.state.observations_provider = ScenarioExampleProvider()
        partial = client.get(
            "/predictions/manual/scenario/example",
            params={
                "station_id": "partial",
                "forecast_origin_date": "2024-01-10",
            },
        )
        empty = client.get(
            "/predictions/manual/scenario/example",
            params={
                "station_id": "empty",
                "forecast_origin_date": "2024-01-10",
            },
        )

    assert partial.status_code == 200
    partial_body = partial.json()
    assert partial_body["eligible"] is True
    assert partial_body["engineered_feature_vector"] is None
    assert partial_body["missing_predictors"] == [
        "temperature_mean_origin_day",
        "wind_speed_mean_origin_day",
    ]
    assert empty.status_code == 422
    assert "No finite supported" in empty.json()["detail"]


def test_scenario_example_invalid_date_returns_pydantic_validation_details(
    client_for,
) -> None:
    with client_for(ScenarioExampleService()) as client:
        response = client.get(
            "/predictions/manual/scenario/example",
            params={
                "station_id": "working",
                "forecast_origin_date": "not-a-date",
            },
        )

    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "request_validation_error"
    assert body["error"]["details"][0]["location"] == [
        "query",
        "forecast_origin_date",
    ]
    assert "date" in body["error"]["details"][0]["message"].lower()


def test_scenario_changes_only_the_measurement_the_user_changed(client_for) -> None:
    from fastapi.testclient import TestClient
    from src.api.main import create_app

    app = create_app(prediction_service=ScenarioExecutionService())
    with TestClient(app) as client:
        app.state.observations_provider = ScenarioExampleProvider()
        example = client.get(
            "/predictions/manual/scenario/example",
            params={
                "station_id": "working",
                "forecast_origin_date": "2024-01-10",
            },
        ).json()
        scenario = client.post(
            "/predictions/manual/scenario",
            json={
                "station_id": "working",
                "forecast_origin_date": "2024-01-10",
                "modifications": {"PM2.5 (µg/m³)": 50.0},
            },
        )

    assert scenario.status_code == 200
    baseline = example["engineered_feature_vector"]
    changed = scenario.json()["scenario_feature_vector"]
    assert scenario.json()["ordered_feature_names"] == list(FEATURE_NAMES)
    assert scenario.json()["submitted_feature_count"] == 41
    for name in (
        "pm10_mean_origin_day",
        "no2_mean_origin_day",
        "so2_mean_origin_day",
        "temperature_mean_origin_day",
        "humidity_mean_origin_day",
        "wind_speed_mean_origin_day",
    ):
        assert changed[name] == baseline[name]
