"""Prediction endpoint validation, serialization, and service delegation tests."""

from __future__ import annotations

import json

import pandas as pd

from src.api.schemas import MAX_TOTAL_OBSERVATIONS
from src.serving.prediction_service import (
    InvalidObservationInputError,
    PredictionError,
)
from conftest import observation, request_payload, service_result


def test_valid_single_station_request_returns_next_day_forecast(
    client_for, fake_service
) -> None:
    with client_for(fake_service) as client:
        response = client.post("/predictions", json=request_payload())

    assert response.status_code == 200
    body = response.json()
    assert body["forecast"] == {
        "forecast_origin_date": "2024-01-10",
        "target_date": "2024-01-11",
        "timezone": "Asia/Kolkata",
    }
    assert body["predictions"] == [
        {
            "station_id": "station-01",
            "forecast_origin_date": "2024-01-10",
            "target_date": "2024-01-11",
            "predicted_aqi": 123.5,
        }
    ]
    assert body["model"]["candidate_id"] == "candidate_03"


def test_multi_station_eligibility_and_predictions_are_separate(
    client_for,
) -> None:
    stations = ("station-01", "station-02")

    class MixedFakeService:
        def predict(self, **_kwargs):
            return service_result(stations, ineligible_ids=("station-02",))

    with client_for(MixedFakeService()) as client:
        response = client.post(
            "/predictions", json=request_payload(stations)
        )

    body = response.json()
    assert response.status_code == 200
    assert [row["station_id"] for row in body["predictions"]] == ["station-01"]
    assert body["summary"] == {
        "eligible_station_count": 1,
        "ineligible_station_count": 1,
        "prediction_count": 1,
    }
    assert [row["station_id"] for row in body["eligibility"]] == list(stations)
    assert body["eligibility"][1]["eligibility_reasons"] == [
        "no_current_day_observations"
    ]


def test_no_eligible_station_returns_empty_predictions_and_report(client_for) -> None:
    class IneligibleOnlyService:
        def predict(self, **_kwargs):
            return service_result(("station-01",), ineligible_ids=("station-01",))

    with client_for(IneligibleOnlyService()) as client:
        response = client.post("/predictions", json=request_payload())

    assert response.status_code == 200
    assert response.json()["predictions"] == []
    assert response.json()["eligibility"][0]["eligible"] is False
    assert response.json()["summary"]["prediction_count"] == 0


def test_observation_columns_and_station_ids_are_preserved(
    client_for, fake_service
) -> None:
    payload = request_payload(("003",))
    payload["historical_hourly_observations"][0].pop("PM10 (µg/m³)")
    payload["latest_hourly_observations"][0].pop("AT (°C)")

    with client_for(fake_service) as client:
        response = client.post("/predictions", json=payload)

    assert response.status_code == 200
    call = fake_service.calls[0]
    historical = call["historical"]
    latest = call["latest"]
    assert historical.loc[0, "station_id"] == "003"
    assert historical.loc[0, "PM2.5 (µg/m³)"] == 22.5
    assert pd.isna(historical.loc[0, "PM10 (µg/m³)"])
    assert "AT (°C)" in latest.columns
    assert pd.isna(latest.loc[0, "AT (°C)"])
    assert call["forecast_date"].isoformat() == "2024-01-10"


def test_missing_required_observation_metadata_is_structured_422(
    client_for, fake_service
) -> None:
    payload = request_payload()
    del payload["historical_hourly_observations"][0]["station_name"]

    with client_for(fake_service) as client:
        response = client.post("/predictions", json=payload)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "request_validation_error"
    assert any(
        "station_name" in issue["location"]
        for issue in response.json()["error"]["details"]
    )


def test_malformed_timestamp_is_structured_422(client_for, fake_service) -> None:
    payload = request_payload()
    payload["latest_hourly_observations"][0]["timestamp"] = "not-a-timestamp"

    with client_for(fake_service) as client:
        response = client.post("/predictions", json=payload)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "request_validation_error"


def test_non_finite_measurement_is_rejected(client_for, fake_service) -> None:
    payload = request_payload()
    payload["latest_hourly_observations"][0]["PM2.5 (µg/m³)"] = float("inf")

    with client_for(fake_service) as client:
        response = client.post(
            "/predictions",
            content=json.dumps(payload, allow_nan=True),
            headers={"content-type": "application/json"},
        )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "request_validation_error"


def test_numeric_strings_are_not_silently_coerced(
    client_for, fake_service
) -> None:
    payload = request_payload()
    payload["latest_hourly_observations"][0]["NO2 (µg/m³)"] = "18.0"

    with client_for(fake_service) as client:
        response = client.post("/predictions", json=payload)

    assert response.status_code == 422


def test_missing_optional_measurements_are_passed_as_missing(
    client_for, fake_service
) -> None:
    payload = request_payload()
    for row in (
        payload["historical_hourly_observations"]
        + payload["latest_hourly_observations"]
    ):
        for name in (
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
        ):
            row.pop(name)

    with client_for(fake_service) as client:
        response = client.post("/predictions", json=payload)

    assert response.status_code == 200
    assert fake_service.calls[0]["historical"].loc[0].drop(
        labels=["station_id", "station_name", "agency", "timestamp"]
    ).isna().all()


def test_observation_input_error_maps_to_422(client_for) -> None:
    from conftest import FakePredictionService

    service = FakePredictionService(error=InvalidObservationInputError("internal detail"))
    with client_for(service) as client:
        response = client.post("/predictions", json=request_payload())

    assert response.status_code == 422
    assert "internal detail" not in response.text


def test_inference_failure_maps_to_generic_500_and_is_logged(
    client_for, caplog
) -> None:
    from conftest import FakePredictionService

    service = FakePredictionService(
        error=PredictionError("private artifact location /secret/model.json")
    )
    with client_for(service) as client:
        response = client.post("/predictions", json=request_payload())

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "prediction_failed"
    assert "/secret/model.json" not in response.text
    assert "private artifact location" in caplog.text


def test_prediction_route_returns_503_when_service_is_not_ready(client_for) -> None:
    with client_for() as client:
        response = client.post("/predictions", json=request_payload())

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "model_not_ready"


def test_service_is_initialized_once_and_reused_for_requests() -> None:
    from fastapi.testclient import TestClient

    from src.api.main import create_app
    from conftest import FakePredictionService

    fake = FakePredictionService()
    factory_calls = []

    def factory():
        factory_calls.append(True)
        return fake

    with TestClient(create_app(service_factory=factory)) as client:
        first = client.post("/predictions", json=request_payload())
        second = client.post("/predictions", json=request_payload())

    assert first.status_code == second.status_code == 200
    assert factory_calls == [True]
    assert len(fake.calls) == 2


def test_request_observation_limit_is_enforced(client_for) -> None:
    payload = request_payload()
    payload["historical_hourly_observations"] = [
        observation("station-01", "2024-01-09T23:00:00+05:30")
        for _ in range(MAX_TOTAL_OBSERVATIONS + 1)
    ]

    from conftest import FakePredictionService

    with client_for(FakePredictionService()) as client:
        response = client.post("/predictions", json=payload)

    assert response.status_code == 422
