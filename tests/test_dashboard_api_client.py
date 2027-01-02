from __future__ import annotations

from unittest.mock import Mock

import pytest
import requests

from src.dashboard.api_client import (
    APIClient,
    APIConnectionError,
    APIHTTPError,
    APIResponseError,
    APITimeoutError,
)


def response(status: int, body: dict):
    result = Mock()
    result.status_code = status
    result.json.return_value = body
    return result


def client_with_response(status: int, body: dict) -> tuple[APIClient, Mock]:
    session = Mock()
    session.request.return_value = response(status, body)
    return APIClient("http://127.0.0.1:8000", session=session), session


def test_health_and_readiness_contracts_are_parsed():
    client, session = client_with_response(
        200, {"status": "ok", "application": "aqi-forecast-api", "version": "1.0"}
    )
    assert client.health()["status"] == "ok"
    session.request.return_value = response(
        200, {"ready": True, "model_initialized": True}
    )
    assert client.readiness() == {"ready": True, "model_initialized": True}
    assert [call.args[1] for call in session.request.call_args_list] == [
        "http://127.0.0.1:8000/health",
        "http://127.0.0.1:8000/ready",
    ]


def test_not_ready_503_is_a_readiness_state_not_a_transport_error():
    client, _session = client_with_response(
        503, {"error": {"code": "model_not_ready", "message": "Model unavailable"}}
    )
    assert client.readiness() == {"ready": False, "model_initialized": False}


def test_model_metadata_shape_is_validated():
    metadata = {
        "model_name": "candidate",
        "model_version": "1",
        "candidate_id": "candidate_03",
        "target_column": "aqi_next_day",
        "feature_count": 2,
        "ordered_feature_names": ["aqi_current_day", "aqi_lag_1d"],
        "estimator_configuration": {"n_estimators": 3},
    }
    client, _session = client_with_response(200, metadata)
    assert client.model_info() == metadata
    metadata["feature_count"] = 3
    client, _session = client_with_response(200, metadata)
    with pytest.raises(APIResponseError):
        client.model_info()


def test_prediction_serializes_payload_and_validates_response():
    body = {
        "forecast": {
            "forecast_origin_date": "2024-01-01",
            "target_date": "2024-01-02",
            "timezone": "Asia/Kolkata",
        },
        "model": {
            "model_name": "aqi_forecast_candidate_03",
            "model_version": "1.0.0",
            "candidate_id": "candidate_03",
        },
        "summary": {
            "eligible_station_count": 1,
            "ineligible_station_count": 0,
            "prediction_count": 1,
        },
        "predictions": [
            {
                "station_id": "123",
                "forecast_origin_date": "2024-01-01",
                "target_date": "2024-01-02",
                "predicted_aqi": 84.5,
            }
        ],
        "eligibility": [
            {"station_id": "123", "eligible": True, "eligibility_reasons": []}
        ],
    }
    payload = {
        "forecast_date": "2024-01-01",
        "historical_hourly_observations": [],
        "latest_hourly_observations": [{"station_id": "123"}],
    }
    client, session = client_with_response(200, body)
    assert client.predict(payload) == body
    call = session.request.call_args
    assert call.args[:2] == ("POST", "http://127.0.0.1:8000/predictions")
    assert call.kwargs["json"] == payload
    assert call.kwargs["timeout"] == (3.0, 30.0)


@pytest.mark.parametrize(
    ("exception", "expected"),
    [
        (requests.ConnectionError(), APIConnectionError),
        (requests.Timeout(), APITimeoutError),
    ],
)
def test_connection_and_timeout_failures_are_safe(exception, expected):
    session = Mock()
    session.request.side_effect = exception
    client = APIClient("http://127.0.0.1:8000", session=session)
    with pytest.raises(expected) as raised:
        client.health()
    assert "Traceback" not in str(raised.value)


def test_http_error_exposes_api_message_without_raw_response():
    client, _session = client_with_response(
        422,
        {
            "error": {
                "code": "validation_error",
                "message": "Invalid observation",
                "details": [{"message": "timestamp is invalid"}],
            }
        },
    )
    with pytest.raises(APIHTTPError, match="timestamp is invalid") as raised:
        client.predict({})
    assert raised.value.status_code == 422
    assert raised.value.error_code == "validation_error"


def test_http_exception_detail_is_preserved_for_scenario_example_errors():
    client, session = client_with_response(
        422,
        {
            "detail": (
                "No finite supported pollutant or weather measurements are "
                "available for station 5024 on 2026-09-30."
            )
        },
    )
    with pytest.raises(APIHTTPError, match="No finite supported pollutant") as raised:
        client.scenario_example("5024", "2026-09-30")
    assert raised.value.status_code == 422
    assert session.request.call_args.kwargs["params"] == {
        "station_id": "5024",
        "forecast_origin_date": "2026-09-30",
    }


def test_http_pydantic_detail_list_is_human_readable():
    client, _session = client_with_response(
        422,
        {
            "detail": [
                {"loc": ["query", "forecast_origin_date"], "msg": "invalid date"},
                {"loc": ["query", "station_id"], "msg": "field required"},
            ]
        },
    )
    with pytest.raises(APIHTTPError, match="invalid date; field required"):
        client.scenario_example("5024", "bad-date")


def test_malformed_json_and_prediction_rows_are_rejected():
    client, session = client_with_response(200, {})
    session.request.return_value.json.side_effect = ValueError("invalid")
    with pytest.raises(APIResponseError, match="unreadable"):
        client.health()

    client, _session = client_with_response(
        200,
        {
            "forecast": {
                "forecast_origin_date": "2024-01-01",
                "target_date": "2024-01-02",
                "timezone": "Asia/Kolkata",
            },
            "model": {
                "model_name": "aqi_forecast_candidate_03",
                "model_version": "1.0.0",
                "candidate_id": "candidate_03",
            },
            "summary": {
                "eligible_station_count": 1,
                "ineligible_station_count": 0,
                "prediction_count": 1,
            },
            "predictions": [
                {
                    "station_id": "123",
                    "forecast_origin_date": "2024-01-01",
                    "target_date": "2024-01-02",
                    "predicted_aqi": float("inf"),
                }
            ],
            "eligibility": [],
        },
    )
    with pytest.raises(APIResponseError, match="non-numeric"):
        client.predict({})
