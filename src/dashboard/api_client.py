"""HTTP client for the AQI Forecast FastAPI service."""

from __future__ import annotations

import math
from typing import Any
from urllib.parse import urljoin

import requests


class APIClientError(RuntimeError):
    """Base error with a safe message suitable for dashboard display."""


class APIConnectionError(APIClientError):
    """The configured API host could not be reached."""


class APITimeoutError(APIClientError):
    """The API did not respond before the configured timeout."""


class APIHTTPError(APIClientError):
    """The API returned an unsuccessful HTTP response."""

    def __init__(
        self, message: str, *, status_code: int, error_code: str | None = None
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code


class APIResponseError(APIClientError):
    """The API response was malformed or did not match its contract."""


class APIClient:
    """Small reusable HTTP client; predictions are always fetched, never cached."""

    def __init__(
        self,
        base_url: str,
        *,
        connect_timeout_seconds: float = 3.0,
        read_timeout_seconds: float = 30.0,
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/") + "/"
        self.timeout = (connect_timeout_seconds, read_timeout_seconds)
        self._session = session or requests.Session()

    def health(self) -> dict[str, Any]:
        """Return basic process health."""
        body, _ = self._get_json("health")
        if (
            body.get("status") != "ok"
            or not isinstance(body.get("application"), str)
            or not isinstance(body.get("version"), str)
        ):
            raise APIResponseError("The API health response is incomplete.")
        return body

    def readiness(self) -> dict[str, Any]:
        """Return model readiness, distinguishing an expected 503 from API failure."""
        body, status_code = self._get_json("ready", allow_status={503})
        error = body.get("error")
        error_code = error.get("code") if isinstance(error, dict) else None
        if status_code == 503 and error_code == "model_not_ready":
            return {"ready": False, "model_initialized": False}
        if (
            status_code != 200
            or not isinstance(body.get("ready"), bool)
            or not isinstance(body.get("model_initialized"), bool)
        ):
            raise APIResponseError("The API readiness response is incomplete.")
        return body

    def model_info(self) -> dict[str, Any]:
        """Fetch and validate model metadata."""
        body, _ = self._get_json("model/info")
        feature_names = body.get("ordered_feature_names")
        if (
            not isinstance(body.get("model_name"), str)
            or not isinstance(body.get("candidate_id"), str)
            or not isinstance(body.get("model_version"), str)
            or not isinstance(body.get("target_column"), str)
            or not isinstance(feature_names, list)
            or not all(isinstance(name, str) for name in feature_names)
            or isinstance(body.get("feature_count"), bool)
            or not isinstance(body.get("feature_count"), int)
            or body.get("feature_count") != len(feature_names)
            or not isinstance(body.get("estimator_configuration"), dict)
        ):
            raise APIResponseError("The API model metadata response is invalid.")
        training_range = body.get("training_date_range")
        if training_range is not None and (
            not isinstance(training_range, dict)
            or not all(
                isinstance(training_range.get(field), str)
                for field in ("origin_start", "origin_end", "target_start", "target_end")
            )
        ):
            raise APIResponseError("The API training date range is invalid.")
        return body

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Submit a prediction request and validate response shape and finite values."""
        body, _ = self._request_json("POST", "predictions", json=payload)
        self._validate_prediction_response(body)
        return body

    def stations(self) -> dict[str, Any]:
        body, _ = self._get_json("stations")
        if not isinstance(body.get("stations"), list):
            raise APIResponseError("The API stations response is invalid.")
        return body

    def data_status(self) -> dict[str, Any]:
        body, _ = self._get_json("data/status")
        required = (
            "available",
            "observation_count",
            "station_count",
            "latest_timestamp",
            "freshness",
        )
        if not all(field in body for field in required):
            raise APIResponseError("The API data status response is incomplete.")
        return body

    def forecast_station(
        self,
        station_id: str,
        forecast_date: str,
        *,
        regenerate: bool = False,
    ) -> dict[str, Any]:
        body, _ = self._request_json(
            "POST",
            "forecasts",
            json={
                "station_id": station_id,
                "forecast_date": forecast_date,
                "regenerate": regenerate,
            },
        )
        self._validate_prediction_response(body)
        return body

    def forecast_origin_range(self, station_id: str) -> dict[str, Any]:
        body, _ = self._get_json(f"forecasts/dates/{station_id}")
        return body

    def eligible_stations(
        self, forecast_date: str, station_id: str | None = None
    ) -> dict[str, Any]:
        params = {"forecast_date": forecast_date}
        if station_id is not None:
            params["station_id"] = station_id
        body, _ = self._request_json(
            "GET",
            "stations/eligibility",
            params=params,
        )
        return body

    def station_observations(
        self,
        station_id: str,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, Any]:
        params = {"station_id": station_id}
        if start_date:
            params["start_date"] = start_date
        if end_date:
            params["end_date"] = end_date
        body, _ = self._request_json(
            "GET",
            f"stations/{station_id}/observations",
            params=params,
        )
        return body

    def forecast_history(
        self,
        *,
        station_id: str | None = None,
        status: str | None = None,
    ) -> dict[str, Any]:
        params = {}
        if station_id:
            params["station_id"] = station_id
        if status:
            params["status"] = status
        body, _ = self._request_json(
            "GET",
            "forecast-history",
            json=None,
            params=params,
        )
        return body

    def refresh_actuals(self) -> dict[str, Any]:
        body, _ = self._request_json("POST", "forecast-history/refresh-actuals")
        return body

    def predict_scenario(
        self,
        station_id: str,
        forecast_origin_date: str,
        modifications: dict[str, float],
    ) -> dict[str, Any]:
        body, _ = self._request_json(
            "POST",
            "predictions/manual/scenario",
            json={
                "station_id": station_id,
                "forecast_origin_date": forecast_origin_date,
                "modifications": modifications,
            },
        )
        return body

    def scenario_example(
        self,
        station_id: str,
        forecast_origin_date: str,
    ) -> dict[str, Any]:
        body, _ = self._request_json(
            "GET",
            "predictions/manual/scenario/example",
            json=None,
            params={
                "station_id": station_id,
                "forecast_origin_date": forecast_origin_date,
            },
        )
        return body

    def predict_manual(
        self, forecast_inputs: dict[str, float]
    ) -> dict[str, Any]:
        body, _ = self._request_json(
            "POST",
            "predictions/manual",
            json={"forecast_inputs": forecast_inputs},
        )
        if (
            body.get("prediction_mode") != "manual_what_if"
            or not isinstance(body.get("predicted_aqi"), (int, float))
            or not math.isfinite(float(body["predicted_aqi"]))
            or not isinstance(body.get("category"), str)
        ):
            raise APIResponseError("The manual prediction response is invalid.")
        return body

    def _get_json(
        self, endpoint: str, *, allow_status: set[int] | None = None
    ) -> tuple[dict[str, Any], int]:
        return self._request_json("GET", endpoint, allow_status=allow_status)

    def _request_json(
        self,
        method: str,
        endpoint: str,
        *,
        json: dict[str, Any] | None = None,
        allow_status: set[int] | None = None,
        params: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], int]:
        url = urljoin(self.base_url, endpoint)
        try:
            response = self._session.request(
                method,
                url,
                json=json,
                timeout=self.timeout,
                params=params,
            )
        except requests.Timeout as error:
            raise APITimeoutError(
                "The AQI API request timed out. Try again or check API load."
            ) from error
        except requests.ConnectionError as error:
            raise APIConnectionError(
                "The AQI API is unavailable. Confirm the backend is running."
            ) from error
        except requests.RequestException as error:
            raise APIClientError("The AQI API request could not be completed.") from error

        try:
            body = response.json()
        except (ValueError, requests.exceptions.JSONDecodeError) as error:
            raise APIResponseError("The AQI API returned an unreadable response.") from error
        if not isinstance(body, dict):
            raise APIResponseError("The AQI API returned an unexpected response format.")

        if response.status_code >= 400 and response.status_code not in (allow_status or set()):
            error = body.get("error")
            error_code = error.get("code") if isinstance(error, dict) else None
            message = error.get("message") if isinstance(error, dict) else None
            if not isinstance(message, str):
                message = self._detail_message(body.get("detail"))
            if not isinstance(message, str):
                message = f"The AQI API returned HTTP {response.status_code}."
            details = error.get("details") if isinstance(error, dict) else None
            if isinstance(details, list):
                messages = [
                    str(item.get("message"))
                    for item in details
                    if isinstance(item, dict) and isinstance(item.get("message"), str)
                ]
                if messages:
                    message = f"{message} {'; '.join(messages[:3])}"
            raise APIHTTPError(
                message,
                status_code=response.status_code,
                error_code=error_code if isinstance(error_code, str) else None,
            )
        return body, response.status_code

    @staticmethod
    def _detail_message(detail: Any) -> str | None:
        if isinstance(detail, str):
            return detail
        if isinstance(detail, dict):
            message = detail.get("message") or detail.get("msg")
            return message if isinstance(message, str) else None
        if isinstance(detail, list):
            messages = [
                item.get("msg") or item.get("message")
                for item in detail
                if isinstance(item, dict)
            ]
            valid_messages = [message for message in messages if isinstance(message, str)]
            return "; ".join(valid_messages[:3]) if valid_messages else None
        return None

    @staticmethod
    def _validate_prediction_response(body: dict[str, Any]) -> None:
        forecast = body.get("forecast")
        model = body.get("model")
        summary = body.get("summary")
        predictions = body.get("predictions")
        eligibility = body.get("eligibility")
        if (
            not isinstance(forecast, dict)
            or not isinstance(model, dict)
            or not isinstance(summary, dict)
            or not isinstance(predictions, list)
            or not isinstance(eligibility, list)
            or not all(
                isinstance(forecast.get(field), str)
                for field in ("forecast_origin_date", "target_date", "timezone")
            )
            or not all(
                isinstance(model.get(field), str)
                for field in ("model_name", "model_version", "candidate_id")
            )
            or not all(
                isinstance(summary.get(field), int)
                and not isinstance(summary.get(field), bool)
                and summary[field] >= 0
                for field in (
                    "eligible_station_count",
                    "ineligible_station_count",
                    "prediction_count",
                )
            )
            or summary.get("prediction_count") != len(predictions)
        ):
            raise APIResponseError("The API prediction response is incomplete.")

        for prediction in predictions:
            if not isinstance(prediction, dict) or not isinstance(
                prediction.get("station_id"), str
            ):
                raise APIResponseError("The API returned a malformed prediction row.")
            value = prediction.get("predicted_aqi")
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or not isinstance(prediction.get("forecast_origin_date"), str)
                or not isinstance(prediction.get("target_date"), str)
            ):
                raise APIResponseError("The API returned a non-numeric forecast.")

        for report in eligibility:
            if (
                not isinstance(report, dict)
                or not isinstance(report.get("station_id"), str)
                or not isinstance(report.get("eligible"), bool)
                or not isinstance(report.get("eligibility_reasons"), list)
                or not all(
                    isinstance(reason, str)
                    for reason in report.get("eligibility_reasons", [])
                )
            ):
                raise APIResponseError("The API returned a malformed eligibility row.")
