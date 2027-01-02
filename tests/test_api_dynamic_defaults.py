"""Release regressions for dynamic eligibility defaults and station history."""

from __future__ import annotations

from datetime import date

import pandas as pd

from src.serving.prediction_service import PredictionServiceResult


class MetadataProvider:
    def available_stations(self):
        return [
            {"station_id": "5024", "station_name": "Alipur", "agency": "DPCC"},
            {"station_id": "119", "station_name": "Sirifort", "agency": "CPCB"},
        ]

    def forecast_context(self, station_id, forecast_date):
        historical = pd.DataFrame({"station_id": [station_id]})
        latest = pd.DataFrame({"station_id": [station_id]})
        return historical, latest


class EligibilityService:
    def predict(self, *, historical_hourly_observations, latest_hourly_observations, forecast_date):
        station_id = str(latest_hourly_observations.iloc[0]["station_id"])
        eligible = station_id == "119"
        eligibility = pd.DataFrame(
            [
                {
                    "station_id": station_id,
                    "forecast_date": pd.Timestamp(forecast_date),
                    "eligible": eligible,
                    "eligibility_reasons": [] if eligible else ["invalid_current_day_aqi"],
                }
            ]
        )
        predictions = pd.DataFrame()
        return PredictionServiceResult(predictions=predictions, eligibility=eligibility)


def test_dynamic_default_skips_ineligible_alipur(client_for) -> None:
    service = EligibilityService()
    from fastapi.testclient import TestClient
    from src.api.main import create_app

    app = create_app(prediction_service=service)
    with TestClient(app) as client:
        app.state.observations_provider = MetadataProvider()
        response = client.get(
            "/stations/eligibility",
            params={"forecast_date": date(2026, 9, 30).isoformat()},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["eligible_station_ids"] == ["119"]
    assert body["ineligible_station_ids"][0] == "5024"
    assert body["ineligible_reasons"]["5024"] == ["invalid_current_day_aqi"]


def test_station_specific_eligibility_matches_frontend_preflight(client_for) -> None:
    service = EligibilityService()
    from fastapi.testclient import TestClient
    from src.api.main import create_app

    app = create_app(prediction_service=service)
    with TestClient(app) as client:
        app.state.observations_provider = MetadataProvider()
        eligible = client.get(
            "/stations/eligibility",
            params={"forecast_date": "2026-09-30", "station_id": "119"},
        )
        ineligible = client.get(
            "/stations/eligibility",
            params={"forecast_date": "2026-09-30", "station_id": "5024"},
        )

    assert eligible.status_code == 200
    assert eligible.json()["eligible_station_ids"] == ["119"]
    assert ineligible.status_code == 200
    assert ineligible.json()["eligible_station_ids"] == []
    assert ineligible.json()["ineligible_reasons"]["5024"] == [
        "invalid_current_day_aqi"
    ]
