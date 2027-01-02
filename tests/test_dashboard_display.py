from __future__ import annotations

import pandas as pd

from src.dashboard.components.alerts import explain_reason

from src.dashboard.pages.common import prediction_frames
from src.dashboard.state import active_prediction, store_dataset, store_prediction
from src.dashboard.utils.aqi_display import (
    OUT_OF_RANGE_LABEL,
    aqi_category,
)


def test_cpcb_category_boundaries_are_not_rounded():
    assert aqi_category(0) == "Good"
    assert aqi_category(50) == "Good"
    assert aqi_category(50.01) == "Satisfactory"
    assert aqi_category(100) == "Satisfactory"
    assert aqi_category(100.01) == "Moderate"
    assert aqi_category(200) == "Moderate"
    assert aqi_category(200.01) == "Poor"
    assert aqi_category(300) == "Poor"
    assert aqi_category(300.01) == "Very Poor"
    assert aqi_category(400) == "Very Poor"
    assert aqi_category(400.01) == "Severe"
    assert aqi_category(500) == "Severe"
    assert aqi_category(500.1) == OUT_OF_RANGE_LABEL
    assert aqi_category(float("nan")) == "Unavailable"


def test_prediction_result_is_scoped_to_its_uploaded_csv():
    state = {}
    store_dataset(
        state,
        object(),
        filename="one.csv",
        sha256="hash-one",
        size_bytes=1,
    )
    store_prediction(
        state,
        {"predictions": []},
        dataset_sha256="hash-one",
        forecast_date="2024-01-01",
        completed_at=pd.Timestamp("2024-01-01", tz="Asia/Kolkata").to_pydatetime(),
        request_stats={"observations_submitted": 1},
    )
    assert active_prediction(state) == {"predictions": []}
    store_dataset(
        state,
        object(),
        filename="two.csv",
        sha256="hash-two",
        size_bytes=1,
    )
    assert active_prediction(state) is None


def test_no_eligible_station_response_keeps_eligibility_without_forecasts():
    result = {
        "predictions": [],
        "eligibility": [
            {
                "station_id": "station-1",
                "eligible": False,
                "eligibility_reasons": ["no_current_day_observations"],
            }
        ],
    }
    observations = pd.DataFrame(
        [{"station_id": "station-1", "station_name": "Central"}]
    )
    forecasts, eligibility = prediction_frames(result, observations)
    assert forecasts.empty
    assert len(eligibility) == 1
    assert not eligibility.iloc[0]["eligible"]
    assert eligibility.iloc[0]["station_name"] == "Central"


def test_invalid_current_day_aqi_reason_is_specific():
    text = explain_reason("invalid_current_day_aqi")
    assert "CPCB AQI" in text
    assert "insufficient" in text


def test_dynamic_default_station_order_places_eligible_first():
    from src.dashboard.pages.forecasts import ordered_station_ids

    stations = [
        {"station_id": "5024"},
        {"station_id": "119"},
        {"station_id": "103"},
    ]
    assert ordered_station_ids(stations, ["103", "119"]) == [
        "103",
        "119",
        "5024",
    ]


def test_historical_default_skips_ineligible_alipur_without_filtering_options():
    from src.dashboard.pages.historical_forecasts import (
        default_historical_station_id,
    )

    stations = [
        {"station_id": "5024", "station_name": "Alipur"},
        {"station_id": "119", "station_name": "Sirifort"},
    ]
    assert default_historical_station_id(
        stations,
        {"eligible_station_ids": ["119"]},
    ) == "119"
    assert [station["station_id"] for station in stations] == ["5024", "119"]


def test_historical_default_is_none_when_no_station_is_eligible():
    from src.dashboard.pages.historical_forecasts import (
        default_historical_station_id,
    )

    stations = [{"station_id": "5024"}, {"station_id": "119"}]
    assert default_historical_station_id(
        stations,
        {"eligible_station_ids": []},
    ) is None


def test_scenario_only_submits_measurements_changed_from_source_example():
    from src.dashboard.pages.manual_prediction import (
        changed_scenario_modifications,
    )

    assert changed_scenario_modifications(
        {
            "PM2.5 (µg/m³)": 50.0,
            "PM10 (µg/m³)": 190.0,
            "AT (°C)": 32.3,
        },
        {
            "PM2.5 (µg/m³)": 87.1,
            "PM10 (µg/m³)": 190.0,
            "AT (°C)": 32.3,
        },
    ) == {"PM2.5 (µg/m³)": 50.0}
