"""Tests for target-independent live feature preparation."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from src.features.aqi import POLLUTANTS, calculate_daily_station_aqi
from src.features.build_features import build_features
from src.features.build_live_features import (
    EligibilityPolicy,
    build_live_features,
)
from src.features.experimental_features import build_experimental_features
from src.models.candidate_03 import (
    CANDIDATE_ID,
    ESTIMATOR_CONFIGURATION,
    FEATURE_NAMES,
    MODEL_NAME,
    MODEL_VERSION,
    TARGET_COLUMN,
)
from src.models.candidate_03_inference import (
    Candidate03Predictor,
    PREDICTION_COLUMN,
)


IST = "Asia/Kolkata"
FORECAST_DATE = pd.Timestamp("2024-01-10", tz=IST)
POLLUTANT_COLUMNS = {
    name: str(definition["column"]) for name, definition in POLLUTANTS.items()
}
WEATHER_COLUMNS = ("AT (°C)", "RH (%)", "WS (m/s)")


def _hourly(
    *,
    station_id: str = "station-1",
    start: str = "2024-01-02 00:00",
    end: str = "2024-01-10 23:00",
    pm25_offset: float = 0.0,
    timezone: str | None = None,
) -> pd.DataFrame:
    timestamps = pd.date_range(start, end, freq="h", tz=IST)
    if timezone == "UTC":
        timestamps = timestamps.tz_convert("UTC")
    frame = pd.DataFrame(
        {
            "station_id": station_id,
            "station_name": f"Station {station_id}",
            "agency": "CPCB",
            "timestamp": timestamps,
            POLLUTANT_COLUMNS["PM2.5"]: [
                20.0 + pm25_offset + timestamp.day for timestamp in timestamps
            ],
            POLLUTANT_COLUMNS["PM10"]: 60.0 + pm25_offset,
            POLLUTANT_COLUMNS["NO2"]: 30.0,
            POLLUTANT_COLUMNS["SO2"]: 20.0,
            POLLUTANT_COLUMNS["CO"]: 0.5,
            POLLUTANT_COLUMNS["O3"]: 30.0,
            POLLUTANT_COLUMNS["NH3"]: 15.0,
            "AT (°C)": 25.0 + pm25_offset,
            "RH (%)": 50.0,
            "WS (m/s)": 2.0,
        }
    )
    return frame


def _split_inputs(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    local = frame.copy()
    parsed = pd.to_datetime(local["timestamp"], utc=True).dt.tz_convert(IST)
    local_day = parsed.dt.normalize()
    origin = local.loc[local_day < FORECAST_DATE].copy()
    latest = local.loc[local_day == FORECAST_DATE].copy()
    return origin, latest


def _policy(
    *,
    max_age: timedelta = timedelta(hours=2),
    minimum_hours: int = 20,
    require_aqi: bool = True,
    minimum_history_days: int = 5,
    max_warmup_gap: timedelta = timedelta(hours=2),
) -> EligibilityPolicy:
    return EligibilityPolicy(
        max_latest_observation_age=max_age,
        minimum_current_day_hourly_observations=minimum_hours,
        require_valid_current_day_aqi=require_aqi,
        minimum_historical_context_days=minimum_history_days,
        max_cpcb_warmup_observation_gap=max_warmup_gap,
    )


def _build(
    frame: pd.DataFrame,
    *,
    policy: EligibilityPolicy | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    history, latest = _split_inputs(frame)
    return build_live_features(
        history,
        latest,
        FORECAST_DATE,
        policy or _policy(),
    )


def test_live_matrix_has_exact_candidate_order_and_no_target() -> None:
    features, report = _build(_hourly())

    assert len(features) == 1
    assert list(features.columns) == ["station_id", "date", *FEATURE_NAMES]
    assert features.iloc[0]["station_id"] == "station-1"
    assert features.iloc[0]["date"] == FORECAST_DATE
    assert TARGET_COLUMN not in features.columns
    assert report.iloc[0]["eligible"]


def test_future_and_post_cutoff_observations_cannot_change_features() -> None:
    frame = _hourly()
    history, latest = _split_inputs(frame)
    future = _hourly(start="2024-01-10 23:30", end="2024-01-11 01:00")
    future["PM2.5 (µg/m³)"] = 100_000.0
    future["station_name"] = "future"
    observed_features, report = build_live_features(
        history,
        pd.concat([latest, future], ignore_index=True),
        FORECAST_DATE,
        _policy(),
    )
    expected_features, _ = _build(frame)

    pd.testing.assert_frame_equal(observed_features, expected_features)
    assert report.iloc[0]["rows_excluded_after_forecast_cutoff"] == len(future)
    assert len(latest) == 24


def test_timezone_aware_utc_observations_are_converted_to_ist() -> None:
    naive_ist = _hourly()
    utc = naive_ist.copy()
    utc["timestamp"] = pd.to_datetime(utc["timestamp"], utc=True).dt.tz_convert("UTC")

    expected, _ = _build(naive_ist)
    actual, _ = _build(utc)

    pd.testing.assert_frame_equal(actual, expected)


def test_exact_aqi_lags_and_rolling_windows_survive_missing_calendar_date() -> None:
    frame = _hourly()
    frame = frame.loc[
        pd.to_datetime(frame["timestamp"], utc=True).dt.tz_convert(IST).dt.date
        != pd.Timestamp("2024-01-08").date()
    ]
    features, report = _build(frame)

    assert report.iloc[0]["eligible"]
    row = features.iloc[0]
    assert pd.isna(row["aqi_lag_2d"])
    daily = calculate_daily_station_aqi(frame)
    by_date = daily.set_index("date")["aqi"]
    assert row["aqi_lag_1d"] == pytest.approx(
        by_date.loc[pd.Timestamp("2024-01-09", tz=IST)]
    )
    expected_rolling = by_date.reindex(
        pd.date_range("2024-01-07", "2024-01-09", freq="D", tz=IST)
    ).mean()
    assert row["aqi_rolling_mean_3d"] == pytest.approx(expected_rolling)
    assert "2024-01-08" in report.iloc[0]["historical_context_missing_dates"]


def test_origin_day_pollutant_aggregates_changes_and_variability_are_aligned() -> None:
    features, _ = _build(_hourly())
    row = features.iloc[0]
    assert row["pm25_mean_origin_day"] == pytest.approx(30.0)
    assert row["pm25_change_1d"] == pytest.approx(1.0)
    assert row["pm25_std_origin_day"] == pytest.approx(0.0)


def test_stations_are_processed_independently() -> None:
    first = _hourly(station_id="A", pm25_offset=0)
    second = _hourly(station_id="B", pm25_offset=100)
    features, report = _build(pd.concat([first, second], ignore_index=True))

    assert set(features["station_id"]) == {"A", "B"}
    assert len(report) == 2
    rows = features.set_index("station_id")
    assert rows.loc["B", "pm25_mean_origin_day"] - rows.loc[
        "A", "pm25_mean_origin_day"
    ] == pytest.approx(100.0)
    assert rows.loc["B", "aqi_current_day"] > rows.loc["A", "aqi_current_day"]


def test_freshness_and_incomplete_day_failures_are_reported_separately() -> None:
    frame = _hourly()
    current_day = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_convert(IST).dt.date
    frame = frame.loc[
        (current_day != FORECAST_DATE.date())
        | pd.to_datetime(frame["timestamp"], utc=True)
        .dt.tz_convert(IST)
        .dt.hour.isin([0, 1, 22])
    ]
    features, report = _build(
        frame,
        policy=_policy(
            max_age=timedelta(minutes=30),
            minimum_hours=20,
            require_aqi=False,
        ),
    )

    assert features.empty
    reasons = report.iloc[0]["eligibility_reasons"]
    assert "latest_observation_stale" in reasons
    assert "insufficient_current_day_hourly_coverage" in reasons
    assert report.iloc[0]["current_day_hourly_bins"] == 3


def test_missing_cpcb_warmup_is_an_explicit_ineligibility_reason() -> None:
    frame = _hourly(start="2024-01-03 08:00")
    _, report = _build(
        frame,
        policy=_policy(minimum_history_days=0),
    )

    assert not report.iloc[0]["eligible"]
    assert "insufficient_cpcb_warmup_coverage" in report.iloc[0][
        "eligibility_reasons"
    ]
    assert report.iloc[0]["cpcb_warmup_max_observation_gap_minutes"] == 540.0


def _offline_features(frame: pd.DataFrame) -> pd.DataFrame:
    daily = calculate_daily_station_aqi(frame)
    baseline = build_features(
        daily[["station_id", "station_name", "agency", "date", "aqi"]],
        frame,
    )
    return build_experimental_features(baseline, frame)


def test_old_observation_cannot_hide_truncated_january_10_warmup() -> None:
    complete = _hourly()
    timestamps = pd.to_datetime(complete["timestamp"])
    d_minus_seven = timestamps.dt.date == pd.Timestamp("2024-01-03").date()
    early_hours = timestamps.dt.hour < 8
    complete.loc[
        d_minus_seven & early_hours, POLLUTANT_COLUMNS["PM2.5"]
    ] = 0.0
    complete.loc[
        d_minus_seven & ~early_hours, POLLUTANT_COLUMNS["PM2.5"]
    ] = 100.0
    old_observation = _hourly(
        start="2024-01-01 23:00",
        end="2024-01-01 23:00",
    )
    truncated = pd.concat([old_observation, complete], ignore_index=True)
    truncated_timestamps = pd.to_datetime(truncated["timestamp"])
    warmup_gap = (
        (
            truncated_timestamps
            >= pd.Timestamp("2024-01-02 00:00", tz=IST)
        )
        & (truncated_timestamps < pd.Timestamp("2024-01-03 08:00", tz=IST))
    )
    truncated = truncated.loc[~warmup_gap].copy()

    full_offline = _offline_features(
        pd.concat([old_observation, complete], ignore_index=True)
    )
    truncated_offline = _offline_features(truncated)
    full_row = full_offline.loc[
        full_offline["date"] == FORECAST_DATE
    ].iloc[0]
    truncated_row = truncated_offline.loc[
        truncated_offline["date"] == FORECAST_DATE
    ].iloc[0]
    assert full_row["aqi_lag_7d"] != truncated_row["aqi_lag_7d"]
    assert (
        full_row["aqi_rolling_mean_7d"]
        != truncated_row["aqi_rolling_mean_7d"]
    )

    features, report = _build(
        truncated,
        policy=_policy(minimum_history_days=0),
    )

    assert features.empty
    assert not report.iloc[0]["cpcb_warmup_available"]
    assert "insufficient_cpcb_warmup_coverage" in report.iloc[0][
        "eligibility_reasons"
    ]
    assert report.iloc[0]["cpcb_warmup_max_observation_gap_minutes"] > 120


def test_complete_warmup_preserves_exact_offline_feature_parity() -> None:
    frame = _hourly()
    features, report = _build(frame)
    offline = _offline_features(frame)
    expected = offline.loc[
        offline["date"] == FORECAST_DATE, list(FEATURE_NAMES)
    ].to_numpy(dtype="float64")
    actual = features.loc[:, list(FEATURE_NAMES)].to_numpy(dtype="float64")

    assert report.iloc[0]["cpcb_warmup_available"]
    assert report.iloc[0]["cpcb_warmup_max_observation_gap_minutes"] <= 120
    assert actual.shape == expected.shape == (1, len(FEATURE_NAMES))
    np.testing.assert_array_equal(
        np.isclose(actual, expected, rtol=0, atol=0, equal_nan=True),
        np.ones(expected.shape, dtype=bool),
    )


def test_invalid_current_aqi_can_be_retained_as_nan_when_policy_allows_it() -> None:
    frame = _hourly()
    frame[POLLUTANT_COLUMNS["PM2.5"]] = np.nan
    frame[POLLUTANT_COLUMNS["PM10"]] = np.nan
    features, report = _build(
        frame,
        policy=_policy(require_aqi=False),
    )

    assert report.iloc[0]["eligible"]
    assert pd.isna(features.iloc[0]["aqi_current_day"])
    assert pd.isna(features.iloc[0]["pm25_mean_origin_day"])

    required_features, required_report = _build(
        frame,
        policy=_policy(require_aqi=True),
    )
    assert required_features.empty
    assert "invalid_current_day_aqi" in required_report.iloc[0][
        "eligibility_reasons"
    ]


def test_insufficient_historical_context_has_its_own_reason() -> None:
    frame = _hourly()
    frame = frame.loc[
        pd.to_datetime(frame["timestamp"], utc=True).dt.tz_convert(IST).dt.date
        != pd.Timestamp("2024-01-08").date()
    ]
    features, report = _build(
        frame,
        policy=_policy(minimum_history_days=7),
    )

    assert features.empty
    assert "insufficient_historical_context" in report.iloc[0][
        "eligibility_reasons"
    ]


def test_empty_latest_input_reports_station_as_ineligible() -> None:
    history, latest = _split_inputs(_hourly())
    features, report = build_live_features(
        history,
        latest.iloc[0:0].drop(columns=list(latest.columns)),
        FORECAST_DATE,
        _policy(),
    )

    assert features.empty
    reasons = report.iloc[0]["eligibility_reasons"]
    assert "no_current_day_observations" in reasons
    assert "latest_observation_stale" in reasons


def test_report_names_missing_predictors_without_imputing_them() -> None:
    frame = _hourly()
    local_dates = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_convert(IST)
    origin_rows = local_dates.dt.normalize() == FORECAST_DATE
    frame.loc[origin_rows, ["AT (°C)", "WS (m/s)"]] = np.nan

    features, report = _build(frame)

    missing = report.iloc[0]["missing_predictors"]
    assert report.iloc[0]["eligible"]
    assert missing == [
        "temperature_mean_origin_day",
        "wind_speed_mean_origin_day",
    ]
    assert report.iloc[0]["missing_predictor_count"] == 2
    assert features.iloc[0]["temperature_mean_origin_day"] != features.iloc[0][
        "temperature_mean_origin_day"
    ]
    assert features.iloc[0]["wind_speed_mean_origin_day"] != features.iloc[0][
        "wind_speed_mean_origin_day"
    ]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda historical, latest: (
                historical,
                pd.concat([latest, latest.iloc[[0]]], ignore_index=True),
            ),
            "duplicate station/timestamp",
        ),
        (
            lambda historical, latest: (
                historical.assign(station_id=" "),
                latest,
            ),
            "invalid station_id",
        ),
    ],
)
def test_duplicate_keys_and_invalid_station_ids_are_rejected(mutate, message) -> None:
    historical, latest = _split_inputs(_hourly())
    historical, latest = mutate(historical, latest)

    with pytest.raises(ValueError, match=message):
        build_live_features(historical, latest, FORECAST_DATE, _policy())


class _ConstantModel:
    def predict(self, values: np.ndarray) -> np.ndarray:
        return np.full(len(values), 123.0)


def test_candidate_predictor_accepts_live_features_without_target() -> None:
    features, _ = _build(_hourly())
    manifest = {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "candidate_id": CANDIDATE_ID,
        "target_column": TARGET_COLUMN,
        "ordered_feature_names": list(FEATURE_NAMES),
        "estimator_configuration": dict(ESTIMATOR_CONFIGURATION),
        "artifact": {
            "file": "candidate_03.json",
            "serialization_format": "xgboost-json",
            "sha256": "0" * 64,
        },
    }

    predictions = Candidate03Predictor(_ConstantModel(), manifest).predict(features)

    assert predictions["station_id"].tolist() == ["station-1"]
    assert predictions["date"].tolist() == [FORECAST_DATE]
    assert predictions[PREDICTION_COLUMN].tolist() == [123.0]
