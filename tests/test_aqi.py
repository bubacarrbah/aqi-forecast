"""Tests for CPCB AQI breakpoints, completeness, and daily station outputs."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.features.aqi import (
    calculate_daily_station_aqi,
    calculate_hourly_aqi,
    calculate_sub_index,
)


@pytest.mark.parametrize(
    ("pollutant", "concentration", "expected"),
    [
        ("PM2.5", 30, 50),
        ("PM2.5", 60, 100),
        ("PM10", 250, 200),
        ("NO2", 180, 200),
        ("SO2", 800, 300),
        ("CO", 2, 100),
        ("O3", 168, 200),
        ("NH3", 1800, 400),
    ],
)
def test_known_breakpoint_values(
    pollutant: str, concentration: float, expected: float
) -> None:
    assert calculate_sub_index(pollutant, concentration) == pytest.approx(expected)


def test_interpolates_between_breakpoints() -> None:
    assert calculate_sub_index("PM2.5", 45) == pytest.approx(75)
    assert calculate_sub_index("NO2", 130) == pytest.approx(150)


@pytest.mark.parametrize(
    ("pollutant", "concentration"),
    [
        ("PM2.5", 250.1),
        ("PM10", 430.1),
        ("NO2", 400.1),
        ("SO2", 1600.1),
        ("CO", 34.1),
        ("O3", 748.1),
        ("NH3", 1800.1),
    ],
)
def test_concentrations_above_last_breakpoint_cap_at_500(
    pollutant: str, concentration: float
) -> None:
    assert calculate_sub_index(pollutant, concentration) == 500


@pytest.mark.parametrize("value", [None, np.nan, "not-a-number", -0.01, math.inf])
def test_missing_negative_or_invalid_concentrations_return_nan(value: object) -> None:
    assert math.isnan(calculate_sub_index("PM2.5", value))


def test_unknown_pollutants_are_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported"):
        calculate_sub_index("NO", 10)


def _hourly_frame(
    station_id: str,
    start: str,
    periods: int,
    *,
    pm25: float = 30,
    pm10: float = 50,
    no2: float = 40,
    so2: float = 40,
    co: float = 1,
    ozone: float = 50,
    nh3: float = 200,
) -> pd.DataFrame:
    """Create a small station-specific hourly test frame."""
    timestamps = pd.date_range(start, periods=periods, freq="h")
    data: dict[str, object] = {
        "station_id": station_id,
        "station_name": f"Station_{station_id}",
        "agency": "CPCB",
        "timestamp": timestamps,
    }
    values = {
        "PM2.5 (µg/m³)": pm25,
        "PM10 (µg/m³)": pm10,
        "NO2 (µg/m³)": no2,
        "SO2 (µg/m³)": so2,
        "CO (mg/m³)": co,
        "Ozone (µg/m³)": ozone,
        "NH3 (µg/m³)": nh3,
    }
    data.update({column: value for column, value in values.items()})
    return pd.DataFrame(data)


def test_minimum_16_observations_required_in_trailing_24_hours() -> None:
    fifteen_rows = _hourly_frame("1", "2024-01-01 00:00", 15)
    sixteen_rows = _hourly_frame("1", "2024-01-01 00:00", 16)

    fifteen_result = calculate_hourly_aqi(fifteen_rows)
    sixteen_result = calculate_hourly_aqi(sixteen_rows)

    assert fifteen_result.iloc[-1]["pm25_sub_index"] != fifteen_result.iloc[-1]["pm25_sub_index"]
    assert sixteen_result.iloc[-1]["pm25_sub_index"] == pytest.approx(50)
    assert sixteen_result.iloc[-1]["co_sub_index"] == pytest.approx(50)


def test_8_hour_pollutants_use_available_values_with_16_hour_gate() -> None:
    frame = _hourly_frame("1", "2024-01-01 00:00", 32)
    frame.loc[20, "Ozone (µg/m³)"] = np.nan

    result = calculate_hourly_aqi(frame)

    assert result.loc[20, "ozone_sub_index"] == pytest.approx(50)
    assert result.loc[27, "ozone_sub_index"] == pytest.approx(50)
    assert result.loc[28, "ozone_sub_index"] == pytest.approx(50)


def test_overall_aqi_requires_three_valid_subindices() -> None:
    frame = _hourly_frame("1", "2024-01-01 00:00", 24)
    frame[["PM10 (µg/m³)", "NO2 (µg/m³)", "SO2 (µg/m³)",
           "CO (mg/m³)", "Ozone (µg/m³)", "NH3 (µg/m³)"]] = np.nan

    result = calculate_hourly_aqi(frame)
    last = result.iloc[-1]

    assert last["valid_pollutant_count"] == 1
    assert pd.isna(last["aqi"])
    assert last["aqi_status"] == "insufficient_data"


def test_overall_aqi_requires_particulate_subindex() -> None:
    frame = _hourly_frame("1", "2024-01-01 00:00", 24)
    frame[["PM2.5 (µg/m³)", "PM10 (µg/m³)"]] = np.nan

    result = calculate_hourly_aqi(frame)
    last = result.iloc[-1]

    assert last["valid_pollutant_count"] >= 3
    assert pd.isna(last["aqi"])
    assert last["aqi_status"] == "insufficient_data"


def test_dominant_pollutant_is_highest_valid_subindex() -> None:
    frame = _hourly_frame(
        "1",
        "2024-01-01 00:00",
        24,
        pm25=120,
        pm10=50,
        no2=40,
        so2=40,
        co=1,
        ozone=50,
        nh3=200,
    )

    result = calculate_hourly_aqi(frame)

    assert result.iloc[-1]["dominant_pollutant"] == "PM2.5"
    assert result.iloc[-1]["aqi"] == pytest.approx(300)


def test_stations_are_rolled_independently() -> None:
    station_one = _hourly_frame("1", "2024-01-01 00:00", 24, pm25=30)
    station_two = _hourly_frame("2", "2024-01-01 00:00", 24, pm25=90)

    result = calculate_hourly_aqi(
        pd.concat([station_one, station_two], ignore_index=True)
    )

    last = result.groupby("station_id", sort=True).tail(1).set_index("station_id")
    assert last.loc["1", "pm25_sub_index"] == pytest.approx(50)
    assert last.loc["2", "pm25_sub_index"] == pytest.approx(200)


def test_future_values_do_not_change_prior_timestamp_aqi() -> None:
    original = _hourly_frame("1", "2024-01-01 00:00", 30, pm25=30)
    changed_future = original.copy()
    changed_future.loc[24:, "PM2.5 (µg/m³)"] = 250

    original_result = calculate_hourly_aqi(original)
    changed_result = calculate_hourly_aqi(changed_future)

    pd.testing.assert_series_equal(
        original_result.loc[:23, "pm25_sub_index"],
        changed_result.loc[:23, "pm25_sub_index"],
    )
    changed_value = float(changed_result.loc[24, "pm25_sub_index"])
    original_value = float(original_result.loc[24, "pm25_sub_index"])
    assert changed_value > original_value


def test_daily_output_uses_last_available_hour_at_23_ist_cutoff() -> None:
    frame = _hourly_frame("1", "2024-01-01 00:00", 30)
    station_two = _hourly_frame("2", "2024-01-01 00:00", 30, pm25=90)
    after_cutoff = pd.concat([frame.iloc[[23]], station_two.iloc[[23]]]).copy()
    after_cutoff["timestamp"] = after_cutoff["timestamp"] + pd.Timedelta(minutes=30)
    frame = pd.concat([frame, station_two, after_cutoff], ignore_index=True)

    daily = calculate_daily_station_aqi(frame)

    assert len(daily) == 4
    assert daily.groupby("station_id").size().to_dict() == {"1": 2, "2": 2}
    first_day = daily.loc[
        (daily["station_id"] == "1")
        & (daily["date"].dt.date == pd.Timestamp("2024-01-01").date()),
        "calculation_timestamp",
    ].item()
    assert first_day == pd.Timestamp("2024-01-01 23:00", tz="Asia/Kolkata")
    assert first_day.hour == 23
    assert set(daily["aqi_status"]) == {"valid"}
    assert set(daily["valid_pollutant_count"]) == {7}


def test_daily_cutoff_converts_aware_timestamps_to_ist() -> None:
    frame = _hourly_frame("1", "2024-01-01 00:00", 24)
    frame["timestamp"] = (
        frame["timestamp"]
        .dt.tz_localize("Asia/Kolkata")
        .dt.tz_convert("UTC")
    )

    daily = calculate_daily_station_aqi(frame)

    assert daily.iloc[0]["calculation_timestamp"] == pd.Timestamp(
        "2024-01-01 23:00", tz="Asia/Kolkata"
    )
