"""Tests for calendar-safe, leakage-free forecasting features."""

from __future__ import annotations

import pandas as pd
import pytest

from src.features.build_features import build_features, get_feature_names


def _daily_frame(
    station_id: str,
    dates: list[str],
    values: list[float | None],
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "station_id": station_id,
            "station_name": f"Station_{station_id}",
            "agency": "CPCB",
            "date": pd.to_datetime(dates),
            "aqi": values,
        }
    )


def _hourly_frame(
    station_id: str,
    timestamps: list[str],
    pm25: list[float],
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "station_id": station_id,
            "timestamp": pd.to_datetime(timestamps),
            "PM2.5 (µg/m³)": pm25,
        }
    )
    return frame


def test_station_features_are_independent() -> None:
    dates = pd.date_range("2024-01-01", periods=3, freq="D").strftime("%Y-%m-%d")
    daily = pd.concat(
        [
            _daily_frame("1", dates, [10, 20, 30]),
            _daily_frame("2", dates, [100, 200, 300]),
        ],
        ignore_index=True,
    )
    hourly = pd.DataFrame(
        {
            "station_id": ["1", "2"],
            "timestamp": pd.to_datetime(["2024-01-02 23:00", "2024-01-02 23:00"]),
            "PM2.5 (µg/m³)": [11, 101],
        }
    )

    result = build_features(daily, hourly).set_index(["station_id", "date"])

    assert result.loc[("1", pd.Timestamp("2024-01-03", tz="Asia/Kolkata")), "aqi_lag_1d"] == 20
    assert result.loc[("2", pd.Timestamp("2024-01-03", tz="Asia/Kolkata")), "aqi_lag_1d"] == 200
    assert result.loc[
        ("1", pd.Timestamp("2024-01-02", tz="Asia/Kolkata")),
        "pm25_mean_origin_day",
    ] == 11
    assert result.loc[
        ("2", pd.Timestamp("2024-01-02", tz="Asia/Kolkata")),
        "pm25_mean_origin_day",
    ] == 101


def test_current_day_aqi_is_predictor_distinct_from_next_day_target() -> None:
    daily = _daily_frame("1", ["2024-01-01", "2024-01-02"], [10, 20])
    result = build_features(daily, pd.DataFrame(columns=["station_id", "timestamp"]))

    row = result.loc[result["date"] == pd.Timestamp("2024-01-01", tz="Asia/Kolkata")].iloc[0]
    assert row["aqi_current_day"] == 10
    assert row["aqi_next_day"] == 20
    assert "aqi_current_day" in get_feature_names()
    assert "aqi_next_day" not in get_feature_names()


def test_exact_one_day_and_seven_day_aqi_lags() -> None:
    dates = pd.date_range("2024-01-01", periods=9, freq="D").strftime("%Y-%m-%d")
    daily = _daily_frame("1", list(dates), list(range(10, 100, 10)))
    result = build_features(daily, pd.DataFrame(columns=["station_id", "timestamp"]))

    row = result.loc[result["date"] == pd.Timestamp("2024-01-09", tz="Asia/Kolkata")].iloc[0]
    assert row["aqi_lag_1d"] == 80
    assert row["aqi_lag_7d"] == 20


def test_rolling_means_use_previous_calendar_days_only() -> None:
    dates = pd.date_range("2024-01-01", periods=8, freq="D").strftime("%Y-%m-%d")
    daily = _daily_frame("1", list(dates), list(range(1, 9)))
    result = build_features(daily, pd.DataFrame(columns=["station_id", "timestamp"]))

    row = result.loc[result["date"] == pd.Timestamp("2024-01-08", tz="Asia/Kolkata")].iloc[0]
    assert row["aqi_rolling_mean_3d"] == pytest.approx((5 + 6 + 7) / 3)
    assert row["aqi_rolling_mean_7d"] == pytest.approx(4)


def test_missing_calendar_dates_do_not_become_adjacent_lags_or_targets() -> None:
    daily = _daily_frame(
        "1",
        ["2024-01-01", "2024-01-03", "2024-01-04"],
        [10, 30, 40],
    )
    result = build_features(daily, pd.DataFrame(columns=["station_id", "timestamp"]))

    jan_1 = result.loc[result["date"] == pd.Timestamp("2024-01-01", tz="Asia/Kolkata")].iloc[0]
    jan_3 = result.loc[result["date"] == pd.Timestamp("2024-01-03", tz="Asia/Kolkata")].iloc[0]
    assert pd.isna(jan_1["aqi_next_day"])
    assert pd.isna(jan_3["aqi_lag_1d"])
    assert jan_3["aqi_next_day"] == 40


def test_missing_target_is_marked_without_dropping_row_or_features() -> None:
    daily = _daily_frame(
        "1",
        ["2024-01-01", "2024-01-02", "2024-01-03"],
        [10, 20, None],
    )
    hourly = _hourly_frame("1", ["2024-01-02 12:00"], [15])
    result = build_features(daily, hourly)

    row = result.loc[result["date"] == pd.Timestamp("2024-01-02", tz="Asia/Kolkata")].iloc[0]
    assert len(result) == 3
    assert row["target_status"] == "missing_next_day_target"
    assert pd.isna(row["aqi_next_day"])
    assert row["aqi_current_day"] == 20
    assert row["aqi_lag_1d"] == 10
    assert row["pm25_mean_origin_day"] == 15


def test_pollutant_features_exclude_after_cutoff_and_target_day_measurements() -> None:
    daily = _daily_frame(
        "1",
        ["2024-01-01", "2024-01-02"],
        [10, 20],
    )
    hourly = _hourly_frame(
        "1",
        [
            "2024-01-01 22:00",
            "2024-01-01 23:00",
            "2024-01-01 23:30",
            "2024-01-02 10:00",
        ],
        [10, 20, 1000, 5000],
    )
    hourly["AT (°C)"] = [5, 15, 1000, 5000]
    result = build_features(daily, hourly)

    row = result.loc[result["date"] == pd.Timestamp("2024-01-01", tz="Asia/Kolkata")].iloc[0]
    assert row["pm25_mean_origin_day"] == pytest.approx(15)
    assert row["temperature_mean_origin_day"] == pytest.approx(10)
    feature_names = get_feature_names()
    assert "pm25_mean_origin_day" in feature_names
    assert "temperature_mean_origin_day" in feature_names
    assert all(
        name.endswith("_mean_origin_day")
        for name in feature_names
        if name.startswith(
            (
                "pm25_",
                "pm10_",
                "no2_",
                "so2_",
                "co_",
                "ozone_",
                "nh3_",
                "temperature_",
                "humidity_",
                "wind_speed_",
            )
        )
    )
    assert row["aqi_next_day"] == 20
