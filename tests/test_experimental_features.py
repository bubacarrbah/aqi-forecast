"""Tests for experimental time-aware AQI feature construction and evaluation."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from src.features.build_features import get_feature_names
from src.features.experimental_features import (
    EXPERIMENTAL_FEATURE_NAMES,
    POLLUTANT_HOURLY_SOURCE_COLUMNS,
    POLLUTANT_TREND_FEATURES,
    POLLUTANT_VARIABILITY_FEATURES,
    aggregate_hourly_variability,
    build_experimental_dataset,
    build_experimental_features,
    evaluate_feature_sets,
)


def _baseline_frame(
    station_id: str,
    dates: list[str],
    aqi: list[float | None],
    *,
    targets: list[float | None] | None = None,
) -> pd.DataFrame:
    if targets is None:
        targets = [None if value is None else value + 1 for value in aqi]
    frame = pd.DataFrame(
        {
            "station_id": station_id,
            "station_name": f"Station_{station_id}",
            "agency": "CPCB",
            "date": pd.to_datetime(dates),
            "aqi_next_day": targets,
        }
    )
    for index, feature in enumerate(get_feature_names()):
        frame[feature] = [float(index + row + 1) for row in range(len(dates))]
    frame["aqi_current_day"] = aqi

    date_values = pd.to_datetime(dates)
    aqi_by_date = dict(zip(date_values, aqi, strict=True))
    for row_index, date in enumerate(date_values):
        previous = date - pd.Timedelta(days=1)
        frame.loc[row_index, "aqi_lag_1d"] = aqi_by_date.get(previous, np.nan)
        preceding = [
            aqi_by_date.get(date - pd.Timedelta(days=offset), np.nan)
            for offset in (1, 2, 3)
        ]
        available = [value for value in preceding if pd.notna(value)]
        frame.loc[row_index, "aqi_rolling_mean_3d"] = (
            float(np.mean(available)) if available else np.nan
        )
    return frame


def _hourly_frame(
    station_id: str,
    timestamps: list[str],
    pm25: list[float | None],
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "station_id": station_id,
            "timestamp": pd.to_datetime(timestamps),
            "PM2.5 (µg/m³)": pm25,
        }
    )


def test_aqi_trends_use_current_and_prior_origin_values_only() -> None:
    dates = pd.date_range("2024-01-01", periods=5, freq="D").strftime("%Y-%m-%d")
    baseline = _baseline_frame("A", list(dates), [10, 20, 30, 40, 50])
    hourly = _hourly_frame(
        "A",
        [f"{date} 22:00" for date in dates],
        [10, 20, 30, 40, 50],
    )

    result = build_experimental_features(baseline, hourly)
    row = result.loc[result["date"] == pd.Timestamp("2024-01-04", tz="Asia/Kolkata")].iloc[0]

    assert row["aqi_change_1d"] == pytest.approx(10)
    assert row["aqi_change_from_rolling_mean_3d"] == pytest.approx(20)
    assert row["aqi_relative_change_1d"] == pytest.approx(10 / 30)
    assert row["aqi_next_day"] == 41


def test_zero_or_missing_previous_aqi_makes_relative_change_missing() -> None:
    dates = ["2024-01-01", "2024-01-02", "2024-01-03"]
    baseline = _baseline_frame("A", dates, [0, 10, 20])
    baseline.loc[0, "aqi_current_day"] = 0.0
    baseline.loc[1, "aqi_lag_1d"] = 0.0
    baseline.loc[2, "aqi_lag_1d"] = np.nan
    hourly = _hourly_frame(
        "A",
        [f"{date} 22:00" for date in dates],
        [1, 2, 3],
    )

    result = build_experimental_features(baseline, hourly)

    assert pd.isna(result.loc[1, "aqi_relative_change_1d"])
    assert pd.isna(result.loc[2, "aqi_relative_change_1d"])


def test_pollutant_trends_match_exact_calendar_days_and_preceding_window() -> None:
    dates = ["2024-01-01", "2024-01-03", "2024-01-04"]
    baseline = _baseline_frame("A", dates, [10, 30, 40])
    hourly = _hourly_frame(
        "A",
        ["2024-01-01 20:00", "2024-01-03 20:00", "2024-01-04 20:00"],
        [10, 30, 40],
    )

    result = build_experimental_features(baseline, hourly)
    jan3 = result.loc[result["date"] == pd.Timestamp("2024-01-03", tz="Asia/Kolkata")].iloc[0]
    jan4 = result.loc[result["date"] == pd.Timestamp("2024-01-04", tz="Asia/Kolkata")].iloc[0]

    assert pd.isna(jan3["pm25_change_1d"])
    assert jan3["pm25_change_from_rolling_mean_3d"] == pytest.approx(20)
    assert jan4["pm25_change_1d"] == pytest.approx(10)
    assert jan4["pm25_change_from_rolling_mean_3d"] == pytest.approx(20)
    assert len(POLLUTANT_TREND_FEATURES) == 12


def test_trends_are_station_isolated() -> None:
    dates = ["2024-01-01", "2024-01-02"]
    baseline = pd.concat(
        [
            _baseline_frame("A", dates, [10, 20]),
            _baseline_frame("B", dates, [100, 200]),
        ],
        ignore_index=True,
    )
    hourly = pd.concat(
        [
            _hourly_frame("A", ["2024-01-01 20:00", "2024-01-02 20:00"], [10, 20]),
            _hourly_frame(
                "B", ["2024-01-01 20:00", "2024-01-02 20:00"], [100, 200]
            ),
        ],
        ignore_index=True,
    )

    result = build_experimental_features(baseline, hourly)
    jan2 = result.loc[
        result["date"] == pd.Timestamp("2024-01-02", tz="Asia/Kolkata")
    ].set_index("station_id")

    assert jan2.loc["A", "pm25_change_1d"] == pytest.approx(10)
    assert jan2.loc["B", "pm25_change_1d"] == pytest.approx(100)


def test_hourly_variability_obeys_23_00_cutoff_and_sample_std() -> None:
    hourly = _hourly_frame(
        "A",
        [
            "2024-01-01 22:00",
            "2024-01-01 23:00",
            "2024-01-01 23:01",
            "2024-01-02 00:00",
        ],
        [10, 20, 1000, 5000],
    )

    result = aggregate_hourly_variability(hourly)
    jan1 = result.loc[result["date"] == pd.Timestamp("2024-01-01", tz="Asia/Kolkata")].iloc[0]

    assert jan1["pm25_std_origin_day"] == pytest.approx(math.sqrt(50))
    assert result.loc[
        result["date"] == pd.Timestamp("2024-01-02", tz="Asia/Kolkata"),
        "pm25_std_origin_day",
    ].isna().all()
    assert set(result.attrs["source_columns_available"]) == {
        "PM2.5 (µg/m³)"
    }


def test_variability_missingness_is_preserved_and_requires_two_values() -> None:
    hourly = pd.DataFrame(
        {
            "station_id": ["A", "A", "A"],
            "timestamp": pd.to_datetime(
                ["2024-01-01 12:00", "2024-01-02 12:00", "2024-01-02 13:00"]
            ),
            "PM2.5 (µg/m³)": [5.0, np.nan, np.nan],
            "PM10 (µg/m³)": [1.0, 2.0, 4.0],
        }
    )

    result = aggregate_hourly_variability(hourly)
    jan1 = result.loc[result["date"] == pd.Timestamp("2024-01-01", tz="Asia/Kolkata")].iloc[0]
    jan2 = result.loc[result["date"] == pd.Timestamp("2024-01-02", tz="Asia/Kolkata")].iloc[0]

    assert pd.isna(jan1["pm25_std_origin_day"])
    assert pd.isna(jan2["pm25_std_origin_day"])
    assert pd.isna(jan1["pm10_std_origin_day"])
    assert jan2["pm10_std_origin_day"] == pytest.approx(math.sqrt(2))
    assert len(POLLUTANT_VARIABILITY_FEATURES) == 6
    assert POLLUTANT_HOURLY_SOURCE_COLUMNS["pm25"] == "PM2.5 (µg/m³)"


def test_target_day_hourly_values_cannot_change_origin_day_features() -> None:
    baseline = _baseline_frame(
        "A",
        ["2024-01-01", "2024-01-02"],
        [10, 20],
        targets=[20, 21],
    )
    early_hours = _hourly_frame(
        "A",
        ["2024-01-01 22:00", "2024-01-02 12:00"],
        [10, 20],
    )
    altered_target_day = _hourly_frame(
        "A",
        ["2024-01-01 22:00", "2024-01-02 12:00"],
        [10, 99999],
    )

    original = build_experimental_features(baseline, early_hours)
    altered = build_experimental_features(baseline, altered_target_day)
    day_one_columns = list(EXPERIMENTAL_FEATURE_NAMES)

    pd.testing.assert_series_equal(
        original.loc[0, day_one_columns],
        altered.loc[0, day_one_columns],
        check_names=False,
    )


def test_experimental_dataset_and_feature_audit_are_written_separately(
    tmp_path,
) -> None:
    dates = [
        "2018-01-01",
        "2018-01-02",
        "2024-01-01",
        "2024-01-02",
    ]
    baseline = _baseline_frame("A", dates, [10, 20, 30, 40])
    baseline_path = tmp_path / "baseline.parquet"
    hourly_path = tmp_path / "hourly.parquet"
    output_path = tmp_path / "experimental.parquet"
    audit_path = tmp_path / "audit.json"
    baseline.to_parquet(baseline_path, index=False)
    hourly = _hourly_frame(
        "A",
        [
            "2018-01-01 10:00",
            "2018-01-01 11:00",
            "2018-01-02 10:00",
            "2018-01-02 11:00",
            "2024-01-01 10:00",
            "2024-01-01 11:00",
            "2024-01-02 10:00",
            "2024-01-02 11:00",
        ],
        [1, 3, 2, 4, 3, 5, 4, 6],
    )
    hourly.to_parquet(hourly_path, index=False)

    report = build_experimental_dataset(
        baseline_path,
        hourly_path,
        output_path,
        audit_path,
        batch_size=2,
    )
    experimental = pd.read_parquet(output_path)
    saved_audit = json.loads(audit_path.read_text(encoding="utf-8"))

    assert output_path.is_file()
    assert audit_path.is_file()
    assert len(experimental) == len(baseline)
    assert all(feature in experimental.columns for feature in EXPERIMENTAL_FEATURE_NAMES)
    assert report == saved_audit
    assert report["temporal_availability"]["D_plus_1_pollutant_measurements_used"] is False
    assert report["development_data_policy"]["test_2025_used_for_feature_selection"] is False
    assert "aqi_change_1d" in report["missingness_by_partition"]["training"]
    assert report["hourly_variability"]["minimum_valid_hourly_observations"] == 2


def test_validation_evaluation_compares_matching_baseline_and_experimental_cohorts(
    tmp_path,
) -> None:
    train_dates = pd.date_range("2018-01-01", periods=8, freq="D")
    validation_dates = pd.date_range("2024-01-01", periods=4, freq="D")
    dates = [*train_dates.strftime("%Y-%m-%d"), *validation_dates.strftime("%Y-%m-%d")]
    aqi = [20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75]
    baseline = _baseline_frame(
        "A",
        dates,
        aqi,
        targets=[value + 1 for value in aqi],
    )
    hourly_rows = []
    for day_index, date in enumerate(dates):
        for hour, adjustment in ((10, 0), (22, 2)):
            hourly_rows.append(
                {
                    "station_id": "A",
                    "timestamp": pd.Timestamp(date) + pd.Timedelta(
                        hours=hour
                    ),
                    "PM2.5 (µg/m³)": day_index * 3 + adjustment,
                }
            )
    hourly = pd.DataFrame(hourly_rows)
    baseline.loc[10, "aqi_current_day"] = np.nan
    experimental = build_experimental_features(baseline, hourly)
    report_path = tmp_path / "evaluation.json"

    report = evaluate_feature_sets(
        baseline,
        experimental,
        results_path=report_path,
    )

    assert report_path.is_file()
    assert report["test_2025_used_for_feature_selection_or_evaluation"] is False
    assert report["forward_2026_used_for_feature_selection_or_evaluation"] is False
    assert report["hyperparameters_changed"] is False
    assert report["validation_cohorts"]["full_valid_target"]["evaluated_rows"] == 4
    assert report["validation_cohorts"][
        "persistence_comparison_identical"
    ]["evaluated_rows"] == 3
    for model_name in ("linear_regression", "random_forest"):
        model_results = report["models"][model_name]["validation"]
        assert model_results["baseline"]["full_valid_target_cohort"][
            "evaluated_rows"
        ] == 4
        assert model_results["experimental"]["full_valid_target_cohort"][
            "evaluated_rows"
        ] == 4
        assert model_results["experimental"][
            "persistence_comparison_identical_cohort"
        ]["evaluated_rows"] == 3
        assert len(
            report["experimental_feature_importance"][model_name]["experimental"]
        ) == len(EXPERIMENTAL_FEATURE_NAMES)

