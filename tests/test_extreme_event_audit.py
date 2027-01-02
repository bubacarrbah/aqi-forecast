"""Tests for the read-only extreme AQI event audit."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.evaluation.extreme_event_audit import (
    AQI_CATEGORIES,
    MODEL_NAMES,
    build_prediction_cohort,
    build_repeated_extreme_error_tables,
    build_station_event_investigation,
    classify_aqi,
    _compare_source_measurements,
    generate_extreme_event_audit,
    identify_partition,
    normalize_predictions,
    partition_targets,
    select_extreme_observations,
    summarize_extreme_prediction_bias,
    summarize_aqi_distribution,
)
from src.features.aqi import (
    POLLUTANTS,
    SUB_INDEX_COLUMNS,
    calculate_hourly_aqi,
)
from src.features.build_features import get_feature_names


IST = "Asia/Kolkata"
POLLUTANT_COLUMNS = [str(definition["column"]) for definition in POLLUTANTS.values()]


def _hourly_event() -> pd.DataFrame:
    timestamps = pd.date_range(
        "2025-05-13 00:00",
        "2025-05-15 23:00",
        freq="h",
        tz=IST,
    )
    frame = pd.DataFrame(
        {
            "station_id": "5395",
            "station_name": "Lodhi_Road",
            "agency": "IITM",
            "timestamp": timestamps,
        }
    )
    for column in POLLUTANT_COLUMNS:
        frame[column] = 20.0
    frame["PM2.5 (µg/m³)"] = 60.0
    frame["PM10 (µg/m³)"] = 100.0
    frame["NO2 (µg/m³)"] = 50.0
    frame["SO2 (µg/m³)"] = 20.0
    frame["CO (mg/m³)"] = np.nan
    frame["Ozone (µg/m³)"] = np.nan
    frame["NH3 (µg/m³)"] = np.nan
    target_start = pd.Timestamp("2025-05-15 00:00", tz=IST)
    target_end = pd.Timestamp("2025-05-15 23:00", tz=IST)
    target_window = frame["timestamp"].between(
        target_start, target_end, inclusive="both"
    )
    frame.loc[target_window, "PM2.5 (µg/m³)"] = 400.0
    frame.loc[
        frame["timestamp"].isin(
            [
                pd.Timestamp("2025-05-15 04:00", tz=IST),
                pd.Timestamp("2025-05-15 05:00", tz=IST),
            ]
        ),
        "PM2.5 (µg/m³)",
    ] = np.nan
    target_day = frame["timestamp"].dt.date == pd.Timestamp("2025-05-15").date()
    pm10_rows = frame.index[target_day]
    frame.loc[pm10_rows[11:], "PM10 (µg/m³)"] = np.nan
    return frame


def _daily_from_hourly(hourly: pd.DataFrame) -> pd.DataFrame:
    calculated = calculate_hourly_aqi(hourly)
    calculated["date"] = calculated["timestamp"].dt.normalize()
    selected = calculated.sort_values("timestamp").groupby(
        ["station_id", "date"], sort=False, as_index=False
    ).tail(1)
    columns = [
        "date",
        "station_id",
        "station_name",
        "agency",
        "timestamp",
        *SUB_INDEX_COLUMNS.values(),
        "aqi",
        "dominant_pollutant",
        "valid_pollutant_count",
        "aqi_status",
    ]
    return selected[columns].rename(
        columns={"timestamp": "calculation_timestamp"}
    ).reset_index(drop=True)


def _dataset_from_hourly(hourly: pd.DataFrame) -> pd.DataFrame:
    daily = _daily_from_hourly(hourly)
    features = []
    for origin_date in (
        pd.Timestamp("2023-12-31", tz=IST),
        pd.Timestamp("2024-05-01", tz=IST),
        pd.Timestamp("2025-05-14", tz=IST),
    ):
        origin_daily = daily.loc[
            daily["date"].eq(origin_date)
        ]
        target_daily = daily.loc[
            daily["date"].eq(origin_date + pd.Timedelta(days=1))
        ]
        row = {
            "station_id": "5395",
            "station_name": "Lodhi_Road",
            "agency": "IITM",
            "date": origin_date,
            "aqi_next_day": (
                float(target_daily.iloc[0]["aqi"]) if not target_daily.empty else 100.0
            ),
        }
        row.update({name: 10.0 for name in get_feature_names()})
        row["aqi_current_day"] = (
            float(origin_daily.iloc[0]["aqi"]) if not origin_daily.empty else 50.0
        )
        if origin_date == pd.Timestamp("2025-05-14", tz=IST):
            origin_hours = hourly.loc[
                hourly["timestamp"].between(
                    origin_date,
                    origin_date + pd.Timedelta(hours=23),
                    inclusive="both",
                )
            ]
            for name, column in (
                ("pm25", "PM2.5 (µg/m³)"),
                ("pm10", "PM10 (µg/m³)"),
                ("no2", "NO2 (µg/m³)"),
                ("so2", "SO2 (µg/m³)"),
                ("co", "CO (mg/m³)"),
                ("ozone", "Ozone (µg/m³)"),
                ("nh3", "NH3 (µg/m³)"),
            ):
                values = pd.to_numeric(origin_hours[column], errors="coerce")
                feature = f"{name}_mean_origin_day"
                row[feature] = float(values.mean()) if values.notna().any() else np.nan
        features.append(row)
    return pd.DataFrame(features)


def _prediction_rows(
    model: str, origin_date: pd.Timestamp, actual: float, current: float, predicted: float
) -> pd.DataFrame:
    row = {
        "station_id": "5395",
        "date": origin_date,
        "aqi_current_day": current,
    }
    if model == "persistence":
        row["aqi_next_day"] = actual
        row["prediction"] = predicted
    else:
        row["actual_aqi"] = actual
        row["predicted_aqi"] = predicted
    return pd.DataFrame([row])


def _prediction_inputs(
    validation_actual: float,
    test_actual: float,
    validation_current: float,
    test_current: float,
) -> dict[str, dict[str, pd.DataFrame]]:
    validation_origin = pd.Timestamp("2024-05-01", tz=IST)
    test_origin = pd.Timestamp("2025-05-14", tz=IST)
    result: dict[str, dict[str, pd.DataFrame]] = {
        "validation": {},
        "test": {},
    }
    for model, prediction in zip(MODEL_NAMES, [110.0, 130.0, 140.0, 150.0]):
        result["validation"][model] = _prediction_rows(
            model, validation_origin, validation_actual, validation_current, prediction
        )
        result["test"][model] = _prediction_rows(
            model, test_origin, test_actual, test_current, prediction
        )
    return result


def test_continuous_aqi_categories_cover_boundaries_without_gaps() -> None:
    boundaries = [
        (0, "Good"),
        (50, "Good"),
        (50.0001, "Satisfactory"),
        (100, "Satisfactory"),
        (100.0001, "Moderate"),
        (200, "Moderate"),
        (200.0001, "Poor"),
        (300, "Poor"),
        (300.0001, "Very Poor"),
        (400, "Very Poor"),
        (400.0001, "Severe"),
        (500, "Severe"),
    ]
    assert [classify_aqi(value) for value, _ in boundaries] == [
        category for _, category in boundaries
    ]
    assert classify_aqi(-0.1) == "Outside CPCB range"
    assert classify_aqi(500.1) == "Outside CPCB range"
    assert classify_aqi(np.inf) is None


def test_partition_identification_uses_existing_origin_date_boundaries() -> None:
    assert identify_partition("2018-01-01") == "training"
    assert identify_partition("2023-12-31") == "training"
    assert identify_partition("2024-01-01") == "validation"
    assert identify_partition("2024-12-31") == "validation"
    assert identify_partition("2025-01-01") == "testing"
    assert identify_partition("2025-12-31") == "testing"
    assert identify_partition("2026-01-01") is None


def test_distribution_counts_targets_categories_and_upper_tail() -> None:
    partitions = {
        "training": pd.DataFrame(
            {
                "station_id": ["1"] * 7,
                "aqi_next_day": [0.0, 50.1, 100.0, 200.1, 300.0, 400.1, 500.0],
            }
        ),
        "validation": pd.DataFrame(columns=["station_id", "aqi_next_day"]),
        "testing": pd.DataFrame(
            {"station_id": ["1", "2"], "aqi_next_day": [450.0, 500.0]}
        ),
    }
    table = summarize_aqi_distribution(partitions)
    train = table.loc[table["partition"] == "training"].iloc[0]
    test = table.loc[table["partition"] == "testing"].iloc[0]
    assert train["valid_target_observations"] == 7
    assert [train[f"{name.lower().replace(' ', '_')}_observations"] for name in AQI_CATEGORIES[:-1]] == [
        1, 2, 0, 2, 0, 2
    ]
    assert train["aqi_ge_400"] == 2
    assert train["aqi_ge_450"] == 1
    assert train["aqi_equal_500"] == 1
    assert train["p95"] == pytest.approx(470.03)
    assert test["unique_stations"] == 2
    assert test["severe_observations"] == 2


def test_normalization_and_cohort_keep_origin_and_target_dates_distinct() -> None:
    origin = pd.Timestamp("2025-05-14", tz=IST)
    frame = _prediction_rows("persistence", origin, 500.0, 122.052222, 122.052222)
    normalized = normalize_predictions("persistence", frame)
    assert normalized.iloc[0]["forecast_origin_date"] == origin
    assert normalized.iloc[0]["target_date"] == pd.Timestamp("2025-05-15", tz=IST)
    assert normalized.iloc[0]["prediction_error"] == pytest.approx(-377.947778)

    frames = {
        model: _prediction_rows(model, origin, 500.0, 122.052222, value)
        for model, value in zip(MODEL_NAMES, [122.052222, 139.45, 144.97, 145.65])
    }
    cohort, validation = build_prediction_cohort(frames)
    assert validation["identical_station_origin_date_and_actual_cohorts"]
    assert cohort.iloc[0]["target_date"] == pd.Timestamp(
        "2025-05-15", tz=IST
    )
    assert cohort.iloc[0]["prediction_error_persistence"] == pytest.approx(
        -377.947778
    )


def test_prediction_cohort_refuses_station_or_date_intersection() -> None:
    origin = pd.Timestamp("2025-05-14", tz=IST)
    frames = {
        model: _prediction_rows(model, origin, 500.0, 120.0, 120.0)
        for model in MODEL_NAMES
    }
    frames["xgboost"].loc[0, "station_id"] = "different-station"
    with pytest.raises(ValueError, match="refusing silent intersection"):
        build_prediction_cohort(frames)


def test_extreme_target_and_repeated_error_selection() -> None:
    origin_dates = pd.date_range("2025-01-01", periods=25, tz=IST)
    records = {
        "station_id": ["5395"] * 25,
        "forecast_origin_date": origin_dates,
        "target_date": origin_dates + pd.Timedelta(days=1),
        "actual_aqi": list(range(476, 500)) + [500],
    }
    for model, offset in zip(MODEL_NAMES, [10, 20, 30, 40]):
        records[f"predicted_aqi_{model}"] = [
            actual - offset for actual in records["actual_aqi"]
        ]
        records[f"prediction_error_{model}"] = [-offset] * 25
        records[f"absolute_error_{model}"] = [offset] * 25
    cohort = pd.DataFrame(records)
    selected = select_extreme_observations(cohort, limit=3)
    assert selected["actual_aqi"].tolist() == [500, 499, 498]
    ranking, comparisons = build_repeated_extreme_error_tables(cohort, limit=2)
    assert len(ranking) == 2
    assert ranking.iloc[0]["models_in_per_model_top_20"] == 4
    assert len(comparisons) == 8
    assert set(comparisons["model"]) == set(MODEL_NAMES)


def test_extreme_bias_uses_prediction_minus_actual_sign() -> None:
    cohort = pd.DataFrame({"actual_aqi": [500.0, 420.0, 100.0]})
    for model in MODEL_NAMES:
        cohort[f"prediction_error_{model}"] = [-100.0, 20.0, 5.0]
    summary = summarize_extreme_prediction_bias(cohort)
    severe = summary["actual_aqi_severe_category"]
    assert severe["observation_count"] == 2
    assert severe["by_model"]["persistence"]["underpredicted_observations"] == 1
    assert severe["by_model"]["persistence"]["mean_signed_error"] == -40.0
    high = summary["actual_aqi_ge_400"]["by_model"]["persistence"]
    assert high["underpredicted_observations"] == 1
    assert high["overpredicted_observations"] == 1
    assert high["underprediction_percent"] == 50.0


def test_empty_distribution_and_extreme_selection_are_safe() -> None:
    empty = {
        name: pd.DataFrame(columns=["station_id", "aqi_next_day"])
        for name in ("training", "validation", "testing")
    }
    distribution = summarize_aqi_distribution(empty)
    assert distribution["valid_target_observations"].tolist() == [0, 0, 0]
    assert distribution["severe_observations"].tolist() == [0, 0, 0]
    assert select_extreme_observations(pd.DataFrame()).empty


def test_source_measurement_comparison_ignores_timestamp_storage_unit() -> None:
    timestamps = pd.date_range(
        "2025-05-14 00:00", periods=2, freq="h", tz=IST
    )
    source = pd.DataFrame(
        {
            "timestamp": timestamps.astype("datetime64[us, Asia/Kolkata]"),
            "PM2.5 (µg/m³)": [10.0, np.nan],
        }
    )
    ingested = pd.DataFrame(
        {
            "timestamp": timestamps,
            "PM2.5 (µg/m³)": [10.0, np.nan],
        }
    )
    result = _compare_source_measurements(
        source, ingested, ["PM2.5 (µg/m³)"]
    )
    assert result["matching_timestamp_rows"] is True
    assert result["measurement_value_mismatches"] == 0


def test_event_investigation_preserves_missing_readings_and_recomputes_aqi(
    tmp_path,
) -> None:
    hourly = _hourly_event()
    dataset = _dataset_from_hourly(hourly)
    daily = _daily_from_hourly(hourly)
    actual = float(
        dataset.loc[
            dataset["date"].eq(pd.Timestamp("2025-05-14", tz=IST)),
            "aqi_next_day",
        ].iloc[0]
    )
    current = float(
        dataset.loc[
            dataset["date"].eq(pd.Timestamp("2025-05-14", tz=IST)),
            "aqi_current_day",
        ].iloc[0]
    )
    validation_row = dataset.loc[
        dataset["date"].eq(pd.Timestamp("2024-05-01", tz=IST))
    ].iloc[0]
    predictions = _prediction_inputs(
        float(validation_row["aqi_next_day"]),
        actual,
        float(validation_row["aqi_current_day"]),
        current,
    )
    test_cohort, _ = build_prediction_cohort(predictions["test"])
    test_cohort = test_cohort.merge(
        dataset[["station_id", "date", "aqi_next_day", *get_feature_names()]].rename(
            columns={"date": "forecast_origin_date", "aqi_next_day": "target"}
        ),
        on=["station_id", "forecast_origin_date"],
        validate="one_to_one",
    )
    # The event investigator expects the same wide errors and origin predictors
    # as the production cohort builder attaches.
    for model in MODEL_NAMES:
        test_cohort[f"prediction_error_{model}"] = (
            test_cohort[f"predicted_aqi_{model}"] - test_cohort["actual_aqi"]
        )
        test_cohort[f"absolute_error_{model}"] = test_cohort[
            f"prediction_error_{model}"
        ].abs()
    event, measurements = build_station_event_investigation(
        feature_dataset=dataset,
        daily_aqi=daily,
        hourly_observations=hourly,
        prediction_cohort=test_cohort,
    )
    pm25 = measurements.loc[measurements["pollutant"] == "PM2.5"].iloc[0]
    pm10 = measurements.loc[measurements["pollutant"] == "PM10"].iloc[0]
    assert event["actual_target_aqi_in_daily_station_aqi"] == pytest.approx(500)
    assert event["saved_daily_target_matches_hourly_recalculation"]
    assert event["target_aqi_supported_by_existing_minimum_observation_rule"]
    assert pm25["target_24h_valid_measurements"] == 22
    assert pm25["target_24h_missing_measurements"] == 2
    assert pm25["target_pollutant_sub_index"] == 500
    assert pm10["target_24h_valid_measurements"] == 11
    assert not pm10["sub_index_valid"]
    assert event["saved_model_predictions"]["persistence"]["prediction_error"] < -300


def test_partition_targets_uses_valid_target_rows_only() -> None:
    hourly = _hourly_event()
    dataset = _dataset_from_hourly(hourly)
    dataset.loc[dataset["date"].eq(pd.Timestamp("2024-05-01", tz=IST)), "aqi_next_day"] = np.nan
    partitions = partition_targets(dataset)
    assert len(partitions["training"]) == 1
    assert len(partitions["validation"]) == 0
    assert len(partitions["testing"]) == 1
    assert set(partitions) == {"training", "validation", "testing"}


def test_audit_writes_report_and_diagnostic_csvs(tmp_path) -> None:
    hourly = _hourly_event()
    dataset = _dataset_from_hourly(hourly)
    daily = _daily_from_hourly(hourly)
    actual = float(
        dataset.loc[
            dataset["date"].eq(pd.Timestamp("2025-05-14", tz=IST)),
            "aqi_next_day",
        ].iloc[0]
    )
    current = float(
        dataset.loc[
            dataset["date"].eq(pd.Timestamp("2025-05-14", tz=IST)),
            "aqi_current_day",
        ].iloc[0]
    )
    validation_row = dataset.loc[
        dataset["date"].eq(pd.Timestamp("2024-05-01", tz=IST))
    ].iloc[0]
    prediction_frames = _prediction_inputs(
        float(validation_row["aqi_next_day"]),
        actual,
        float(validation_row["aqi_current_day"]),
        current,
    )
    report_path = tmp_path / "extreme_event_audit.json"
    diagnostics = tmp_path / "diagnostics"
    report = generate_extreme_event_audit(
        dataset=dataset,
        daily_aqi=daily,
        predictions_by_partition=prediction_frames,
        hourly_event=hourly,
        report_path=report_path,
        diagnostics_dir=diagnostics,
    )
    assert report_path.is_file()
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved["scope"]["forward_2026_partition_used"] is False
    assert saved["focus_station_5395"]["saved_daily_target_matches_hourly_recalculation"]
    assert len(list(diagnostics.glob("*.csv"))) == 5
    assert report["focus_station_5395"]["reported_date_interpretation"][
        "verified_target_date"
    ] == "2025-05-15"
