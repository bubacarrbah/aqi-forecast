"""Focused tests for read-only AQI root-cause diagnostic helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.root_cause_analysis import (
    ACTUAL,
    CURRENT_AQI,
    FEATURES,
    KEYS,
    PREDICTION,
    _attach_outcome_context,
    _feature_change_correlations,
    _feature_distribution_table,
    _grouped_metrics,
    _metric_values,
    _paired_comparison,
    _severe_model_summary,
    _shared_model_cohorts,
    _source_availability_changes,
    _target_coverage_table,
)

IST = "Asia/Kolkata"


def _prediction_row(
    *,
    station_id: str = "station-a",
    origin_date: str = "2024-01-01",
    actual: float = 150.0,
    predicted: float = 130.0,
    current: float = 100.0,
    model: str = "tuned_xgboost",
) -> dict[str, object]:
    date = pd.Timestamp(origin_date, tz=IST)
    return {
        "model": model,
        "period": "2024",
        "station_id": station_id,
        "date": date,
        "target_date": date + pd.Timedelta(days=1),
        ACTUAL: actual,
        PREDICTION: predicted,
        CURRENT_AQI: current,
    }


def _feature_row(
    *,
    station_id: str = "station-a",
    origin_date: str = "2024-01-01",
    target: float = 150.0,
    current: float = 100.0,
) -> dict[str, object]:
    row: dict[str, object] = {
        "station_id": station_id,
        "date": pd.Timestamp(origin_date, tz=IST),
        "aqi_next_day": target,
        CURRENT_AQI: current,
    }
    row.update({feature: 1.0 for feature in FEATURES})
    row[CURRENT_AQI] = current
    row["aqi_lag_1d"] = 80.0
    row["aqi_lag_2d"] = 70.0
    row["aqi_lag_3d"] = 60.0
    row["aqi_lag_7d"] = 50.0
    row["aqi_rolling_mean_3d"] = 70.0
    row["aqi_rolling_mean_7d"] = 65.0
    row["pm25_mean_origin_day"] = 55.0
    return row


def test_attach_context_keeps_origin_and_target_aqi_changes_separate() -> None:
    predictions = pd.DataFrame([_prediction_row()])
    data = pd.DataFrame([_feature_row()])

    enriched = _attach_outcome_context(predictions, data).iloc[0]

    assert enriched["target_date"] == pd.Timestamp("2024-01-02", tz=IST)
    assert enriched["actual_aqi_change"] == 50.0
    assert enriched["predicted_aqi_change"] == 30.0
    assert enriched["actual_change_direction"] == "increase"
    assert enriched["predicted_change_direction"] == "increase"
    assert enriched["direction_correct"]
    assert enriched["change_magnitude_underpredicted"]
    assert enriched["prediction_error"] == -20.0


def test_attach_context_rejects_non_next_calendar_day_target() -> None:
    predictions = pd.DataFrame([_prediction_row()])
    predictions.loc[0, "target_date"] += pd.Timedelta(days=1)

    with pytest.raises(ValueError, match="target date does not equal"):
        _attach_outcome_context(predictions, pd.DataFrame([_feature_row()]))


def test_severe_summary_reports_prediction_distribution_and_underprediction() -> None:
    severe = pd.DataFrame(
        [
            {
                **_prediction_row(actual=500.0, predicted=400.0),
                "period_year": 2024,
            },
            {
                **_prediction_row(
                    origin_date="2024-01-02",
                    actual=500.0,
                    predicted=450.0,
                ),
                "period_year": 2024,
            },
        ]
    )

    row = _severe_model_summary(severe).iloc[0]

    assert row["observations"] == 2
    assert row["actual_mean"] == 500.0
    assert row["prediction_mean"] == 425.0
    assert row["prediction_minimum"] == 400.0
    assert row["prediction_maximum"] == 450.0
    assert row["mae"] == 75.0
    assert row["mean_signed_error"] == -75.0
    assert row["underprediction_count"] == 2


def test_change_correlations_are_outcome_only_and_cover_all_predictors() -> None:
    frame = pd.DataFrame(
        [
            {
                **_feature_row(origin_date="2024-01-01", target=110.0, current=100.0),
                "actual_aqi_change": 10.0,
            },
            {
                **_feature_row(origin_date="2024-01-02", target=130.0, current=100.0),
                "actual_aqi_change": 30.0,
            },
            {
                **_feature_row(origin_date="2024-01-03", target=150.0, current=100.0),
                "actual_aqi_change": 50.0,
            },
        ]
    )
    frame["pm25_mean_origin_day"] = [1.0, 2.0, 3.0]

    result = _feature_change_correlations(frame)
    pm25 = result.loc[result["feature"].eq("pm25_mean_origin_day")].iloc[0]

    assert len(result) == len(FEATURES)
    assert pm25["observations"] == 3
    assert pm25["pearson_correlation_with_actual_aqi_change"] == pytest.approx(1.0)
    assert "Retrospective association only" in pm25["interpretation"]


def test_feature_distribution_reports_missingness_and_train_relative_extremes() -> None:
    train = pd.DataFrame([{feature: 1.0 for feature in FEATURES} for _ in range(3)])
    evaluation = pd.DataFrame(
        [
            {feature: 1.0 for feature in FEATURES},
            {feature: 2.0 for feature in FEATURES},
        ]
    )
    train.loc[0, "pm25_mean_origin_day"] = np.nan
    evaluation.loc[0, "pm25_mean_origin_day"] = np.nan
    evaluation.loc[1, "pm25_mean_origin_day"] = 100.0

    result = _feature_distribution_table(train, evaluation)
    pm25_eval = result.loc[
        result["feature"].eq("pm25_mean_origin_day")
        & result["period"].eq("evaluation_2021_2024")
    ].iloc[0]

    assert pm25_eval["missing_count"] == 1
    assert pm25_eval["missing_percent"] == 50.0
    assert pm25_eval["evaluation_values_outside_training_p01_p99"] == 1


def test_paired_comparison_uses_exact_station_date_rows() -> None:
    rows = []
    for model, error in (("tuned_xgboost", 10.0), ("persistence", 20.0)):
        rows.append(
            {
                "period": "2024",
                "station_id": "station-a",
                "date": pd.Timestamp("2024-01-01", tz=IST),
                CURRENT_AQI: 100.0,
                "absolute_error": error,
                ACTUAL: 150.0,
                "model": model,
            }
        )

    result = _paired_comparison(pd.DataFrame(rows), ("period", "station_id"))

    assert result.iloc[0]["paired_observations"] == 1
    assert result.iloc[0]["xgboost_lower_absolute_error"] == 1
    assert result.iloc[0]["mean_xgboost_minus_persistence_absolute_error"] == -10.0


def test_shared_model_cohort_uses_exact_intersection_and_reports_coverage() -> None:
    rows = []
    for station_id in ("station-a", "station-b"):
        for model in ("tuned_xgboost", "baseline_random_forest"):
            rows.append(
                {
                    **_prediction_row(station_id=station_id, model=model),
                    "absolute_error": 10.0,
                    "aqi_category": "Moderate",
                }
            )
    rows.append(
        {
            **_prediction_row(model="persistence"),
            "absolute_error": 15.0,
            "aqi_category": "Moderate",
        }
    )

    metrics, cohort_sizes = _shared_model_cohorts(pd.DataFrame(rows))

    assert cohort_sizes.iloc[0]["full_valid_target_rows"] == 2
    assert cohort_sizes.iloc[0]["shared_station_date_rows"] == 1
    assert cohort_sizes.iloc[0]["shared_cohort_coverage_percent"] == 50.0
    assert metrics["observations"].eq(1).all()
    assert metrics["evaluation_coverage_percent"].eq(100.0).all()


def test_grouped_metrics_reports_partition_coverage() -> None:
    rows = []
    for model in ("tuned_xgboost", "persistence"):
        rows.append(
            {
                **_prediction_row(model=model),
                "aqi_category": "Moderate",
            }
        )
    rows.append(
        {
            **_prediction_row(
                origin_date="2024-01-02",
                current=float("nan"),
            ),
            "aqi_category": "Moderate",
        }
    )

    result = _grouped_metrics(pd.DataFrame(rows), ("period",))
    persistence = result.loc[result["model"].eq("persistence")].iloc[0]

    assert persistence["valid_target_rows"] == 2
    assert persistence["observations"] == 1
    assert persistence["evaluation_coverage_percent"] == 50.0


def test_source_availability_comparison_is_station_and_target_date_aligned() -> None:
    date = pd.Timestamp("2024-01-01", tz=IST)
    predictions = pd.DataFrame([_prediction_row()])
    station_days = []
    for local_date, count in ((date, 5), (date + pd.Timedelta(days=1), 3)):
        row: dict[str, object] = {
            "station_id": "station-a",
            "local_date": local_date,
            "station_hour_rows": 24,
            "pollutants_with_16_valid_hours": count,
            "meets_three_pollutant_availability_rule": count >= 3,
        }
        row.update(
            {
                f"{pollutant}_valid_hours": 20
                if index < count
                else 0
                for index, pollutant in enumerate(
                    (
                        "PM2.5 (µg/m³)",
                        "PM10 (µg/m³)",
                        "NO2 (µg/m³)",
                        "SO2 (µg/m³)",
                        "CO (mg/m³)",
                        "Ozone (µg/m³)",
                        "NH3 (µg/m³)",
                    )
                )
            }
        )
        station_days.append(row)

    result = _source_availability_changes(
        predictions,
        pd.DataFrame(station_days),
    ).iloc[0]

    assert result["origin_pollutants_with_16_hours"] == 5
    assert result["target_pollutants_with_16_hours"] == 3
    assert result["pollutant_availability_count_change"] == -2
    assert result["pollutant_availability_change"] == "fewer_target_day_pollutants"


def test_empty_metric_inputs_and_target_coverage_keep_missing_targets_identifiable() -> None:
    empty_metrics = _metric_values([], [])
    assert empty_metrics["observations"] == 0
    assert empty_metrics["mae"] is None
    assert empty_metrics["r2"] is None

    data = pd.DataFrame(
        {
            "station_id": ["a", "a", "a"],
            "date": pd.to_datetime(
                ["2018-01-01", "2023-12-31", "2024-01-01"],
                utc=True,
            ).tz_convert(IST),
            "aqi_next_day": [10.0, np.nan, 20.0],
        }
    )
    coverage = _target_coverage_table(data).set_index("partition")

    assert coverage.loc["training_origins_2018_2023", "origin_rows"] == 2
    assert coverage.loc["training_origins_2018_2023", "missing_next_day_targets"] == 1
    assert coverage.loc["validation_origins_2024", "valid_next_day_targets"] == 1

