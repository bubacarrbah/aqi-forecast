"""Tests for 2025 experimental-feature Random Forest evaluation."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.features.build_features import get_feature_names
from src.features.experimental_features import EXPERIMENTAL_FEATURE_NAMES
from src.models.baseline import evaluate_persistence
from src.models.experimental_random_forest_evaluation import (
    _paired_absolute_error_analysis,
    _summary,
    run_evaluation,
)
from src.models.prepare_data import partition_dataset
from src.models.random_forest import train_random_forest


def _dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = [
        "2018-01-01",
        "2018-01-02",
        "2018-01-03",
        "2018-01-04",
        "2018-01-05",
        "2025-01-01",
        "2025-01-02",
        "2025-01-03",
        "2025-01-04",
    ]
    targets = [10.0, 20.0, 30.0, 40.0, 50.0, 100.0, 200.0, 500.0, 50.0]
    current = [8.0, 18.0, 28.0, 38.0, 48.0, 90.0, np.nan, 300.0, 50.0]
    baseline = pd.DataFrame(
        {
            "station_id": [f"S{index % 2}" for index in range(len(dates))],
            "station_name": ["Station"] * len(dates),
            "agency": ["CPCB"] * len(dates),
            "date": pd.to_datetime(dates),
            "aqi_next_day": targets,
        }
    )
    for index, feature in enumerate(get_feature_names()):
        baseline[feature] = [float(index + row + 1) for row in range(len(dates))]
    baseline["aqi_current_day"] = current
    baseline.loc[6, "aqi_next_day"] = 200.0
    experimental = baseline.copy()
    for index, feature in enumerate(EXPERIMENTAL_FEATURE_NAMES):
        experimental[feature] = [
            float(index + row * 0.25) for row in range(len(dates))
        ]
    return baseline, experimental


def test_summary_reports_metric_rows_and_missing_prediction_coverage() -> None:
    predictions = pd.DataFrame(
        {
            "actual_aqi": [10.0, 20.0, 30.0],
            "predicted_aqi": [11.0, np.nan, 33.0],
        }
    )

    summary = _summary(predictions, total_target_rows=4)

    assert summary["valid_target_rows"] == 4
    assert summary["prediction_rows"] == 3
    assert summary["evaluated_rows"] == 2
    assert summary["missing_or_invalid_prediction_rows"] == 2
    assert summary["evaluation_coverage_percent"] == pytest.approx(50.0)
    assert summary["metrics"]["mae"] == pytest.approx(2.0)


def test_paired_absolute_errors_count_improvements_worsenings_and_ties() -> None:
    baseline = pd.DataFrame(
        {
            "station_id": ["a", "b", "c"],
            "date": pd.date_range("2025-01-01", periods=3),
            "actual_aqi": [10.0, 10.0, 10.0],
            "predicted_aqi": [20.0, 20.0, 12.0],
        }
    )
    experimental = baseline.copy()
    experimental["predicted_aqi"] = [15.0, 25.0, 8.0]

    summary, paired = _paired_absolute_error_analysis(
        baseline, experimental
    )

    assert summary["paired_observations"] == 3
    assert summary["experimental_improves"] == 1
    assert summary["experimental_worsens"] == 1
    assert summary["ties_within_1e-12_aqi_points"] == 1
    assert paired["absolute_error_difference_experimental_minus_baseline"].tolist() == [
        -5.0,
        5.0,
        0.0,
    ]


def test_paired_analysis_rejects_mismatching_keys_or_actuals() -> None:
    baseline = pd.DataFrame(
        {
            "station_id": ["a"],
            "date": pd.to_datetime(["2025-01-01"]),
            "actual_aqi": [10.0],
            "predicted_aqi": [8.0],
        }
    )
    wrong_key = baseline.assign(station_id="b")
    wrong_actual = baseline.assign(actual_aqi=12.0)

    with pytest.raises(ValueError, match="mismatching station/date"):
        _paired_absolute_error_analysis(baseline, wrong_key)
    with pytest.raises(ValueError, match="actual AQI"):
        _paired_absolute_error_analysis(baseline, wrong_actual)


def test_full_evaluation_writes_cohorts_metrics_and_diagnostic_files(
    tmp_path, monkeypatch
) -> None:
    import src.models.random_forest as random_forest_module

    baseline, experimental = _dataset()
    baseline_path = tmp_path / "baseline_dataset.parquet"
    experimental_path = tmp_path / "experimental_dataset.parquet"
    baseline.to_parquet(baseline_path, index=False)
    experimental.to_parquet(experimental_path, index=False)

    monkeypatch.setattr(
        random_forest_module,
        "MODEL_PARAMETERS",
        {
            "n_estimators": 3,
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 2,
            "max_features": 1.0,
            "random_state": 42,
            "n_jobs": 1,
        },
    )
    baseline_partitions, _ = partition_dataset(baseline)
    baseline_model = train_random_forest(
        baseline_partitions["training"], get_feature_names()
    )
    from src.models.linear_regression import predict_partition

    baseline_full = predict_partition(
        baseline_model,
        baseline_partitions["testing"],
        get_feature_names(),
    )
    saved_baseline = baseline_full.loc[
        baseline_full["aqi_current_day"].notna()
    ].reset_index(drop=True)
    baseline_predictions = tmp_path / "baseline_predictions.parquet"
    saved_baseline.to_parquet(baseline_predictions, index=False)
    persistence, _ = evaluate_persistence(baseline_partitions["testing"])
    persistence_path = tmp_path / "persistence_predictions.parquet"
    persistence.to_parquet(persistence_path, index=False)

    report_path = tmp_path / "evaluation.json"
    predictions_path = tmp_path / "experimental_predictions.parquet"
    diagnostics = tmp_path / "diagnostics"
    report = run_evaluation(
        baseline_dataset_path=baseline_path,
        experimental_dataset_path=experimental_path,
        baseline_predictions_path=baseline_predictions,
        persistence_predictions_path=persistence_path,
        experimental_predictions_path=predictions_path,
        report_path=report_path,
        diagnostics_directory=diagnostics,
    )

    output = pd.read_parquet(predictions_path)
    persisted_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report == persisted_report
    assert report["test_cohort"]["valid_target_rows"] == 4
    assert report["full_valid_target_cohort"]["models"][
        "experimental_random_forest"
    ]["evaluated_rows"] == 4
    assert report["shared_all_three_models_cohort"]["evaluated_rows"] == 3
    for model_metrics in report["shared_all_three_models_cohort"]["models"].values():
        assert model_metrics["evaluation_coverage_percent"] == 100.0
        assert model_metrics["missing_or_invalid_prediction_rows"] == 0
    assert report["test_partition_status"].find("not an untouched holdout") >= 0
    assert report["future_data_usage"]["2026_used"] is False
    assert output["date"].dt.year.eq(2025).all()
    assert len(output) == 4
    assert all(
        (diagnostics / filename).is_file()
        for filename in (
            "aqi_category_performance.csv",
            "station_performance.csv",
            "monthly_performance.csv",
            "paired_random_forest_absolute_errors.csv",
        )
    )
    severe = report["severe_events"]
    assert severe["full_valid_target_cohort_severe_count"] == 1
    assert severe["shared_cohort_severe_count"] == 1

