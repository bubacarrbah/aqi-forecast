"""Tests for the frozen Random Forest 2026 forward evaluation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.build_features import get_feature_names
from src.features.experimental_features import EXPERIMENTAL_FEATURE_NAMES
from src.models.random_forest import MODEL_PARAMETERS
from src.evaluation.experimental_random_forest_2026_evaluation import (
    _add_prediction_bias,
    _paired_group_comparison,
    _summary,
    run_evaluation,
)
from src.models.prepare_data import partition_dataset


def _datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = [
        "2018-01-01",
        "2018-01-02",
        "2018-01-03",
        "2018-01-04",
        "2018-01-05",
        "2026-01-01",
        "2026-01-02",
        "2026-02-28",
        "2026-09-29",
    ]
    targets = [
        10.0,
        20.0,
        30.0,
        40.0,
        50.0,
        11.0,
        500.0,
        450.0,
        50.0,
    ]
    stations = ["T1", "T1", "T1", "T2", "T2", "T1", "T1", "T2", "T2"]
    current = [8.0, 18.0, 28.0, 38.0, 48.0, 9.0, np.nan, 400.0, 45.0]
    baseline = pd.DataFrame(
        {
            "station_id": stations,
            "station_name": ["Station"] * len(dates),
            "agency": ["CPCB"] * len(dates),
            "date": pd.to_datetime(dates),
            "aqi_next_day": targets,
        }
    )
    for index, feature in enumerate(get_feature_names()):
        baseline[feature] = [
            float(index + row * 2 + 1) for row in range(len(dates))
        ]
    baseline["aqi_current_day"] = current
    experimental = baseline.copy()
    for index, feature in enumerate(EXPERIMENTAL_FEATURE_NAMES):
        experimental[feature] = [
            float(index + row * 0.5) for row in range(len(dates))
        ]
    return baseline, experimental


def test_summary_calculates_metrics_bias_and_coverage() -> None:
    predictions = pd.DataFrame(
        {
            "actual_aqi": [10.0, 20.0, 30.0],
            "predicted_aqi": [12.0, 18.0, 33.0],
        }
    )

    summary = _summary(predictions, total_target_rows=4)
    _add_prediction_bias(summary, predictions)

    assert summary["evaluated_rows"] == 3
    assert summary["missing_or_invalid_prediction_rows"] == 1
    assert summary["evaluation_coverage_percent"] == pytest.approx(75.0)
    assert summary["metrics"]["mae"] == pytest.approx(7 / 3)
    assert summary["metrics"]["rmse"] == pytest.approx(math.sqrt(17 / 3))
    assert summary["mean_prediction_error"] == pytest.approx(1.0)


def test_empty_summary_and_small_paired_groups_are_supported() -> None:
    empty = pd.DataFrame(
        {
            "actual_aqi": pd.Series(dtype="float64"),
            "predicted_aqi": pd.Series(dtype="float64"),
        }
    )
    summary = _summary(empty, total_target_rows=0)
    assert summary["metrics"] == {"mae": None, "rmse": None, "r2": None}
    assert summary["evaluation_coverage_percent"] == 0.0

    paired = pd.DataFrame(
        {
            "station_id": ["T1"],
            "target_month": [1],
            "baseline_absolute_error": [5.0],
            "experimental_absolute_error": [3.0],
            "absolute_error_difference_experimental_minus_baseline": [-2.0],
        }
    )
    station_groups = _paired_group_comparison(paired, group_column="station_id")
    assert len(station_groups) == 1
    assert station_groups.iloc[0]["experimental_improves_observations"] == 1


def test_evaluation_checks_audit_features_and_writes_forward_outputs(
    tmp_path, monkeypatch
) -> None:
    import src.models.random_forest as random_forest_module

    baseline, experimental = _datasets()
    baseline_path = tmp_path / "baseline.parquet"
    experimental_path = tmp_path / "experimental.parquet"
    audit_path = tmp_path / "audit.json"
    baseline.to_parquet(baseline_path, index=False)
    experimental.to_parquet(experimental_path, index=False)
    _, audit = partition_dataset(baseline)
    audit_path.write_text(json.dumps(audit), encoding="utf-8")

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
    output_path = tmp_path / "forward_predictions.parquet"
    report_path = tmp_path / "evaluation.json"
    diagnostic_path = tmp_path / "diagnostics"
    report = run_evaluation(
        baseline_dataset_path=baseline_path,
        experimental_dataset_path=experimental_path,
        audit_path=audit_path,
        predictions_path=output_path,
        report_path=report_path,
        diagnostics_directory=diagnostic_path,
    )

    predictions = pd.read_parquet(output_path)
    saved_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report == saved_report
    assert report["evaluation_type"].startswith("Frozen-model forward")
    assert report["training"]["period"] == "2018–2023 only"
    assert report["training"]["baseline_valid_target_rows"] == 5
    assert report["training"]["experimental_valid_target_rows"] == 5
    assert report["training"]["predictor_count_baseline"] == 20
    assert report["training"]["experimental_predictor_count_including_baseline"] == 41
    assert report["training"]["random_forest_hyperparameters"] == MODEL_PARAMETERS
    assert report["training"]["validation_2024_used_for_training"] is False
    assert report["training"]["test_2025_used_for_training"] is False
    assert report["evaluation_period"]["partition_report_check"][
        "forward_evaluation"
    ]["matches_model_data_audit"] is True
    assert report["forward_cohort"]["valid_target_rows"] == 4
    assert report["evaluation_period"]["origin_date_range"] == {
        "start": "2026-01-01",
        "end": "2026-09-29",
    }
    assert report["evaluation_period"]["target_date_range"]["end"] == "2026-09-30"
    assert len(predictions) == 4
    assert predictions["date"].dt.year.eq(2026).all()
    assert predictions.columns.tolist() == [
        "station_id",
        "date",
        "actual_aqi",
        "predicted_aqi",
        "aqi_current_day",
    ]
    full = report["full_valid_target_cohort"]["models"]
    assert full["baseline_random_forest"]["evaluated_rows"] == 4
    assert full["experimental_random_forest"]["evaluated_rows"] == 4
    assert full["persistence"]["evaluated_rows"] == 3
    assert full["persistence"]["missing_or_invalid_prediction_rows"] == 1
    shared = report["shared_all_three_models_cohort"]
    assert shared["evaluated_rows"] == 3
    assert shared["coverage_percent_of_full_valid_target_cohort"] == pytest.approx(75)
    assert all(
        model["evaluation_coverage_percent"] == 100
        for model in shared["models"].values()
    )
    assert report["severe_events"]["full_valid_target_severe_observations"] == 2
    assert report["severe_events"]["shared_cohort_severe_observations"] == 1
    assert all(Path(path).is_file() for path in report["diagnostic_csvs"].values())


def test_forward_audit_mismatch_is_rejected(tmp_path, monkeypatch) -> None:
    baseline, experimental = _datasets()
    baseline_path = tmp_path / "baseline.parquet"
    experimental_path = tmp_path / "experimental.parquet"
    audit_path = tmp_path / "audit.json"
    baseline.to_parquet(baseline_path, index=False)
    experimental.to_parquet(experimental_path, index=False)
    _, audit = partition_dataset(baseline)
    audit["partitions"]["forward_evaluation"]["rows_with_valid_targets"] = 99
    audit_path.write_text(json.dumps(audit), encoding="utf-8")

    with pytest.raises(ValueError, match="audit reports 99"):
        run_evaluation(
            baseline_dataset_path=baseline_path,
            experimental_dataset_path=experimental_path,
            audit_path=audit_path,
            predictions_path=tmp_path / "predictions.parquet",
            report_path=tmp_path / "report.json",
            diagnostics_directory=tmp_path / "diagnostics",
        )


def test_original_feature_or_target_mismatch_is_rejected(tmp_path) -> None:
    baseline, experimental = _datasets()
    experimental.loc[0, "aqi_lag_1d"] += 1
    baseline_path = tmp_path / "baseline.parquet"
    experimental_path = tmp_path / "experimental.parquet"
    audit_path = tmp_path / "audit.json"
    baseline.to_parquet(baseline_path, index=False)
    experimental.to_parquet(experimental_path, index=False)
    _, audit = partition_dataset(baseline)
    audit_path.write_text(json.dumps(audit), encoding="utf-8")

    with pytest.raises(ValueError, match="Original features or targets differ"):
        run_evaluation(
            baseline_dataset_path=baseline_path,
            experimental_dataset_path=experimental_path,
            audit_path=audit_path,
            predictions_path=tmp_path / "predictions.parquet",
            report_path=tmp_path / "report.json",
            diagnostics_directory=tmp_path / "diagnostics",
        )

