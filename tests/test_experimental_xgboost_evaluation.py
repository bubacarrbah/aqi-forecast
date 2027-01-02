"""Tests for XGBoost using the expanded experimental feature representation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBRegressor

from src.features.build_features import get_feature_names
from src.features.experimental_features import EXPERIMENTAL_FEATURE_NAMES
from src.models.experimental_xgboost_evaluation import (
    _assert_prediction_matches_saved,
    _summary,
    run_evaluation,
)
from src.models.linear_regression import (
    predict_partition,
    train_linear_regression,
)
from src.models.prepare_data import partition_dataset
from src.models.random_forest import train_random_forest
from src.models.xgboost_model import (
    MODEL_PARAMETERS as XGBOOST_PARAMETERS,
    build_xgboost_pipeline,
    train_xgboost,
)


EXPECTED_XGBOOST_PARAMETERS = {
    "n_estimators": 600,
    "learning_rate": 0.05,
    "max_depth": 6,
    "min_child_weight": 3,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "objective": "reg:squarederror",
    "eval_metric": "mae",
    "tree_method": "hist",
    "random_state": 42,
    "n_jobs": -1,
}


def _datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = [
        "2018-01-01",
        "2018-01-02",
        "2018-01-03",
        "2018-01-04",
        "2018-01-05",
        "2018-01-06",
        "2024-01-01",
        "2024-01-02",
        "2024-01-03",
        "2024-02-28",
        "2024-02-29",
    ]
    targets = [20, 30, 40, 50, 60, 70, 100, 500, 500, 40, 120]
    current = [18, 28, 38, 48, 58, 68, 90, np.nan, 450, 30, 95]
    stations = ["A", "A", "A", "B", "B", "B", "A", "A", "B", "B", "B"]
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
            float(index + row_index * 1.5 + 1)
            for row_index in range(len(dates))
        ]
    baseline["aqi_current_day"] = current
    experimental = baseline.copy()
    for index, feature in enumerate(EXPERIMENTAL_FEATURE_NAMES):
        experimental[feature] = [
            float(index + row_index * 0.75)
            for row_index in range(len(dates))
        ]
    experimental.loc[7, "pm25_change_1d"] = np.nan
    experimental.loc[9, "co_std_origin_day"] = np.nan
    return baseline, experimental


def test_xgboost_parameters_and_41_feature_order_are_exact() -> None:
    features = [*get_feature_names(), *EXPERIMENTAL_FEATURE_NAMES]
    model = build_xgboost_pipeline(features)

    assert len(get_feature_names()) == 20
    assert len(EXPERIMENTAL_FEATURE_NAMES) == 21
    assert len(features) == 41
    assert "aqi_next_day" not in features
    assert isinstance(model.named_steps["regressor"], XGBRegressor)
    assert model.named_steps["regressor"].get_params()[
        "n_estimators"
    ] == EXPECTED_XGBOOST_PARAMETERS["n_estimators"]
    assert XGBOOST_PARAMETERS == EXPECTED_XGBOOST_PARAMETERS
    assert model.named_steps["preprocessor"].transformers[0][1] == "passthrough"


def test_xgboost_keeps_missing_values_native_for_all_41_features() -> None:
    _, experimental = _datasets()
    training = experimental.loc[experimental["date"].dt.year.eq(2018)].copy()
    features = [*get_feature_names(), *EXPERIMENTAL_FEATURE_NAMES]
    training.loc[training.index[0], "pm25_change_1d"] = np.nan
    model = train_xgboost(training, features)
    prediction = model.predict(training[features])

    assert np.isfinite(prediction).all()
    assert model.named_steps["preprocessor"].transformers[0][1] == "passthrough"
    assert "SimpleImputer" not in repr(model.named_steps["preprocessor"])


def test_metrics_include_coverage_bias_and_empty_inputs() -> None:
    predictions = pd.DataFrame(
        {
            "actual_aqi": [10.0, 20.0, 30.0],
            "predicted_aqi": [12.0, 18.0, 33.0],
        }
    )
    summary = _summary(predictions, valid_target_rows=4)

    assert summary["evaluated_rows"] == 3
    assert summary["missing_or_invalid_prediction_rows"] == 1
    assert summary["evaluation_coverage_percent"] == pytest.approx(75.0)
    assert summary["metrics"]["mae"] == pytest.approx(7 / 3)
    assert summary["metrics"]["rmse"] == pytest.approx(math.sqrt(17 / 3))
    assert summary["mean_prediction_error"] == pytest.approx(1.0)

    empty = _summary(
        pd.DataFrame(
            {
                "actual_aqi": pd.Series(dtype="float64"),
                "predicted_aqi": pd.Series(dtype="float64"),
            }
        ),
        valid_target_rows=0,
    )
    assert empty["metrics"] == {"mae": None, "rmse": None, "r2": None}
    assert empty["evaluation_coverage_percent"] == 0.0


def test_prediction_comparison_rejects_station_date_or_actual_mismatch() -> None:
    predictions = pd.DataFrame(
        {
            "station_id": ["A"],
            "date": pd.to_datetime(["2024-01-01"]),
            "actual_aqi": [20.0],
            "predicted_aqi": [19.0],
            "aqi_current_day": [18.0],
        }
    )

    with pytest.raises(ValueError, match="mismatching station/date"):
        _assert_prediction_matches_saved(
            predictions,
            predictions.assign(station_id="B"),
            model_name="Baseline RF",
        )
    with pytest.raises(ValueError, match="actual_aqi"):
        _assert_prediction_matches_saved(
            predictions,
            predictions.assign(actual_aqi=21.0),
            model_name="Baseline RF",
        )


def test_run_writes_full_and_shared_comparisons_and_diagnostics(
    tmp_path, monkeypatch
) -> None:
    import src.models.random_forest as random_forest_module
    import src.models.xgboost_model as xgboost_module

    baseline, experimental = _datasets()
    baseline_path = tmp_path / "baseline.parquet"
    experimental_path = tmp_path / "experimental.parquet"
    audit_path = tmp_path / "model_data_audit.json"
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
    monkeypatch.setattr(
        xgboost_module,
        "MODEL_PARAMETERS",
        {
            **EXPECTED_XGBOOST_PARAMETERS,
            "n_estimators": 4,
            "n_jobs": 1,
        },
    )
    partitions, _ = partition_dataset(baseline)
    predictors = list(get_feature_names())
    baseline_rf = train_random_forest(partitions["training"], predictors)
    linear = train_linear_regression(partitions["training"], predictors)
    baseline_rf_predictions = predict_partition(
        baseline_rf, partitions["validation"], predictors
    )
    linear_predictions = predict_partition(
        linear, partitions["validation"], predictors
    )
    baseline_rf_path = tmp_path / "baseline_rf_validation.parquet"
    linear_path = tmp_path / "linear_validation.parquet"
    baseline_rf_predictions.loc[
        baseline_rf_predictions["aqi_current_day"].notna()
    ].to_parquet(baseline_rf_path, index=False)
    linear_predictions.loc[
        linear_predictions["aqi_current_day"].notna()
    ].to_parquet(linear_path, index=False)

    output_path = tmp_path / "experimental_xgboost_validation.parquet"
    report_path = tmp_path / "experimental_xgboost_results.json"
    diagnostics = tmp_path / "diagnostics"
    report = run_evaluation(
        baseline_dataset_path=baseline_path,
        experimental_dataset_path=experimental_path,
        audit_path=audit_path,
        baseline_rf_predictions_path=baseline_rf_path,
        linear_predictions_path=linear_path,
        predictions_path=output_path,
        results_path=report_path,
        diagnostics_directory=diagnostics,
    )

    predictions = pd.read_parquet(output_path)
    saved_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report == saved_report
    assert report["feature_set"]["features"] == [
        *get_feature_names(),
        *EXPERIMENTAL_FEATURE_NAMES,
    ]
    assert report["feature_set"]["count"] == 41
    assert report["feature_set"]["target_column_excluded"] is True
    assert report["model_selection_policy"]["training_period"] == "2018–2023 only"
    assert report["model_selection_policy"]["test_2025_used"] is False
    assert report["model_selection_policy"]["forward_2026_used"] is False
    assert report["validation_cohorts"]["full_valid_target"]["evaluated_rows"] == 5
    assert report["validation_cohorts"]["shared_all_models"]["evaluated_rows"] == 4
    assert set(report["validation_cohorts"]["full_valid_target"]["models"]) == {
        "experimental_xgboost",
        "experimental_random_forest",
        "baseline_random_forest",
        "linear_regression",
    }
    assert predictions.columns.tolist() == [
        "station_id",
        "date",
        "actual_aqi",
        "predicted_aqi",
        "aqi_current_day",
    ]
    assert predictions["date"].dt.year.eq(2024).all()
    assert len(predictions) == 5
    assert report["severe_events"]["full_valid_target_count"] == 2
    assert report["severe_events"]["shared_cohort_count"] == 1
    assert report["group_consistency_shared_cohort"]["station"]["total_groups"] == 2
    assert all(Path(path).is_file() for path in report["diagnostic_csvs"].values())
    categories = pd.read_csv(report["diagnostic_csvs"]["aqi_category_performance.csv"])
    assert categories["aqi_category"].isin(["Severe", "Good", "Moderate"]).any()

