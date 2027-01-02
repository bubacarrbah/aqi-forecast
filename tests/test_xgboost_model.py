"""Tests for the XGBoost AQI forecasting benchmark."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBRegressor

from src.features.build_features import get_feature_names
from src.models.baseline import evaluate_persistence
from src.models.linear_regression import calculate_metrics as linear_calculate_metrics
from src.models.prepare_data import partition_dataset
from src.models.xgboost_model import (
    MODEL_PARAMETERS,
    build_xgboost_pipeline,
    calculate_metrics,
    gain_importance_records,
    predict_partition,
    run_xgboost,
    sanitize_partition,
    select_predictor_columns,
    train_xgboost,
)


def _training_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "station_id": ["a", "b", "c", "d"],
            "date": pd.date_range("2018-01-01", periods=4, freq="D"),
            "aqi_current_day": [10.0, 20.0, np.nan, 1000.0],
            "aqi_lag_1d": [1.0, 2.0, 3.0, 9999.0],
            "aqi_next_day": [11.0, 21.0, 31.0, np.nan],
        }
    )


def _model_frame(
    dates: list[str],
    targets: list[float | None],
    current: list[float | None],
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "station_id": [f"station-{index % 2}" for index in range(len(dates))],
            "date": pd.to_datetime(dates),
            "aqi_next_day": targets,
        }
    )
    for index, feature in enumerate(get_feature_names()):
        frame[feature] = [float(index + row + 1) for row in range(len(dates))]
    frame["aqi_current_day"] = current
    return frame


def test_xgboost_trains_with_expected_configuration_and_native_missing_support() -> None:
    training = _training_frame()

    model = train_xgboost(training, ["aqi_current_day", "aqi_lag_1d"])

    estimator = model.named_steps["regressor"]
    assert isinstance(estimator, XGBRegressor)
    assert estimator.get_params()["n_estimators"] == 600
    assert estimator.get_params()["tree_method"] == "hist"
    assert estimator.get_params()["objective"] == "reg:squarederror"
    assert not any(
        step.__class__.__name__ == "SimpleImputer"
        for step in model.named_steps["preprocessor"].transformers_[0:1]
    )
    assert MODEL_PARAMETERS == {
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
    assert math.isfinite(float(model.predict(training.iloc[[2]][["aqi_current_day", "aqi_lag_1d"]])[0]))


def test_target_is_excluded_and_missing_target_rows_do_not_train() -> None:
    training = _training_frame()
    predictors = select_predictor_columns(
        _model_frame(["2024-01-01"], [10.0], [8.0])
    )
    assert predictors == get_feature_names()
    assert "aqi_next_day" not in predictors
    with pytest.raises(ValueError, match="Forbidden model predictors"):
        build_xgboost_pipeline(["aqi_next_day"])

    with_missing_target = train_xgboost(
        training, ["aqi_current_day", "aqi_lag_1d"]
    )
    filtered_training = training.loc[training["aqi_next_day"].notna()]
    without_missing_target = train_xgboost(
        filtered_training, ["aqi_current_day", "aqi_lag_1d"]
    )
    compare_input = pd.DataFrame(
        {"aqi_current_day": [15.0, 25.0], "aqi_lag_1d": [2.5, 3.5]}
    )
    np.testing.assert_allclose(
        with_missing_target.predict(compare_input),
        without_missing_target.predict(compare_input),
    )


def test_predictions_preserve_identifiers_and_have_expected_structure() -> None:
    model = train_xgboost(
        _training_frame(), ["aqi_current_day", "aqi_lag_1d"]
    )
    evaluation = pd.DataFrame(
        {
            "station_id": ["val-a", "val-b"],
            "date": pd.date_range("2024-01-01", periods=2, freq="D"),
            "aqi_current_day": [np.nan, 25.0],
            "aqi_lag_1d": [4.0, np.nan],
            "aqi_next_day": [24.0, 26.0],
        }
    )

    predictions = predict_partition(
        model, evaluation, ["aqi_current_day", "aqi_lag_1d"]
    )

    assert predictions.columns.tolist() == [
        "station_id",
        "date",
        "actual_aqi",
        "predicted_aqi",
        "aqi_current_day",
    ]
    assert predictions["station_id"].tolist() == ["val-a", "val-b"]
    assert predictions["date"].tolist() == evaluation["date"].tolist()
    assert np.isfinite(predictions["predicted_aqi"]).all()


def test_infinite_predictors_are_reported_and_converted_to_native_missing() -> None:
    partition = _training_frame().iloc[:3].copy()
    partition.loc[0, "aqi_current_day"] = np.inf

    sanitized, report = sanitize_partition(
        partition, ["aqi_current_day", "aqi_lag_1d"]
    )

    assert pd.isna(sanitized.loc[0, "aqi_current_day"])
    assert report["infinite_predictor_values_converted_count"] == 1
    assert report["infinite_predictor_values_converted_to_missing"][
        "aqi_current_day"
    ] == 1


def test_metrics_empty_partition_and_feature_importance_ranking() -> None:
    metrics = calculate_metrics([10, 20, 30], [12, 18, 33])
    assert metrics["mae"] == pytest.approx(7 / 3)
    assert metrics["rmse"] == pytest.approx(math.sqrt(17 / 3))
    assert metrics["r2"] == pytest.approx(0.915)
    assert calculate_metrics([], []) == {"mae": None, "rmse": None, "r2": None}

    training = _training_frame().dropna(subset=["aqi_next_day"])
    training["aqi_current_day"] = [0.0, 1.0, 2.0]
    training["aqi_lag_1d"] = [1.0, 0.0, 1.0]
    training["aqi_next_day"] = [10.0, 100.0, 10.0]
    model = train_xgboost(training, ["aqi_current_day", "aqi_lag_1d"])
    importance = gain_importance_records(
        model, ["aqi_current_day", "aqi_lag_1d"]
    )
    assert [record["rank"] for record in importance] == [1, 2]
    assert importance[0]["gain_importance"] >= importance[1]["gain_importance"]


def test_run_matches_all_benchmark_cohorts_and_writes_importance(tmp_path) -> None:
    dataset = _model_frame(
        [
            "2018-01-01",
            "2018-01-02",
            "2018-01-03",
            "2024-01-01",
            "2024-01-02",
            "2024-01-03",
            "2025-01-01",
            "2025-01-02",
        ],
        [10.0, 20.0, 30.0, 40.0, 50.0, None, 60.0, 70.0],
        [8.0, 18.0, 28.0, 38.0, None, 48.0, 58.0, 68.0],
    )
    dataset.loc[4, "pm25_mean_origin_day"] = np.nan
    dataset_path = tmp_path / "forecasting_dataset.parquet"
    audit_path = tmp_path / "model_data_audit.json"
    dataset.to_parquet(dataset_path, index=False, engine="pyarrow")
    _, audit = partition_dataset(dataset)
    audit["dataset"] = str(dataset_path)
    audit_path.write_text(json.dumps(audit), encoding="utf-8")

    baseline_results = tmp_path / "baseline_results.json"
    baseline_validation = tmp_path / "baseline_validation.parquet"
    baseline_test = tmp_path / "baseline_test.parquet"
    linear_results = tmp_path / "linear_regression_results.json"
    linear_validation = tmp_path / "linear_validation.parquet"
    linear_test = tmp_path / "linear_test.parquet"
    forest_results = tmp_path / "random_forest_results.json"
    forest_validation = tmp_path / "forest_validation.parquet"
    forest_test = tmp_path / "forest_test.parquet"
    partitions, _ = partition_dataset(dataset)
    baseline_summaries = {}
    linear_evaluations = {}
    forest_evaluations = {}
    for partition_name in ("validation", "testing"):
        baseline_frame, baseline_summary = evaluate_persistence(
            partitions[partition_name]
        )
        baseline_path = (
            baseline_validation if partition_name == "validation" else baseline_test
        )
        baseline_frame.to_parquet(baseline_path, index=False, engine="pyarrow")
        baseline_summaries[partition_name] = {
            "rows_eligible_for_persistence_evaluation": len(baseline_frame),
            "metrics": baseline_summary["metrics"],
        }

        model_frame = baseline_frame.rename(
            columns={"aqi_next_day": "actual_aqi"}
        ).copy()
        model_frame["predicted_aqi"] = model_frame["actual_aqi"] + 1
        model_frame = model_frame[
            [
                "station_id",
                "date",
                "actual_aqi",
                "predicted_aqi",
                "aqi_current_day",
            ]
        ]
        model_metrics = linear_calculate_metrics(
            model_frame["actual_aqi"], model_frame["predicted_aqi"]
        )
        linear_path = (
            linear_validation if partition_name == "validation" else linear_test
        )
        forest_path = (
            forest_validation if partition_name == "validation" else forest_test
        )
        model_frame.to_parquet(linear_path, index=False, engine="pyarrow")
        model_frame.to_parquet(forest_path, index=False, engine="pyarrow")
        linear_evaluations[partition_name] = {
            "persistence_comparison_identical_cohort": {
                "evaluated_rows": len(model_frame),
                "linear_regression_metrics": model_metrics,
            }
        }
        forest_evaluations[partition_name] = {
            "identical_cohort_comparison": {
                "evaluated_rows": len(model_frame),
                "metrics_by_model": {"random_forest": model_metrics},
            }
        }
    baseline_results.write_text(
        json.dumps({"partitions": baseline_summaries}), encoding="utf-8"
    )
    linear_results.write_text(
        json.dumps(
            {
                "predictor_columns": get_feature_names(),
                "evaluations": linear_evaluations,
            }
        ),
        encoding="utf-8",
    )
    forest_results.write_text(
        json.dumps(
            {
                "predictor_columns": get_feature_names(),
                "evaluations": forest_evaluations,
            }
        ),
        encoding="utf-8",
    )

    results_path = tmp_path / "xgboost_results.json"
    importance_path = tmp_path / "xgboost_importance.json"
    validation_path = tmp_path / "xgboost_validation.parquet"
    test_path = tmp_path / "xgboost_test.parquet"
    report = run_xgboost(
        dataset_path=dataset_path,
        audit_path=audit_path,
        baseline_results_path=baseline_results,
        linear_regression_results_path=linear_results,
        random_forest_results_path=forest_results,
        results_path=results_path,
        feature_importance_path=importance_path,
        validation_predictions_path=validation_path,
        test_predictions_path=test_path,
        baseline_validation_predictions_path=baseline_validation,
        baseline_test_predictions_path=baseline_test,
        linear_validation_predictions_path=linear_validation,
        linear_test_predictions_path=linear_test,
        random_forest_validation_predictions_path=forest_validation,
        random_forest_test_predictions_path=forest_test,
    )

    predictions = pd.read_parquet(validation_path)
    keys = predictions[["station_id", "date"]].sort_values(
        ["station_id", "date"]
    ).reset_index(drop=True)
    for other_path in (baseline_validation, linear_validation, forest_validation):
        other = pd.read_parquet(other_path)
        other_keys = other[["station_id", "date"]].sort_values(
            ["station_id", "date"]
        ).reset_index(drop=True)
        pd.testing.assert_frame_equal(keys, other_keys, check_dtype=False)
    comparison = report["evaluations"]["validation"]["identical_cohort_comparison"]
    assert comparison["prediction_keys_match_all_models"] is True
    assert len(report["top_10_feature_importances"]) == 10
    importance_report = json.loads(importance_path.read_text(encoding="utf-8"))
    assert len(importance_report["features"]) == len(get_feature_names())
    assert [record["rank"] for record in importance_report["features"]] == list(
        range(1, len(get_feature_names()) + 1)
    )
    assert results_path.is_file()
    assert test_path.is_file()
