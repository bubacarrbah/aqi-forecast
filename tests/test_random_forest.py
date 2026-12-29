"""Tests for the Random Forest AQI forecasting benchmark."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from src.features.build_features import get_feature_names
from src.models.baseline import run_baseline
from src.models.linear_regression import run_linear_regression
from src.models.prepare_data import partition_dataset
from src.models.random_forest import (
    MODEL_PARAMETERS,
    build_random_forest_pipeline,
    calculate_metrics,
    feature_importance_records,
    predict_partition,
    run_random_forest,
    select_predictor_columns,
    train_random_forest,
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


def test_random_forest_trains_with_expected_configuration_and_imputes_missing_values() -> None:
    training = _training_frame()

    model = train_random_forest(training, ["aqi_current_day", "aqi_lag_1d"])

    assert isinstance(model, Pipeline)
    assert isinstance(model.named_steps["regressor"], RandomForestRegressor)
    assert model.named_steps["regressor"].get_params()["n_estimators"] == 300
    assert model.named_steps["regressor"].get_params()["random_state"] == 42
    imputer = model.named_steps["preprocessor"].named_transformers_["numerical"]
    assert imputer.statistics_.tolist() == [15.0, 2.0]
    assert MODEL_PARAMETERS == {
        "n_estimators": 300,
        "max_depth": None,
        "min_samples_split": 2,
        "min_samples_leaf": 2,
        "max_features": 1.0,
        "random_state": 42,
        "n_jobs": -1,
    }


def test_target_is_never_selected_as_a_predictor() -> None:
    frame = _model_frame(["2024-01-01"], [10.0], [8.0])

    predictors = select_predictor_columns(frame)

    assert predictors == get_feature_names()
    assert "aqi_next_day" not in predictors
    with pytest.raises(ValueError, match="Forbidden model predictors"):
        build_random_forest_pipeline(["aqi_next_day"])


def test_missing_targets_are_excluded_and_predictions_are_finite() -> None:
    training = _training_frame()
    model = train_random_forest(training, ["aqi_current_day", "aqi_lag_1d"])
    validation = pd.DataFrame(
        {
            "station_id": ["validation-a", "validation-b"],
            "date": pd.date_range("2024-01-01", periods=2, freq="D"),
            "aqi_current_day": [np.nan, 25.0],
            "aqi_lag_1d": [4.0, np.nan],
            "aqi_next_day": [24.0, 26.0],
        }
    )

    predictions = predict_partition(
        model, validation, ["aqi_current_day", "aqi_lag_1d"]
    )

    assert np.isfinite(predictions["predicted_aqi"]).all()
    assert predictions["station_id"].tolist() == ["validation-a", "validation-b"]
    assert predictions["date"].tolist() == validation["date"].tolist()
    assert predictions.columns.tolist() == [
        "station_id",
        "date",
        "actual_aqi",
        "predicted_aqi",
        "aqi_current_day",
    ]


def test_metrics_and_empty_evaluation_are_handled() -> None:
    metrics = calculate_metrics([10, 20, 30], [12, 18, 33])

    assert metrics["mae"] == pytest.approx(7 / 3)
    assert metrics["rmse"] == pytest.approx(math.sqrt(17 / 3))
    assert metrics["r2"] == pytest.approx(0.915)
    assert calculate_metrics([], []) == {"mae": None, "rmse": None, "r2": None}

    model = train_random_forest(_training_frame(), ["aqi_current_day", "aqi_lag_1d"])
    empty_partition = pd.DataFrame(
        {
            "station_id": pd.Series(dtype="string"),
            "date": pd.Series(dtype="datetime64[ns]"),
            "aqi_current_day": pd.Series(dtype="float64"),
            "aqi_lag_1d": pd.Series(dtype="float64"),
            "aqi_next_day": pd.Series(dtype="float64"),
        }
    )
    predictions = predict_partition(
        model, empty_partition, ["aqi_current_day", "aqi_lag_1d"]
    )
    assert predictions.empty


def test_feature_importance_is_ranked_highest_first() -> None:
    training = _training_frame().dropna(subset=["aqi_next_day"])
    training["aqi_current_day"] = [0.0, 1.0, 2.0]
    training["aqi_lag_1d"] = [1.0, 0.0, 1.0]
    training["aqi_next_day"] = [10.0, 100.0, 10.0]
    model = train_random_forest(training, ["aqi_current_day", "aqi_lag_1d"])

    importance = feature_importance_records(
        model, ["aqi_current_day", "aqi_lag_1d"]
    )

    assert [record["rank"] for record in importance] == [1, 2]
    assert importance[0]["importance"] >= importance[1]["importance"]
    assert {record["feature"] for record in importance} == {
        "aqi_current_day",
        "aqi_lag_1d",
    }


def test_run_matches_baseline_and_linear_regression_cohorts(tmp_path) -> None:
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
    run_baseline(
        dataset_path=dataset_path,
        audit_path=audit_path,
        results_path=baseline_results,
        validation_predictions_path=baseline_validation,
        test_predictions_path=baseline_test,
    )
    linear_results = tmp_path / "linear_regression_results.json"
    linear_validation = tmp_path / "linear_validation.parquet"
    linear_test = tmp_path / "linear_test.parquet"
    run_linear_regression(
        dataset_path=dataset_path,
        audit_path=audit_path,
        baseline_results_path=baseline_results,
        results_path=linear_results,
        validation_predictions_path=linear_validation,
        test_predictions_path=linear_test,
        baseline_validation_predictions_path=baseline_validation,
        baseline_test_predictions_path=baseline_test,
    )

    results_path = tmp_path / "random_forest_results.json"
    importance_path = tmp_path / "feature_importance.json"
    validation_output = tmp_path / "random_forest_validation.parquet"
    test_output = tmp_path / "random_forest_test.parquet"
    report = run_random_forest(
        dataset_path=dataset_path,
        audit_path=audit_path,
        baseline_results_path=baseline_results,
        linear_regression_results_path=linear_results,
        results_path=results_path,
        feature_importance_path=importance_path,
        validation_predictions_path=validation_output,
        test_predictions_path=test_output,
        baseline_validation_predictions_path=baseline_validation,
        baseline_test_predictions_path=baseline_test,
        linear_regression_validation_predictions_path=linear_validation,
        linear_regression_test_predictions_path=linear_test,
    )

    random_validation = pd.read_parquet(validation_output)
    baseline_validation_frame = pd.read_parquet(baseline_validation)
    linear_validation_frame = pd.read_parquet(linear_validation)
    assert random_validation["station_id"].tolist() == ["station-1"]
    assert random_validation["date"].tolist() == linear_validation_frame["date"].tolist()
    assert random_validation["date"].tolist() == baseline_validation_frame["date"].tolist()
    assert report["evaluations"]["validation"]["identical_cohort_comparison"][
        "prediction_keys_match_all_models"
    ]
    assert len(report["top_10_feature_importances"]) == 10
    saved_importance = json.loads(importance_path.read_text(encoding="utf-8"))
    scores = [item["importance"] for item in saved_importance["features"]]
    assert scores == sorted(scores, reverse=True)
    assert results_path.is_file()
    assert test_output.is_file()
