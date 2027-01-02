"""Tests for the Ridge Regression AQI forecasting benchmark."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.features.build_features import get_feature_names
from src.models.baseline import evaluate_persistence
from src.models.prepare_data import partition_dataset
from src.models.ridge_regression import (
    PREDICTION_COLUMNS,
    build_ridge_regression_pipeline,
    run_ridge_regression,
    train_ridge_regression,
)


def _training_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "station_id": ["a", "b", "c", "d"],
            "date": pd.date_range("2018-01-01", periods=4, freq="D"),
            "aqi_current_day": [10.0, 20.0, np.nan, 1000.0],
            "aqi_lag_1d": [2.0, np.nan, 6.0, 9999.0],
            "aqi_next_day": [11.0, 21.0, 31.0, np.nan],
        }
    )


def _model_frame() -> pd.DataFrame:
    dates = [
        "2018-01-01",
        "2018-01-02",
        "2018-01-03",
        "2018-01-04",
        "2024-01-01",
        "2024-01-02",
        "2024-01-03",
        "2024-01-04",
        "2025-01-01",
        "2025-01-02",
        "2026-01-01",
    ]
    targets = [10.0, 20.0, 30.0, None, 40.0, 50.0, 60.0, None, 500.0, 510.0, 600.0]
    current = [8.0, 18.0, 28.0, 1000.0, 38.0, None, 58.0, 68.0, 480.0, 490.0, 590.0]
    frame = pd.DataFrame(
        {
            "station_id": [f"station-{index % 2}" for index in range(len(dates))],
            "date": pd.to_datetime(dates),
            "aqi_next_day": targets,
        }
    )
    for feature_index, feature in enumerate(get_feature_names()):
        frame[feature] = [
            float(feature_index + row_index + 1)
            for row_index in range(len(dates))
        ]
    frame["aqi_current_day"] = current
    frame.loc[5, "pm25_mean_origin_day"] = np.nan
    frame.loc[8:, list(get_feature_names())] = 1000000.0
    frame.loc[8:, "aqi_next_day"] = [500.0, 510.0, 600.0]
    return frame


def test_pipeline_uses_training_fitted_median_imputation_and_scaling() -> None:
    model = train_ridge_regression(
        _training_frame(), ["aqi_current_day", "aqi_lag_1d"], alpha=2.5
    )

    assert isinstance(model, Pipeline)
    assert isinstance(model.named_steps["regressor"], Ridge)
    assert model.named_steps["regressor"].alpha == 2.5
    numerical = model.named_steps["preprocessor"].named_transformers_["numerical"]
    imputer = numerical.named_steps["imputer"]
    scaler = numerical.named_steps["scaler"]
    assert imputer.statistics_.tolist() == [15.0, 4.0]
    assert scaler.mean_.tolist() == [15.0, 4.0]


def test_target_is_excluded_from_predictors_and_rejected_by_pipeline() -> None:
    predictors = get_feature_names()

    assert "aqi_next_day" not in predictors
    assert "station_id" not in predictors
    assert "date" not in predictors
    with pytest.raises(ValueError, match="Forbidden model predictors"):
        build_ridge_regression_pipeline(["aqi_next_day"])


def test_missing_targets_are_excluded_and_missing_predictors_are_imputed() -> None:
    training = _training_frame()
    model = train_ridge_regression(
        training, ["aqi_current_day", "aqi_lag_1d"]
    )
    validation = pd.DataFrame(
        {
            "station_id": ["validation-a", "validation-b"],
            "date": pd.date_range("2024-01-01", periods=2, freq="D"),
            "aqi_current_day": [np.nan, 25.0],
            "aqi_lag_1d": [4.0, np.nan],
            "aqi_next_day": [24.0, 26.0],
        }
    )

    predictions = model.predict(validation[["aqi_current_day", "aqi_lag_1d"]])

    assert np.isfinite(predictions).all()
    imputer = model.named_steps["preprocessor"].named_transformers_[
        "numerical"
    ].named_steps["imputer"]
    assert imputer.statistics_.tolist() == [15.0, 4.0]


def test_no_valid_training_targets_and_invalid_alpha_are_rejected() -> None:
    all_missing = _training_frame().assign(aqi_next_day=np.nan)

    with pytest.raises(ValueError, match="no finite next-day AQI targets"):
        train_ridge_regression(all_missing, ["aqi_current_day"])
    with pytest.raises(ValueError, match="alpha"):
        build_ridge_regression_pipeline(["aqi_current_day"], alpha=-1.0)


def test_run_uses_2024_cohort_and_writes_matching_predictions(tmp_path) -> None:
    dataset = _model_frame()
    dataset_path = tmp_path / "forecasting_dataset.parquet"
    dataset.to_parquet(dataset_path, index=False, engine="pyarrow")
    partitions, _ = partition_dataset(dataset)
    persistence, _ = evaluate_persistence(partitions["validation"])
    prediction_paths: dict[str, object] = {}
    prediction_paths["persistence"] = tmp_path / "persistence_validation.parquet"
    persistence.to_parquet(prediction_paths["persistence"], index=False)
    for model_name, offset in (
        ("linear_regression", 1.0),
        ("random_forest", 2.0),
        ("xgboost", 3.0),
    ):
        model_predictions = persistence[
            ["station_id", "date", "aqi_next_day", "aqi_current_day"]
        ].rename(
            columns={
                "aqi_next_day": "actual_aqi",
            }
        )
        model_predictions["predicted_aqi"] = (
            model_predictions["actual_aqi"] + offset
        )
        path = tmp_path / f"{model_name}_validation.parquet"
        model_predictions.to_parquet(path, index=False)
        prediction_paths[model_name] = path

    results_path = tmp_path / "ridge_results.json"
    output_path = tmp_path / "ridge_validation.parquet"
    report = run_ridge_regression(
        dataset_path=dataset_path,
        results_path=results_path,
        validation_predictions_path=output_path,
        alpha=1.0,
        validation_prediction_paths=prediction_paths,
    )

    predictions = pd.read_parquet(output_path)
    validation = report["evaluations"]["validation"]
    full_cohort = validation["full_valid_target_cohort"]
    common_cohort = validation["persistence_comparison_identical_cohort"]
    assert report["predictor_columns"] == get_feature_names()
    assert "aqi_next_day" not in report["predictor_columns"]
    assert report["model_configuration"]["alpha"] == 1.0
    assert report["row_counts"]["training"]["valid_target_rows"] == 3
    assert report["row_counts"]["validation"]["valid_target_rows"] == 3
    assert report["date_ranges"]["training"]["start"] == "2018-01-01"
    assert report["date_ranges"]["training"]["end"] == "2018-01-03"
    assert report["date_ranges"]["validation"]["start"] == "2024-01-01"
    assert report["date_ranges"]["validation"]["end"] == "2024-01-03"
    assert full_cohort["evaluated_rows"] == 3
    assert common_cohort["evaluated_rows"] == 2
    assert common_cohort["evaluation_coverage_percent"] == pytest.approx(200 / 3)
    assert set(common_cohort["metrics_by_model"]) == {
        "persistence",
        "linear_regression",
        "random_forest",
        "xgboost",
        "ridge_regression",
    }
    assert common_cohort["prediction_keys_match_all_models"] is True
    assert predictions.columns.tolist() == list(PREDICTION_COLUMNS)
    assert predictions["date"].dt.year.eq(2024).all()
    assert predictions["station_id"].tolist() == ["station-0", "station-0"]
    assert np.isfinite(predictions["predicted_aqi"]).all()
    assert report["partition_usage"]["test_2025_used"] is False
    assert report["partition_usage"]["forward_2026_used"] is False
    assert report["partition_usage"]["validation_used_for_alpha_tuning"] is False
    assert results_path.is_file()


def test_saved_comparison_requires_matching_actuals_and_dates(tmp_path) -> None:
    dataset = _model_frame()
    dataset_path = tmp_path / "forecasting_dataset.parquet"
    dataset.to_parquet(dataset_path, index=False, engine="pyarrow")
    validation = partition_dataset(dataset)[0]["validation"]
    persistence, _ = evaluate_persistence(validation)
    paths: dict[str, object] = {}
    baseline_path = tmp_path / "baseline.parquet"
    persistence.to_parquet(baseline_path, index=False)
    paths["persistence"] = baseline_path
    for model_name in ("linear_regression", "random_forest", "xgboost"):
        predictions = persistence[
            ["station_id", "date", "aqi_next_day", "aqi_current_day"]
        ].rename(columns={"aqi_next_day": "actual_aqi"})
        predictions["predicted_aqi"] = predictions["actual_aqi"]
        if model_name == "xgboost":
            predictions.loc[0, "actual_aqi"] += 1
        path = tmp_path / f"{model_name}.parquet"
        predictions.to_parquet(path, index=False)
        paths[model_name] = path

    with pytest.raises(ValueError, match="actual AQI"):
        run_ridge_regression(
            dataset_path=dataset_path,
            results_path=tmp_path / "results.json",
            validation_predictions_path=tmp_path / "ridge.parquet",
            validation_prediction_paths=paths,
        )


def test_calculated_metric_conventions_match_project_utilities() -> None:
    from src.models.linear_regression import calculate_metrics

    metrics = calculate_metrics([10, 20, 30], [12, 18, 33])

    assert metrics["mae"] == pytest.approx(7 / 3)
    assert metrics["rmse"] == pytest.approx(math.sqrt(17 / 3))
    assert metrics["r2"] == pytest.approx(0.915)
