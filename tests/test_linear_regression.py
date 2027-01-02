"""Tests for the first Linear Regression forecasting model."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.features.build_features import get_feature_names
from src.models.baseline import run_baseline
from src.models.linear_regression import (
    calculate_metrics,
    predict_partition,
    run_linear_regression,
    select_predictor_columns,
    train_linear_regression,
)
from src.models.prepare_data import partition_dataset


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


def test_linear_regression_trains_and_imputes_missing_predictors_from_train_only() -> None:
    training = pd.DataFrame(
        {
            "station_id": ["a", "b", "c", "d"],
            "date": pd.date_range("2018-01-01", periods=4, freq="D"),
            "aqi_current_day": [1.0, 3.0, np.nan, 1000.0],
            "aqi_lag_1d": [2.0, np.nan, 6.0, 9999.0],
            "aqi_next_day": [10.0, 20.0, 30.0, np.nan],
        }
    )

    model = train_linear_regression(
        training, ["aqi_current_day", "aqi_lag_1d"]
    )

    assert isinstance(model, Pipeline)
    imputer = model.named_steps["preprocessor"].named_transformers_[
        "numerical"
    ].named_steps["imputer"]
    scaler = model.named_steps["preprocessor"].named_transformers_[
        "numerical"
    ].named_steps["scaler"]
    assert imputer.statistics_.tolist() == [2.0, 4.0]
    assert scaler.mean_.tolist() == [2.0, 4.0]


def test_predictors_exclude_target_identifiers_and_metadata() -> None:
    dataset = _model_frame(
        ["2024-01-01"], [10.0], [8.0]
    ).assign(
        station_name="Station",
        agency="CPCB",
        target_status="valid",
    )

    predictors = select_predictor_columns(dataset)

    assert "aqi_next_day" not in predictors
    assert "station_id" not in predictors
    assert "station_name" not in predictors
    assert "agency" not in predictors
    assert "target_status" not in predictors
    assert "aqi_current_day" in predictors


def test_training_excludes_missing_targets_and_predictions_are_finite() -> None:
    training = pd.DataFrame(
        {
            "station_id": ["a", "b", "c"],
            "date": pd.date_range("2018-01-01", periods=3, freq="D"),
            "aqi_current_day": [10.0, 20.0, 1000.0],
            "aqi_next_day": [11.0, 21.0, np.nan],
        }
    )
    model = train_linear_regression(training, ["aqi_current_day"])
    imputer = model.named_steps["preprocessor"].named_transformers_[
        "numerical"
    ].named_steps["imputer"]
    validation = pd.DataFrame(
        {
            "station_id": ["val-a", "val-b"],
            "date": pd.date_range("2024-01-01", periods=2, freq="D"),
            "aqi_current_day": [np.nan, 25.0],
            "aqi_next_day": [24.0, 26.0],
        }
    )

    predictions = predict_partition(model, validation, ["aqi_current_day"])

    assert imputer.statistics_.tolist() == [15.0]
    assert np.isfinite(predictions["predicted_aqi"]).all()
    assert predictions["station_id"].tolist() == ["val-a", "val-b"]
    assert predictions["date"].tolist() == validation["date"].tolist()


def test_metrics_are_calculated_correctly_and_empty_partitions_are_supported() -> None:
    metrics = calculate_metrics([10, 20, 30], [12, 18, 33])

    assert metrics["mae"] == pytest.approx(7 / 3)
    assert metrics["rmse"] == pytest.approx(math.sqrt(17 / 3))
    assert metrics["r2"] == pytest.approx(0.915)
    assert calculate_metrics([], []) == {"mae": None, "rmse": None, "r2": None}
    assert calculate_metrics([1], [1])["r2"] is None


def test_empty_prediction_partition_returns_empty_predictions() -> None:
    training = pd.DataFrame(
        {
            "aqi_current_day": [10.0, 20.0],
            "aqi_next_day": [11.0, 21.0],
        }
    )
    model = train_linear_regression(training, ["aqi_current_day"])
    empty_partition = pd.DataFrame(
        {
            "station_id": pd.Series(dtype="string"),
            "date": pd.Series(dtype="datetime64[ns]"),
            "aqi_current_day": pd.Series(dtype="float64"),
            "aqi_next_day": pd.Series(dtype="float64"),
        }
    )

    predictions = predict_partition(model, empty_partition, ["aqi_current_day"])

    assert predictions.empty
    assert predictions.columns.tolist() == [
        "station_id",
        "date",
        "actual_aqi",
        "predicted_aqi",
        "aqi_current_day",
    ]


def test_run_writes_predictions_matching_persistence_cohort(tmp_path) -> None:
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
    baseline_results_path = tmp_path / "baseline_results.json"
    baseline_validation_path = tmp_path / "baseline_validation.parquet"
    baseline_test_path = tmp_path / "baseline_test.parquet"
    dataset.to_parquet(dataset_path, index=False, engine="pyarrow")
    _, audit = partition_dataset(dataset)
    audit["dataset"] = str(dataset_path)
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    run_baseline(
        dataset_path=dataset_path,
        audit_path=audit_path,
        results_path=baseline_results_path,
        validation_predictions_path=baseline_validation_path,
        test_predictions_path=baseline_test_path,
    )

    results_path = tmp_path / "linear_regression_results.json"
    validation_predictions_path = tmp_path / "linear_validation.parquet"
    test_predictions_path = tmp_path / "linear_test.parquet"
    report = run_linear_regression(
        dataset_path=dataset_path,
        audit_path=audit_path,
        baseline_results_path=baseline_results_path,
        results_path=results_path,
        validation_predictions_path=validation_predictions_path,
        test_predictions_path=test_predictions_path,
        baseline_validation_predictions_path=baseline_validation_path,
        baseline_test_predictions_path=baseline_test_path,
    )

    validation = pd.read_parquet(validation_predictions_path)
    test = pd.read_parquet(test_predictions_path)
    validation_evaluation = report["evaluations"]["validation"]
    assert len(validation) == 1
    assert len(test) == 2
    assert {"station_id", "date", "actual_aqi", "predicted_aqi", "aqi_current_day"} <= set(
        validation.columns
    )
    assert validation["station_id"].tolist() == ["station-1"]
    assert report["row_counts"]["training"]["valid_target_rows"] == 3
    assert validation_evaluation["full_model_evaluation"]["evaluated_rows"] == 2
    assert (
        validation_evaluation["persistence_comparison_identical_cohort"][
            "evaluated_rows"
        ]
        == 1
    )
    assert (
        validation_evaluation["persistence_comparison_identical_cohort"][
            "prediction_keys_match_baseline"
        ]
        is True
    )
    assert results_path.is_file()
    assert report["predictor_columns"]
    assert "aqi_next_day" not in report["predictor_columns"]
