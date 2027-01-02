"""Tests for chronological residual-target AQI forecasting."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import src.evaluation.residual_learning as residual
from src.evaluation.tune_xgboost import PREDICTOR_COLUMNS


def _synthetic_dataset() -> pd.DataFrame:
    dates = (
        "2018-01-01",
        "2020-12-30",
        "2021-01-01",
        "2021-12-30",
        "2022-01-01",
        "2022-12-30",
        "2023-01-01",
        "2023-12-30",
        "2024-01-01",
        "2024-12-30",
    )
    rows = []
    for day_index, date in enumerate(dates):
        for station_index, station in enumerate(("A", "B", "C")):
            actual = float(30 + day_index * 8 + station_index * 100)
            current = (
                np.nan
                if station == "C"
                and date.startswith(("2021", "2024"))
                and date.endswith("01-01")
                else actual - 10 - station_index * 2
            )
            row = {
                "station_id": station,
                "date": pd.Timestamp(date, tz="Asia/Kolkata"),
                "aqi_next_day": actual,
                "aqi_current_day": current,
            }
            for feature_index, feature in enumerate(PREDICTOR_COLUMNS):
                row[feature] = float(
                    feature_index * 0.2 + day_index * 1.1 + station_index
                )
            row["aqi_current_day"] = current
            rows.append(row)
    return pd.DataFrame(rows)


def test_residual_formula_reconstruction_and_missing_current_remain_missing() -> None:
    data = _synthetic_dataset().iloc[:3].copy()
    data.loc[data.index[2], "aqi_current_day"] = np.nan
    prepared = residual._with_residual_target(data)
    parameters = {
        "n_estimators": 3,
        "max_depth": 2,
        "min_child_weight": 1,
        "learning_rate": 0.1,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "reg_lambda": 1.0,
        "reg_alpha": 0.0,
        "gamma": 0.0,
        "objective": "reg:squarederror",
        "eval_metric": "mae",
        "tree_method": "hist",
        "random_state": 42,
        "n_jobs": 1,
    }
    model = residual._fit_residual_model(prepared, parameters)
    predicted_change, predicted_aqi = residual._predict_residual_model(
        model,
        prepared,
    )

    assert prepared.loc[0, residual.RESIDUAL_COLUMN] == pytest.approx(10.0)
    assert prepared.loc[1, residual.RESIDUAL_COLUMN] == pytest.approx(12.0)
    assert pd.isna(prepared.loc[2, residual.RESIDUAL_COLUMN])
    assert predicted_change[:2].shape == (2,)
    assert predicted_aqi[:2] == pytest.approx(
        prepared.loc[:1, "aqi_current_day"].to_numpy() + predicted_change[:2]
    )
    assert np.isnan(predicted_change[2])
    assert np.isnan(predicted_aqi[2])


def test_target_is_not_in_predictors_and_exact_41_feature_order_is_preserved() -> None:
    residual._validate_predictors()
    assert len(PREDICTOR_COLUMNS) == 41
    assert "aqi_next_day" not in PREDICTOR_COLUMNS
    assert residual.CURRENT_AQI_COLUMN in PREDICTOR_COLUMNS


def test_metrics_report_bias_and_empty_input() -> None:
    metrics = residual._metric_summary([100, 200, 300], [110, 180, 290])
    assert metrics["mae"] == pytest.approx(13.3333333333)
    assert metrics["rmse"] == pytest.approx(np.sqrt(200))
    assert metrics["mean_signed_error"] == pytest.approx(-6.6666666667)
    assert residual._metric_summary([], []) == {
        "evaluated_rows": 0,
        "mae": None,
        "rmse": None,
        "r2": None,
        "mean_signed_error": None,
    }


def test_common_cohort_and_missing_current_coverage_are_explicit() -> None:
    frame = pd.DataFrame(
        {
            "actual_aqi": [100.0, 200.0, 300.0],
            "aqi_current_day": [90.0, np.nan, 280.0],
            **{
                column: [99.0, 201.0, 301.0]
                for column in residual.MODEL_COLUMNS.values()
            },
        }
    )
    frame.loc[1, residual.RESIDUAL_AQI_PREDICTION] = np.nan
    frame.loc[1, residual.PERSISTENCE_PREDICTION] = np.nan

    report = residual._comparison_summary(frame)

    assert report["valid_target_rows"] == 3
    assert report["valid_current_day_aqi_rows"] == 2
    assert report["missing_current_day_aqi_rows"] == 1
    assert report["residual_model_coverage_percent"] == pytest.approx(200 / 3)
    assert report["full_valid_target_cohort"]["residual_xgboost"]["evaluated_rows"] == 2
    assert report["common_all_model_cohort"]["evaluated_rows"] == 2


def test_change_range_diagnostics_are_retrospective_and_grouped() -> None:
    frame = pd.DataFrame(
        {
            "actual_aqi": [100.0, 160.0, 350.0],
            "aqi_current_day": [80.0, 100.0, 100.0],
            "target_date": pd.to_datetime(
                ["2024-01-02", "2024-02-02", "2024-03-02"]
            ),
            "actual_category": ["Satisfactory", "Moderate", "Very Poor"],
            **{
                column: [100.0, 150.0, 300.0]
                for column in residual.MODEL_COLUMNS.values()
            },
        }
    )
    outcome = residual._with_outcomes(frame)

    assert outcome["actual_aqi_change"].tolist() == [20.0, 60.0, 250.0]
    assert outcome["target_month"].tolist() == [1, 2, 3]
    assert outcome["aqi_change_range"].astype(str).tolist() == [
        "(-20,20]",
        "(50,100]",
        "(200,inf)",
    ]
    table = residual._diagnostic_table(
        outcome,
        group_column="aqi_change_range",
        period="test",
        current_required=True,
    )
    assert set(table["cohort"]) == {
        "available_model_rows",
        "common_all_model_cohort",
    }


def test_end_to_end_cv_and_2024_outputs_preserve_missing_current_targets(
    tmp_path, monkeypatch
) -> None:
    dataset = _synthetic_dataset()
    dataset_path = tmp_path / "experimental.parquet"
    dataset.to_parquet(dataset_path, index=False)
    tuning_path = tmp_path / "tuning.json"
    tuning_path.write_text(
        json.dumps({"placeholder": True}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        residual,
        "_selected_model",
        lambda _report: (
            {
                "max_depth": 2,
                "min_child_weight": 1,
                "learning_rate": 0.1,
                "subsample": 1.0,
                "colsample_bytree": 1.0,
                "reg_lambda": 1.0,
                "reg_alpha": 0.0,
                "gamma": 0.0,
            },
            3,
            "candidate_03",
        ),
    )

    comparison_rows = []
    for fold, year in (("fold_1", 2021), ("fold_2", 2022), ("fold_3", 2023)):
        fold_rows = dataset.loc[dataset["date"].dt.year.eq(year)]
        for model, offset in (
            ("tuned_xgboost_candidate", -1.0),
            ("experimental_random_forest", 2.0),
        ):
            for row in fold_rows.itertuples(index=False):
                comparison_rows.append(
                    {
                        "fold": fold,
                        "station_id": row.station_id,
                        "date": row.date,
                        "actual_aqi": row.aqi_next_day,
                        "predicted_aqi": row.aqi_next_day + offset,
                        "model": model,
                        "candidate_id": (
                            "candidate_03"
                            if model == "tuned_xgboost_candidate"
                            else None
                        ),
                        "cohort": "full_valid_target_cohort",
                    }
                )
        for row in fold_rows.loc[fold_rows["aqi_current_day"].notna()].itertuples(
            index=False
        ):
            comparison_rows.append(
                {
                    "fold": fold,
                    "station_id": row.station_id,
                    "date": row.date,
                    "actual_aqi": row.aqi_next_day,
                    "predicted_aqi": row.aqi_current_day,
                    "model": "persistence",
                    "candidate_id": None,
                    "cohort": "full_valid_target_cohort",
                }
            )
    comparison_path = tmp_path / "cv_comparison.csv"
    pd.DataFrame(comparison_rows).to_csv(comparison_path, index=False)

    valid_2024 = dataset.loc[dataset["date"].dt.year.eq(2024)].copy()
    tuned_2024 = valid_2024.loc[
        :, ["station_id", "date", "aqi_next_day", "aqi_current_day"]
    ].rename(columns={"aqi_next_day": "actual_aqi"})
    tuned_2024["predicted_aqi"] = tuned_2024["actual_aqi"] - 1.0
    tuned_path = tmp_path / "tuned_2024.parquet"
    tuned_2024.to_parquet(tuned_path, index=False)
    persistence_2024 = valid_2024.loc[
        valid_2024["aqi_current_day"].notna(),
        ["station_id", "date", "aqi_next_day", "aqi_current_day"],
    ].rename(columns={"aqi_next_day": "actual_aqi"})
    persistence_2024["prediction"] = persistence_2024["aqi_current_day"]
    persistence_path = tmp_path / "persistence_2024.parquet"
    persistence_2024.to_parquet(persistence_path, index=False)

    class FakeForest:
        def predict(self, frame):
            return np.full(len(frame), 100.0)

    monkeypatch.setattr(
        residual,
        "train_random_forest",
        lambda *_args: FakeForest(),
    )
    report_path = tmp_path / "residual.json"
    cv_output = tmp_path / "residual_cv.parquet"
    validation_output = tmp_path / "residual_2024.parquet"
    diagnostic_directory = tmp_path / "diagnostics"
    report = residual.run_residual_learning(
        dataset_path=dataset_path,
        tuning_report_path=tuning_path,
        cv_comparison_path=comparison_path,
        tuned_2024_predictions_path=tuned_path,
        persistence_2024_predictions_path=persistence_path,
        report_path=report_path,
        cv_predictions_path=cv_output,
        validation_predictions_path=validation_output,
        diagnostics_directory=diagnostic_directory,
    )

    cv_predictions = pd.read_parquet(cv_output)
    validation_predictions = pd.read_parquet(validation_output)
    assert report["scope"]["no_2025_or_2026_origin_rows_loaded"] is True
    assert report["residual_definition"]["observations_with_missing_current_aqi_are_not_imputed"]
    assert cv_predictions["fold"].nunique() == 3
    assert cv_predictions["residual_xgboost_prediction"].isna().sum() == 1
    assert validation_predictions["residual_xgboost_prediction"].isna().sum() == 1
    assert validation_predictions["aqi_change_next_day"].isna().sum() == 1
    assert np.allclose(
        validation_predictions.loc[
            validation_predictions["aqi_current_day"].notna(),
            "residual_xgboost_prediction",
        ],
        validation_predictions.loc[
            validation_predictions["aqi_current_day"].notna(),
            "aqi_current_day",
        ]
        + validation_predictions.loc[
            validation_predictions["aqi_current_day"].notna(),
            "predicted_aqi_change",
        ],
    )
    assert (diagnostic_directory / "2024_aqi_change_range_performance.csv").is_file()
    assert report_path.is_file()
