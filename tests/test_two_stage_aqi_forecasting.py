"""Tests for chronological category-assisted AQI forecasting."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import src.evaluation.two_stage_aqi_forecasting as two_stage
from src.evaluation.tune_xgboost import PREDICTOR_COLUMNS
from src.features.build_features import get_feature_names
from src.features.experimental_features import EXPERIMENTAL_FEATURE_NAMES


def _synthetic_dataset() -> pd.DataFrame:
    target_values = (25.0, 75.0, 150.0, 250.0, 350.0, 450.0)
    rows = []
    for year in range(2018, 2025):
        for date in (
            pd.Timestamp(f"{year}-01-01", tz="Asia/Kolkata"),
            pd.Timestamp(f"{year}-12-30", tz="Asia/Kolkata"),
            pd.Timestamp(f"{year}-12-31", tz="Asia/Kolkata"),
        ):
            for station_index, actual in enumerate(target_values):
                row = {
                    "station_id": f"station-{station_index}",
                    "date": date,
                    "aqi_next_day": actual,
                    "aqi_current_day": (
                        np.nan
                        if year >= 2021
                        and date.month == 1
                        and station_index == 0
                        else actual - 5
                    ),
                }
                for feature_index, feature in enumerate(PREDICTOR_COLUMNS):
                    row[feature] = float(
                        feature_index * 0.1
                        + date.day_of_year * 0.03
                        + year * 0.001
                        + station_index
                    )
                if year >= 2021 and date.month == 1 and station_index == 0:
                    row["aqi_current_day"] = np.nan
                if year == 2022 and date.month == 12 and station_index == 0:
                    row["pm25_std_origin_day"] = np.nan
                rows.append(row)
    return pd.DataFrame(rows)


def _small_classifier_parameters() -> dict[str, object]:
    return {
        "n_estimators": 3,
        "max_depth": 2,
        "min_child_weight": 1,
        "learning_rate": 0.1,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "reg_lambda": 1.0,
        "reg_alpha": 0.0,
        "gamma": 0.0,
        "objective": "multi:softprob",
        "eval_metric": "mlogloss",
        "num_class": 6,
        "tree_method": "hist",
        "random_state": 42,
        "n_jobs": 1,
    }


def test_feature_order_and_prediction_probabilities_exclude_target_categories() -> None:
    assert tuple(PREDICTOR_COLUMNS) == (
        *get_feature_names(),
        *EXPERIMENTAL_FEATURE_NAMES,
    )
    assert len(PREDICTOR_COLUMNS) == 41
    assert len(two_stage.REGRESSION_PREDICTORS) == 47
    assert not set(two_stage.REGRESSION_PREDICTORS) & {
        "aqi_next_day",
        "actual_category",
        "predicted_category",
        "station_id",
        "date",
    }
    assert two_stage.PROBABILITY_COLUMNS == (
        "probability_good",
        "probability_satisfactory",
        "probability_moderate",
        "probability_poor",
        "probability_very_poor",
        "probability_severe",
    )


def test_cpcb_category_edges_map_to_expected_labels() -> None:
    target = pd.Series([0, 50, 50.1, 100, 100.1, 200, 200.1, 300, 300.1, 400, 400.1, 500])
    assert two_stage._target_category_codes(target).tolist() == [
        0,
        0,
        1,
        1,
        2,
        2,
        3,
        3,
        4,
        4,
        5,
        5,
    ]
    with pytest.raises(ValueError, match="outside CPCB"):
        two_stage._target_category_codes(pd.Series([-1.0]))


def test_chronological_oof_probabilities_have_purged_dates_and_no_2018_rows() -> None:
    training = _synthetic_dataset().loc[
        lambda frame: frame["date"].dt.year.between(2018, 2022)
    ]
    oof, fold_reports, classifiers = (
        two_stage._chronological_oof_category_probabilities(
        training,
        _small_classifier_parameters(),
        )
    )

    assert set(oof["period"]) == {f"oof_{year}" for year in range(2019, 2023)}
    assert oof["date"].dt.year.min() == 2019
    assert not oof["date"].dt.year.eq(2018).any()
    assert len(fold_reports) == 4
    assert set(classifiers) == {2019, 2020, 2021, 2022}
    for fold in fold_reports:
        assert fold["training_target_date_precedes_validation_target_date"] is True
        assert pd.Timestamp(fold["training_origin_date_range"][1]) < pd.Timestamp(
            fold["validation_origin_date_range"][0]
        )
    probabilities = oof.loc[:, list(two_stage.PROBABILITY_COLUMNS)].to_numpy()
    assert np.isfinite(probabilities).all()
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)


def test_classifier_expands_missing_training_classes_to_fixed_probability_order() -> None:
    data = _synthetic_dataset()
    training = data.loc[
        data["date"].dt.year.eq(2018)
        & data["aqi_next_day"].isin([25.0, 450.0])
    ].copy()
    classifier = two_stage._fit_category_classifier(
        training,
        _small_classifier_parameters(),
    )
    probabilities, predicted_codes = two_stage._category_probabilities(
        classifier,
        training,
    )

    assert classifier.category_codes == (0, 5)
    assert probabilities.shape == (len(training), 6)
    assert np.all(probabilities[:, 1:5] == 0.0)
    assert np.isfinite(predicted_codes).all()
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)


def test_regression_and_classification_metrics_handle_severe_and_empty_groups() -> None:
    frame = pd.DataFrame(
        {
            "actual_aqi": [500.0, 450.0, 25.0, 75.0],
            "actual_category": ["Severe", "Severe", "Good", "Satisfactory"],
            "predicted_category": ["Very Poor", "Severe", "Good", "Moderate"],
        }
    )
    classification = two_stage._classification_metrics(frame)
    regression = two_stage._regression_metrics(
        [500.0, 450.0],
        [420.0, 470.0],
    )

    assert classification["observations"] == 4
    assert classification["accuracy"] == pytest.approx(0.5)
    assert classification["severe_recall"] == pytest.approx(0.5)
    assert classification["severe_precision"] == pytest.approx(1.0)
    assert len(classification["confusion_matrix"]) == 6
    assert regression["mae"] == pytest.approx(50.0)
    assert regression["mean_signed_error"] == pytest.approx(-30.0)
    assert two_stage._regression_metrics([], [])["mae"] is None


def test_model_cohorts_report_full_and_exact_shared_persistence_rows() -> None:
    frame = pd.DataFrame(
        {
            "actual_aqi": [100.0, 200.0],
            **{
                column: [99.0, 201.0]
                for column in two_stage.MODEL_COLUMNS.values()
            },
        }
    )
    frame.loc[1, two_stage.MODEL_COLUMNS["persistence"]] = np.nan

    summary = two_stage._cohort_regression_summary(frame)

    assert summary["full_valid_target_cohort"]["persistence"]["evaluated_rows"] == 1
    assert summary["shared_all_model_cohort"]["evaluated_rows"] == 1
    assert (
        summary["shared_all_model_cohort"]["models"][
            "two_stage_category_aware_regression"
        ]["mae"]
        == pytest.approx(1.0)
    )


def test_severe_regression_metrics_include_exact_shared_model_cohort() -> None:
    frame = pd.DataFrame(
        {
            "actual_aqi": [500.0, 500.0],
            "actual_category": ["Severe", "Severe"],
            **{
                column: [450.0, 420.0]
                for column in two_stage.MODEL_COLUMNS.values()
            },
        }
    )
    frame.loc[1, two_stage.MODEL_COLUMNS["persistence"]] = np.nan

    full = two_stage._severe_regression_metrics(
        frame,
        period="test",
        cohort="full_valid_target_cohort",
    )
    shared = two_stage._severe_regression_metrics(
        frame,
        period="test",
        cohort="shared_all_model_cohort",
    )

    assert full["valid_severe_targets"].eq(2).all()
    assert shared["valid_severe_targets"].eq(2).all()
    assert shared["cohort_severe_targets"].eq(1).all()
    assert shared["evaluated_rows"].eq(1).all()


def test_run_writes_separate_outputs_and_uses_only_chronological_cohorts(
    tmp_path, monkeypatch
) -> None:
    dataset = _synthetic_dataset()
    dataset_path = tmp_path / "experimental.parquet"
    dataset.to_parquet(dataset_path, index=False)
    tuning_path = tmp_path / "tuning.json"
    tuning_path.write_text(
        json.dumps(
            {
                "selected_candidate": {
                    "candidate_id": "candidate_03",
                    "hyperparameters": {
                        "max_depth": 2,
                        "min_child_weight": 1,
                        "learning_rate": 0.1,
                        "subsample": 1.0,
                        "colsample_bytree": 1.0,
                        "reg_lambda": 1.0,
                        "reg_alpha": 0.0,
                        "gamma": 0.0,
                    },
                    "final_boosting_rounds": 3,
                    "final_round_selection": (
                        "Median of fold-specific best boosting-round counts."
                    ),
                }
            }
        ),
        encoding="utf-8",
    )
    tuned_path = tmp_path / "tuned_2024.parquet"
    persistence_path = tmp_path / "persistence_2024.parquet"
    validation = dataset.loc[dataset["date"].dt.year.eq(2024)].copy()
    tuned = validation.loc[
        :, ["station_id", "date", "aqi_next_day", "aqi_current_day"]
    ].rename(
        columns={
            "aqi_next_day": "actual_aqi",
            "aqi_current_day": "aqi_current_day",
        }
    )
    tuned["predicted_aqi"] = tuned["actual_aqi"] - 2
    tuned["target_date"] = tuned["date"] + pd.Timedelta(days=1)
    tuned.to_parquet(tuned_path, index=False)
    persistence = validation.loc[
        validation["aqi_current_day"].notna(),
        ["station_id", "date", "aqi_next_day", "aqi_current_day"],
    ].rename(columns={"aqi_next_day": "actual_aqi"})
    persistence["prediction"] = persistence["aqi_current_day"]
    persistence.to_parquet(persistence_path, index=False)

    comparison_rows = []
    for fold_name, validation_year in (
        ("fold_1", 2021),
        ("fold_2", 2022),
        ("fold_3", 2023),
    ):
        rows = dataset.loc[
            dataset["date"].dt.year.eq(validation_year)
            & (dataset["date"].dt.day_of_year.isin([1, 364, 365]))
        ]
        for model_name, offset in (
            ("tuned_xgboost_candidate", -1.0),
            ("experimental_random_forest", 2.0),
        ):
            for record in rows.itertuples(index=False):
                comparison_rows.append(
                    {
                        "fold": fold_name,
                        "station_id": record.station_id,
                        "date": record.date,
                        "actual_aqi": record.aqi_next_day,
                        "predicted_aqi": record.aqi_next_day + offset,
                        "model": model_name,
                        "candidate_id": (
                            "candidate_03"
                            if model_name == "tuned_xgboost_candidate"
                            else None
                        ),
                        "cohort": "full_valid_target_cohort",
                    }
                )
        for record in rows.loc[rows["aqi_current_day"].notna()].itertuples(
            index=False
        ):
            comparison_rows.append(
                {
                    "fold": fold_name,
                    "station_id": record.station_id,
                    "date": record.date,
                    "actual_aqi": record.aqi_next_day,
                    "predicted_aqi": record.aqi_current_day,
                    "model": "persistence",
                    "candidate_id": None,
                    "cohort": "full_valid_target_cohort",
                }
            )
    comparison_path = tmp_path / "cv_comparison.csv"
    pd.DataFrame(comparison_rows).to_csv(comparison_path, index=False)

    class FakeForest:
        def predict(self, frame):
            return np.full(len(frame), 100.0)

    monkeypatch.setattr(two_stage, "train_random_forest", lambda *_args: FakeForest())
    report_path = tmp_path / "two_stage.json"
    cv_output = tmp_path / "cv_predictions.parquet"
    validation_output = tmp_path / "2024_predictions.parquet"
    diagnostics = tmp_path / "diagnostics"
    report = two_stage.run_two_stage_evaluation(
        dataset_path=dataset_path,
        tuning_report_path=tuning_path,
        cv_comparison_path=comparison_path,
        tuned_2024_predictions_path=tuned_path,
        persistence_2024_predictions_path=persistence_path,
        report_path=report_path,
        cv_predictions_path=cv_output,
        validation_predictions_path=validation_output,
        diagnostics_directory=diagnostics,
    )

    assert report["scope"]["training_period"] == "2018–2023 only"
    assert report["scope"]["no_2025_or_2026_origin_rows_loaded"] is True
    assert "2025-01-01" in report["scope"]["target_date_boundary_note"]
    assert report["selection_policy"]["selected_approach"] in {
        "two_stage_direct_regression",
        "two_stage_category_aware_regression",
    }
    assert (
        report["training_category_oof"][
            "first_origin_year_omitted_from_regression_training"
        ]
        == 2018
    )
    assert (
        report["training_category_oof"][
            "actual_target_categories_used_as_regression_predictors"
        ]
        is False
    )
    assert report_path.is_file() and cv_output.is_file() and validation_output.is_file()
    assert (diagnostics / "severe_regression_metrics.csv").is_file()
    cv_predictions = pd.read_parquet(cv_output)
    validation_predictions = pd.read_parquet(validation_output)
    assert set(cv_predictions["fold"]) == {"fold_1", "fold_2", "fold_3"}
    assert cv_predictions[
        two_stage.MODEL_COLUMNS["existing_tuned_xgboost"]
    ].notna().all()
    assert cv_predictions[
        two_stage.MODEL_COLUMNS["existing_experimental_random_forest"]
    ].notna().all()
    assert (
        cv_predictions[two_stage.MODEL_COLUMNS["persistence"]].notna().sum()
        < len(cv_predictions)
    )
    assert validation_predictions["date"].dt.year.eq(2024).all()
    assert len(validation_predictions) == len(validation)
    assert "actual_category" not in two_stage.REGRESSION_PREDICTORS
    assert report["final_2024_evaluation"]["validation_examined_for_selection"] is False
    assert (
        report["final_2024_evaluation"][
            "2024_previously_examined_in_project_evaluations"
        ]
        is True
    )
