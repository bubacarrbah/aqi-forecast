"""Tests for chronological 41-feature XGBoost hyperparameter tuning."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBRegressor

from src.evaluation.tune_xgboost import (
    PREDICTOR_COLUMNS,
    SEARCH_SPACE,
    _compare_prediction_frames,
    _fit_early_stopped_candidate,
    _prediction_frame,
    _regression_metrics,
    _validate_feature_order,
    build_temporal_folds,
    run_tuning,
    sample_hyperparameters,
)
from src.features.build_features import get_feature_names
from src.features.experimental_features import EXPERIMENTAL_FEATURE_NAMES


def _synthetic_dataset() -> pd.DataFrame:
    dates = [
        "2018-01-01",
        "2020-12-30",
        "2020-12-31",
        "2021-01-01",
        "2021-12-30",
        "2021-12-31",
        "2022-01-01",
        "2022-12-30",
        "2022-12-31",
        "2023-01-01",
        "2023-12-31",
        "2024-01-01",
        "2024-12-31",
        "2025-01-01",
        "2026-01-01",
    ]
    rows = []
    for day_index, date in enumerate(dates):
        for station_index, station_id in enumerate(("station-a", "station-b")):
            row = {
                "station_id": station_id,
                "date": pd.Timestamp(date, tz="Asia/Kolkata"),
                "aqi_next_day": float(50 + day_index * 7 + station_index * 13),
            }
            for feature_index, feature in enumerate(PREDICTOR_COLUMNS):
                row[feature] = float(
                    feature_index * 0.1 + day_index * 1.7 + station_index
                )
            row["aqi_current_day"] = (
                np.nan
                if date == "2024-01-01" and station_id == "station-b"
                else float(40 + day_index * 5 + station_index * 9)
            )
            if date == "2023-12-31" and station_id == "station-b":
                row["aqi_next_day"] = 500.0
            if date == "2024-12-31" and station_id == "station-a":
                row["aqi_next_day"] = 500.0
            row["pm25_change_1d"] = np.nan if station_index else row[
                "pm25_change_1d"
            ]
            rows.append(row)
    return pd.DataFrame(rows)


def test_predictor_order_is_exact_and_target_cannot_be_selected() -> None:
    assert PREDICTOR_COLUMNS == tuple(
        [*get_feature_names(), *EXPERIMENTAL_FEATURE_NAMES]
    )
    assert len(PREDICTOR_COLUMNS) == 41
    assert "aqi_next_day" not in PREDICTOR_COLUMNS
    _validate_feature_order(PREDICTOR_COLUMNS)
    with pytest.raises(ValueError, match="exact 41-feature"):
        _validate_feature_order([*PREDICTOR_COLUMNS[:-1], "aqi_next_day"])


def test_expanding_folds_obey_boundaries_purge_and_station_date_grouping() -> None:
    folds = build_temporal_folds(_synthetic_dataset().query("date.dt.year <= 2023"))

    assert [fold.name for fold in folds] == ["fold_1", "fold_2", "fold_3"]
    expected = [
        ("2020-12-30", "2021-01-01", "2021-12-31"),
        ("2021-12-30", "2022-01-01", "2022-12-31"),
        ("2022-12-30", "2023-01-01", "2023-12-31"),
    ]
    for fold, (train_end, validation_start, validation_end) in zip(
        folds, expected, strict=True
    ):
        assert fold.train["date"].max().date().isoformat() == train_end
        assert fold.validation["date"].min().date().isoformat() == validation_start
        assert fold.validation["date"].max().date().isoformat() == validation_end
        assert (
            fold.train["date"].max() + pd.Timedelta(days=1)
            < fold.validation["date"].min() + pd.Timedelta(days=1)
        )
        train_keys = set(zip(fold.train.station_id, fold.train.date, strict=True))
        validation_keys = set(
            zip(fold.validation.station_id, fold.validation.date, strict=True)
        )
        assert train_keys.isdisjoint(validation_keys)
        assert set(fold.train.station_id) == {"station-a", "station-b"}
        assert set(fold.validation.station_id) == {"station-a", "station-b"}
        assert not fold.train["date"].isin(fold.validation["date"]).any()


def test_randomized_search_is_reproducible_and_within_declared_ranges() -> None:
    first = sample_hyperparameters(n_iter=32, random_state=918)
    second = sample_hyperparameters(n_iter=32, random_state=918)

    assert first == second
    assert len(first) == 32
    assert len({tuple(sorted(item.items())) for item in first}) == 32
    for candidate in first:
        assert set(candidate) == set(SEARCH_SPACE)
        assert all(candidate[key] in values for key, values in SEARCH_SPACE.items())
    with pytest.raises(ValueError, match="between 1 and 40"):
        sample_hyperparameters(41)


def test_early_stopping_uses_installed_xgboost_native_nan_api() -> None:
    data = _synthetic_dataset()
    data = data.loc[data.date.dt.year.le(2023)].copy()
    training = data.loc[data.date.dt.year.eq(2018)].iloc[:2].copy()
    validation = data.loc[
        data.date.eq(pd.Timestamp("2021-01-01", tz="Asia/Kolkata"))
    ].copy()
    assert len(training) == 2 and len(validation) == 2
    training.loc[training.index[0], "pm25_std_origin_day"] = np.nan
    candidate = {
        "max_depth": 3,
        "min_child_weight": 3,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1,
        "reg_alpha": 0,
        "gamma": 0,
    }

    model, best_rounds = _fit_early_stopped_candidate(
        training,
        validation,
        candidate,
        max_boosting_rounds=20,
        early_stopping_rounds=3,
    )

    assert isinstance(model, XGBRegressor)
    assert model.get_params()["early_stopping_rounds"] == 3
    assert model.get_params()["eval_metric"] == "mae"
    assert model.get_params()["n_estimators"] == 20
    assert best_rounds == model.best_iteration + 1
    assert 1 <= best_rounds <= 20
    assert np.isfinite(model.predict(validation[list(PREDICTOR_COLUMNS)])).all()


def test_metrics_are_pooled_without_unweighted_fold_averaging() -> None:
    pooled = _regression_metrics([10, 20, 30, 40], [12, 18, 31, 45])
    assert pooled["mae"] == pytest.approx(2.5)
    assert pooled["rmse"] == pytest.approx(np.sqrt(8.5))
    assert pooled["r2"] == pytest.approx(0.932)
    assert _regression_metrics([], []) == {
        "mae": None,
        "rmse": None,
        "r2": None,
    }


def test_comparison_models_use_identical_keys_and_persistence_subset() -> None:
    rows = pd.DataFrame(
        {
            "station_id": ["a", "b"],
            "date": pd.to_datetime(
                ["2021-01-01", "2021-01-01"], utc=True
            ).tz_convert("Asia/Kolkata"),
            "aqi_next_day": [100.0, 200.0],
            "aqi_current_day": [90.0, np.nan],
        }
    )
    full = _prediction_frame(rows, [110.0, 190.0], model_name="xgb")
    forest = _prediction_frame(rows, [105.0, 205.0], model_name="rf")
    persistence_rows = rows.loc[rows.aqi_current_day.notna()]
    persistence = _prediction_frame(
        persistence_rows,
        persistence_rows.aqi_current_day,
        model_name="persistence",
    )

    report, _ = _compare_prediction_frames(
        {
            "tuned_xgboost": full,
            "experimental_random_forest": forest,
            "persistence": persistence,
        },
        cohort_name="synthetic",
    )

    shared = report["shared_persistence_eligible_cohort"]
    assert shared["evaluated_observations"] == 1
    assert shared["excluded_missing_current_aqi"] == 1
    assert shared["models"]["persistence"]["metrics"]["mae"] == 10.0
    assert (
        report["full_valid_target_cohort"]["persistence"]["coverage_percent"]
        == 50.0
    )
    with pytest.raises(ValueError, match="mismatching station/date keys"):
        _compare_prediction_frames(
            {
                "tuned_xgboost": full,
                "experimental_random_forest": forest.iloc[:1],
            },
            cohort_name="mismatch",
        )


def test_run_uses_only_cv_then_2024_and_writes_separate_artifacts(
    tmp_path, monkeypatch
) -> None:
    import src.evaluation.tune_xgboost as tuner
    import src.models.random_forest as random_forest_module
    import src.models.xgboost_model as xgboost_module

    dataset = _synthetic_dataset()
    dataset_path = tmp_path / "experimental.parquet"
    dataset.to_parquet(dataset_path, index=False)
    valid_2024 = dataset.loc[dataset.date.dt.year.eq(2024)].copy()
    fixed_xgb_path = tmp_path / "fixed_xgb.parquet"
    baseline_rf_path = tmp_path / "baseline_rf.parquet"
    linear_path = tmp_path / "linear.parquet"
    persistence_path = tmp_path / "persistence.parquet"
    for path, model_name, offset in (
        (fixed_xgb_path, "fixed_xgb", 1.0),
        (baseline_rf_path, "baseline_rf", -1.0),
        (linear_path, "linear", 2.0),
    ):
        predictions = _prediction_frame(
            valid_2024,
            valid_2024.aqi_next_day + offset,
            model_name=model_name,
        )
        predictions.drop(columns="model").to_parquet(path, index=False)
    persistence = _prediction_frame(
        valid_2024.loc[valid_2024.aqi_current_day.notna()],
        valid_2024.loc[valid_2024.aqi_current_day.notna(), "aqi_current_day"],
        model_name="persistence",
    )
    persistence = persistence.rename(
        columns={
            "actual_aqi": "aqi_next_day",
            "predicted_aqi": "prediction",
        }
    )
    persistence.drop(columns="model").to_parquet(persistence_path, index=False)

    small_xgb_parameters = {
        **tuner.FIXED_XGBOOST_PARAMETERS,
        "n_estimators": 4,
        "n_jobs": 1,
    }
    monkeypatch.setattr(tuner, "FIXED_XGBOOST_PARAMETERS", small_xgb_parameters)
    monkeypatch.setattr(xgboost_module, "MODEL_PARAMETERS", small_xgb_parameters)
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
    original_loader = tuner._load_date_range
    loaded_periods = []

    def tracking_loader(path, *, start, end_exclusive):
        loaded_periods.append((start, end_exclusive))
        return original_loader(path, start=start, end_exclusive=end_exclusive)

    monkeypatch.setattr(tuner, "_load_date_range", tracking_loader)
    results_path = tmp_path / "tuning.json"
    search_path = tmp_path / "search.csv"
    final_report_path = tmp_path / "final.json"
    prediction_path = tmp_path / "tuned.parquet"
    diagnostics_path = tmp_path / "diagnostics"
    tuning_report, final_report = run_tuning(
        dataset_path=dataset_path,
        fixed_xgboost_predictions_path=fixed_xgb_path,
        baseline_rf_predictions_path=baseline_rf_path,
        linear_predictions_path=linear_path,
        persistence_predictions_path=persistence_path,
        results_path=results_path,
        search_results_path=search_path,
        final_results_path=final_report_path,
        predictions_path=prediction_path,
        diagnostics_directory=diagnostics_path,
        search_iterations=1,
        search_seed=42,
        max_boosting_rounds=12,
        early_stopping_rounds=3,
    )

    assert loaded_periods == [
        ("2018-01-01", "2024-01-01"),
        ("2024-01-01", "2025-01-01"),
    ]
    assert tuning_report["2024_used_for_candidate_selection"] is False
    assert tuning_report["2025_or_2026_loaded"] is False
    assert tuning_report["selected_candidate"]["final_boosting_rounds"] >= 1
    assert tuning_report["feature_set"]["count"] == 41
    assert len(pd.read_csv(search_path)) == 1
    assert final_report["2024_previously_examined"] is True
    assert final_report["shared_all_models_cohort"]["evaluated_rows"] == 3
    saved_predictions = pd.read_parquet(prediction_path)
    assert len(saved_predictions) == 4
    assert saved_predictions.columns.tolist() == [
        "station_id",
        "date",
        "target_date",
        "actual_aqi",
        "predicted_aqi",
        "aqi_current_day",
    ]
    assert (
        saved_predictions["target_date"]
        == saved_predictions["date"] + pd.Timedelta(days=1)
    ).all()
    assert results_path.is_file() and final_report_path.is_file()
    assert len(list(diagnostics_path.iterdir())) == 10


def test_existing_output_collision_is_refused_without_modification(tmp_path) -> None:
    existing = tmp_path / "protected.json"
    existing.write_text("protected", encoding="utf-8")

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_tuning(
            results_path=existing,
            search_results_path=tmp_path / "search.csv",
            final_results_path=tmp_path / "final.json",
            predictions_path=tmp_path / "predictions.parquet",
            diagnostics_directory=tmp_path / "diagnostics",
        )

    assert existing.read_text(encoding="utf-8") == "protected"
