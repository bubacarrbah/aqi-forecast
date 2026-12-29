"""Tune experimental-feature XGBoost with expanding-window AQI validation."""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import ParameterSampler
from xgboost import XGBRegressor

from src.evaluation.error_analysis import classify_aqi
from src.features.build_features import get_feature_names
from src.features.experimental_features import (
    DEFAULT_OUTPUT as DEFAULT_EXPERIMENTAL_DATASET,
    EXPERIMENTAL_FEATURE_NAMES,
)
from src.models.baseline import (
    DEFAULT_VALIDATION_PREDICTIONS as DEFAULT_PERSISTENCE_VALIDATION_PREDICTIONS,
)
from src.models.candidate_03 import FEATURE_NAMES as CANDIDATE_03_FEATURE_NAMES
from src.models.experimental_xgboost_evaluation import (
    DEFAULT_PREDICTIONS as DEFAULT_FIXED_XGBOOST_VALIDATION_PREDICTIONS,
)
from src.models.linear_regression import (
    DEFAULT_VALIDATION_PREDICTIONS as DEFAULT_LINEAR_VALIDATION_PREDICTIONS,
)
from src.models.random_forest import (
    DEFAULT_VALIDATION_PREDICTIONS as DEFAULT_RANDOM_FOREST_VALIDATION_PREDICTIONS,
    MODEL_PARAMETERS as RANDOM_FOREST_PARAMETERS,
    build_random_forest_pipeline,
    train_random_forest,
)
from src.models.xgboost_model import (
    MODEL_PARAMETERS as EXISTING_XGBOOST_PARAMETERS,
    build_xgboost_pipeline,
)


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = PROJECT_ROOT / "reports" / "xgboost_tuning_results.json"
DEFAULT_SEARCH_RESULTS = (
    PROJECT_ROOT / "reports" / "xgboost_tuning_search_results.csv"
)
DEFAULT_2024_RESULTS = (
    PROJECT_ROOT / "reports" / "xgboost_tuning_2024_evaluation.json"
)
DEFAULT_2024_PREDICTIONS = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "tuned_xgboost_2024_predictions.parquet"
)
DEFAULT_DIAGNOSTICS = (
    PROJECT_ROOT / "reports" / "diagnostics" / "xgboost_tuning"
)

TARGET_COLUMN = "aqi_next_day"
CURRENT_AQI_COLUMN = "aqi_current_day"
ACTUAL_COLUMN = "actual_aqi"
PREDICTION_COLUMN = "predicted_aqi"
KEY_COLUMNS = ("station_id", "date")
DATE_COLUMN = "date"
PREDICTION_COLUMNS = (
    "station_id",
    "date",
    "target_date",
    ACTUAL_COLUMN,
    PREDICTION_COLUMN,
    CURRENT_AQI_COLUMN,
)
PREDICTOR_COLUMNS = CANDIDATE_03_FEATURE_NAMES

SEARCH_SEED = 42
SEARCH_ITERATIONS = 32
MAX_BOOSTING_ROUNDS = 2_000
EARLY_STOPPING_ROUNDS = 100
EARLY_STOPPING_METRIC = "mae"
FIXED_XGBOOST_PARAMETERS = dict(EXISTING_XGBOOST_PARAMETERS)

SEARCH_SPACE: dict[str, list[float | int]] = {
    "max_depth": [3, 4, 5, 6, 7],
    "min_child_weight": [3, 5, 8, 12],
    "learning_rate": [0.02, 0.03, 0.05, 0.08],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.75, 0.9, 1.0],
    "reg_lambda": [1, 3, 5, 10],
    "reg_alpha": [0, 0.01, 0.1, 0.5, 1],
    "gamma": [0, 0.1, 0.3, 0.5, 1],
}

FOLD_SPECS = (
    {
        "fold": "fold_1",
        "train_start": "2018-01-01",
        "train_end": "2020-12-30",
        "validation_start": "2021-01-01",
        "validation_end": "2021-12-31",
    },
    {
        "fold": "fold_2",
        "train_start": "2018-01-01",
        "train_end": "2021-12-30",
        "validation_start": "2022-01-01",
        "validation_end": "2022-12-31",
    },
    {
        "fold": "fold_3",
        "train_start": "2018-01-01",
        "train_end": "2022-12-30",
        "validation_start": "2023-01-01",
        "validation_end": "2023-12-31",
    },
)

@dataclass(frozen=True)
class TemporalFold:
    """Calendar-date fold with a one-day target-date purge."""

    name: str
    train: pd.DataFrame
    validation: pd.DataFrame
    train_start: str
    train_end: str
    validation_start: str
    validation_end: str


def _validate_feature_order(feature_names: Sequence[str]) -> None:
    expected = [*get_feature_names(), *EXPERIMENTAL_FEATURE_NAMES]
    if list(feature_names) != expected or len(expected) != 41:
        raise ValueError("The experimental XGBoost predictors must be the exact 41-feature sequence.")
    forbidden = [
        name
        for name in feature_names
        if name == TARGET_COLUMN
        or "target" in name.lower()
        or "next_day" in name.lower()
        or name in {"station_id", "station_name", "agency", "date"}
    ]
    if forbidden:
        raise ValueError(f"Forbidden target or identifier predictors: {forbidden}")


def sample_hyperparameters(
    n_iter: int = SEARCH_ITERATIONS,
    random_state: int = SEARCH_SEED,
) -> list[dict[str, float | int]]:
    """Draw a reproducible, without-replacement set of candidate configurations."""
    if not 1 <= n_iter <= 40:
        raise ValueError("Search iterations must be between 1 and 40.")
    sampled = ParameterSampler(SEARCH_SPACE, n_iter=n_iter, random_state=random_state)
    return [dict(candidate) for candidate in sampled]


def _date_bound(value: str, dates: pd.Series) -> pd.Timestamp:
    return pd.Timestamp(value, tz=dates.dt.tz)


def _load_date_range(
    dataset_path: Path,
    *,
    start: str,
    end_exclusive: str,
) -> pd.DataFrame:
    """Read only the requested date interval and the permitted model columns."""
    if not Path(dataset_path).is_file():
        raise FileNotFoundError(f"Experimental forecasting dataset not found: {dataset_path}")
    columns = [
        *KEY_COLUMNS,
        TARGET_COLUMN,
        *PREDICTOR_COLUMNS,
    ]
    frame = pd.read_parquet(
        dataset_path,
        columns=columns,
        filters=[
            ("date", ">=", pd.Timestamp(start, tz="Asia/Kolkata")),
            ("date", "<", pd.Timestamp(end_exclusive, tz="Asia/Kolkata")),
        ],
        engine="pyarrow",
    )
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Experimental dataset is missing columns: {missing}")
    frame["station_id"] = frame["station_id"].astype("string")
    frame["date"] = pd.to_datetime(frame["date"], errors="raise").dt.normalize()
    if frame["station_id"].isna().any() or frame["date"].isna().any():
        raise ValueError("Experimental dataset contains missing station/date keys.")
    if frame.duplicated(list(KEY_COLUMNS)).any():
        raise ValueError("Experimental dataset contains duplicate station/date rows.")
    for column in (*PREDICTOR_COLUMNS, TARGET_COLUMN):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    infinite_counts: dict[str, int] = {}
    for column in PREDICTOR_COLUMNS:
        values = frame[column].to_numpy(dtype="float64", na_value=np.nan)
        infinite = np.isinf(values)
        infinite_counts[column] = int(infinite.sum())
        if infinite.any():
            frame.loc[infinite, column] = np.nan
    frame.attrs["infinite_predictor_values_converted_to_missing"] = infinite_counts
    actual_start = _date_bound(start, frame["date"])
    actual_end = _date_bound(end_exclusive, frame["date"])
    if not frame["date"].ge(actual_start).all() or not frame["date"].lt(
        actual_end
    ).all():
        raise ValueError("Date-filtered dataset returned rows outside its requested range.")
    return frame.sort_values(list(KEY_COLUMNS), kind="stable").reset_index(drop=True)


def _finite_target_rows(frame: pd.DataFrame) -> pd.DataFrame:
    target = frame[TARGET_COLUMN].to_numpy(dtype="float64", na_value=np.nan)
    return frame.loc[np.isfinite(target)].copy().reset_index(drop=True)


def build_temporal_folds(frame: pd.DataFrame) -> list[TemporalFold]:
    """Split by origin calendar date and verify the next-day target purge."""
    _validate_feature_order(PREDICTOR_COLUMNS)
    data = _finite_target_rows(frame)
    if data.empty:
        raise ValueError("No finite next-day AQI targets are available for CV.")
    if data["date"].dt.year.min() < 2018 or data["date"].dt.year.max() > 2023:
        raise ValueError("CV data must contain only 2018–2023 origin dates.")
    data = data.sort_values(list(KEY_COLUMNS), kind="stable").reset_index(drop=True)
    data["_target_date"] = data["date"] + pd.Timedelta(days=1)

    folds: list[TemporalFold] = []
    for spec in FOLD_SPECS:
        start = _date_bound(spec["train_start"], data["date"])
        train_end = _date_bound(spec["train_end"], data["date"])
        validation_start = _date_bound(spec["validation_start"], data["date"])
        validation_end = _date_bound(spec["validation_end"], data["date"])
        train_mask = data["date"].between(start, train_end, inclusive="both")
        validation_mask = data["date"].between(
            validation_start, validation_end, inclusive="both"
        )
        training = data.loc[train_mask].drop(columns="_target_date").copy()
        validation = data.loc[validation_mask].drop(columns="_target_date").copy()
        if training.empty or validation.empty:
            raise ValueError(f"{spec['fold']} has an empty train or validation set.")
        training_targets = data.loc[train_mask, "_target_date"]
        validation_targets = data.loc[validation_mask, "_target_date"]
        if training_targets.max() >= validation_targets.min():
            raise ValueError(
                f"{spec['fold']} violates the one-day target-date purge."
            )
        train_keys = pd.MultiIndex.from_frame(training[list(KEY_COLUMNS)])
        validation_keys = pd.MultiIndex.from_frame(validation[list(KEY_COLUMNS)])
        if len(train_keys.intersection(validation_keys)):
            raise ValueError(f"{spec['fold']} reuses station/date observations.")
        folds.append(
            TemporalFold(
                name=spec["fold"],
                train=training.reset_index(drop=True),
                validation=validation.reset_index(drop=True),
                train_start=spec["train_start"],
                train_end=spec["train_end"],
                validation_start=spec["validation_start"],
                validation_end=spec["validation_end"],
            )
        )
    return folds


def _regression_metrics(actual: Sequence[float], predicted: Sequence[float]) -> dict[str, float | None]:
    actual_values = np.asarray(actual, dtype="float64").reshape(-1)
    predicted_values = np.asarray(predicted, dtype="float64").reshape(-1)
    finite = np.isfinite(actual_values) & np.isfinite(predicted_values)
    actual_values = actual_values[finite]
    predicted_values = predicted_values[finite]
    count = len(actual_values)
    if not count:
        return {"mae": None, "rmse": None, "r2": None}
    return {
        "mae": float(mean_absolute_error(actual_values, predicted_values)),
        "rmse": float(mean_squared_error(actual_values, predicted_values) ** 0.5),
        "r2": (
            float(r2_score(actual_values, predicted_values))
            if count >= 2
            else None
        ),
    }


def _prediction_frame(
    rows: pd.DataFrame,
    predicted: Sequence[float],
    *,
    model_name: str,
    fold_name: str | None = None,
) -> pd.DataFrame:
    values = np.asarray(predicted, dtype="float64").reshape(-1)
    if len(values) != len(rows) or not np.isfinite(values).all():
        raise ValueError(f"{model_name} produced invalid predictions.")
    result = pd.DataFrame(
        {
            "station_id": rows["station_id"].astype("string").to_numpy(),
            "date": pd.DatetimeIndex(rows["date"]),
            "target_date": pd.DatetimeIndex(
                rows["date"] + pd.Timedelta(days=1)
            ),
            ACTUAL_COLUMN: rows[TARGET_COLUMN].to_numpy(dtype="float64"),
            PREDICTION_COLUMN: values,
            CURRENT_AQI_COLUMN: rows[CURRENT_AQI_COLUMN].to_numpy(
                dtype="float64", na_value=np.nan
            ),
            "model": model_name,
        }
    )
    if fold_name is not None:
        result.insert(0, "fold", fold_name)
    return result


def _fixed_estimator_parameters(
    candidate: dict[str, float | int] | None = None,
    *,
    n_estimators: int,
    early_stopping_rounds: int | None = None,
) -> dict[str, object]:
    parameters = dict(FIXED_XGBOOST_PARAMETERS)
    parameters["n_estimators"] = n_estimators
    parameters.update(candidate or {})
    if early_stopping_rounds is not None:
        parameters["early_stopping_rounds"] = early_stopping_rounds
    return parameters


def _fit_early_stopped_candidate(
    training: pd.DataFrame,
    validation: pd.DataFrame,
    candidate: dict[str, float | int],
    *,
    max_boosting_rounds: int = MAX_BOOSTING_ROUNDS,
    early_stopping_rounds: int = EARLY_STOPPING_ROUNDS,
) -> tuple[XGBRegressor, int]:
    """Fit one candidate using the XGBoost 3.x constructor early-stop API."""
    model = XGBRegressor(
        **_fixed_estimator_parameters(
            candidate,
            n_estimators=max_boosting_rounds,
            early_stopping_rounds=early_stopping_rounds,
        )
    )
    model.fit(
        training.loc[:, list(PREDICTOR_COLUMNS)],
        training[TARGET_COLUMN].to_numpy(dtype="float64"),
        eval_set=[
            (
                validation.loc[:, list(PREDICTOR_COLUMNS)],
                validation[TARGET_COLUMN].to_numpy(dtype="float64"),
            )
        ],
        verbose=False,
    )
    best_rounds = int(model.best_iteration) + 1
    if not 1 <= best_rounds <= max_boosting_rounds:
        raise ValueError("XGBoost returned an invalid best boosting iteration.")
    return model, best_rounds


def _evaluate_candidates(
    folds: list[TemporalFold],
    candidates: list[dict[str, float | int]],
    *,
    max_boosting_rounds: int,
    early_stopping_rounds: int,
) -> tuple[list[dict[str, object]], pd.DataFrame]:
    records: list[dict[str, object]] = []
    oof_frames: list[pd.DataFrame] = []
    for candidate_index, candidate in enumerate(candidates, start=1):
        candidate_id = f"candidate_{candidate_index:02d}"
        fold_results: list[dict[str, object]] = []
        candidate_frames: list[pd.DataFrame] = []
        for fold in folds:
            model, best_rounds = _fit_early_stopped_candidate(
                fold.train,
                fold.validation,
                candidate,
                max_boosting_rounds=max_boosting_rounds,
                early_stopping_rounds=early_stopping_rounds,
            )
            predicted = model.predict(
                fold.validation.loc[:, list(PREDICTOR_COLUMNS)]
            )
            output = _prediction_frame(
                fold.validation,
                predicted,
                model_name="tuned_xgboost_candidate",
                fold_name=fold.name,
            )
            output["candidate_id"] = candidate_id
            candidate_frames.append(output)
            metrics = _regression_metrics(
                fold.validation[TARGET_COLUMN],
                predicted,
            )
            fold_results.append(
                {
                    "fold": fold.name,
                    "best_iteration_index_zero_based": best_rounds - 1,
                    "best_boosting_rounds": best_rounds,
                    "evaluated_observations": len(output),
                    **metrics,
                }
            )
        pooled = pd.concat(candidate_frames, ignore_index=True)
        pooled_metrics = _regression_metrics(
            pooled[ACTUAL_COLUMN],
            pooled[PREDICTION_COLUMN],
        )
        records.append(
            {
                "candidate_id": candidate_id,
                "hyperparameters": candidate,
                "folds": fold_results,
                "pooled_evaluated_observations": len(pooled),
                "pooled_metrics": pooled_metrics,
            }
        )
        oof_frames.append(pooled)
        LOGGER.info(
            "%s pooled MAE %.4f",
            candidate_id,
            pooled_metrics["mae"],
        )
    return records, pd.concat(oof_frames, ignore_index=True)


def _candidate_search_frame(records: list[dict[str, object]]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for record in records:
        row: dict[str, object] = {
            "candidate_id": record["candidate_id"],
            **record["hyperparameters"],
            "pooled_evaluated_observations": record[
                "pooled_evaluated_observations"
            ],
            **{
                f"pooled_{metric}": record["pooled_metrics"][metric]
                for metric in ("mae", "rmse", "r2")
            },
        }
        for fold_result in record["folds"]:
            prefix = str(fold_result["fold"])
            for key, value in fold_result.items():
                if key != "fold":
                    row[f"{prefix}_{key}"] = value
        rows.append(row)
    return pd.DataFrame(rows)


def _candidate_rank_key(record: dict[str, object]) -> tuple[float, float, str]:
    metrics = record["pooled_metrics"]
    mae = metrics["mae"]
    rmse = metrics["rmse"]
    return (
        float(mae) if mae is not None else float("inf"),
        float(rmse) if rmse is not None else float("inf"),
        str(record["candidate_id"]),
    )


def _compare_prediction_frames(
    predictions: dict[str, pd.DataFrame],
    *,
    cohort_name: str,
) -> tuple[dict[str, object], pd.DataFrame]:
    if not predictions:
        raise ValueError("At least one prediction frame is required.")
    full_models = {
        name: frame for name, frame in predictions.items() if name != "persistence"
    }
    if not full_models:
        raise ValueError("At least one full-coverage model is required.")
    reference_name = next(iter(full_models))
    reference = full_models[reference_name]
    for model_name, frame in full_models.items():
        _assert_matching_predictions(
            reference,
            frame,
            description=f"{cohort_name}: {reference_name} vs {model_name}",
            require_same_keys=True,
        )
    eligible_keys = reference.loc[
        reference[CURRENT_AQI_COLUMN].notna(), list(KEY_COLUMNS)
    ]
    if "persistence" in predictions:
        _assert_matching_predictions(
            reference.loc[reference[CURRENT_AQI_COLUMN].notna()],
            predictions["persistence"],
            description=f"{cohort_name} persistence cohort",
            require_same_keys=True,
        )
    aligned: dict[str, pd.DataFrame] = {
        name: (
            predictions["persistence"].copy()
            if name == "persistence"
            else frame.merge(
                eligible_keys,
                on=list(KEY_COLUMNS),
                how="inner",
                validate="one_to_one",
            )
        )
        for name, frame in predictions.items()
    }
    if len({len(frame) for frame in aligned.values()}) != 1:
        raise ValueError("Persistence comparison cohort is not aligned.")
    for name, frame in aligned.items():
        _assert_matching_predictions(
            aligned[reference_name],
            frame,
            description=f"{cohort_name} persistence-eligible cohort: {name}",
            require_same_keys=True,
        )
    summaries: dict[str, object] = {
        "full_valid_target_cohort": {
            name: _prediction_summary(frame, valid_target_rows=len(reference))
            for name, frame in predictions.items()
        },
        "shared_persistence_eligible_cohort": {
            "evaluated_observations": len(eligible_keys),
            "excluded_missing_current_aqi": len(reference) - len(eligible_keys),
            "models": {
                name: _prediction_summary(
                    frame,
                    valid_target_rows=len(eligible_keys),
                )
                for name, frame in aligned.items()
            },
        },
        "cohort_station_date_and_actual_values_verified": True,
    }
    comparison_frame = pd.concat(
        [
            frame.assign(cohort=cohort)
            for cohort, source in (
                ("full_valid_target_cohort", predictions),
                ("shared_persistence_eligible_cohort", aligned),
            )
            for frame in source.values()
        ],
        ignore_index=True,
    )
    return summaries, comparison_frame


def _assert_matching_predictions(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    description: str,
    require_same_keys: bool,
) -> None:
    left_keys = left.loc[:, list(KEY_COLUMNS)].sort_values(
        list(KEY_COLUMNS), kind="stable"
    ).reset_index(drop=True)
    right_keys = right.loc[:, list(KEY_COLUMNS)].sort_values(
        list(KEY_COLUMNS), kind="stable"
    ).reset_index(drop=True)
    if require_same_keys and not left_keys.equals(right_keys):
        raise ValueError(f"{description} has mismatching station/date keys.")
    if not require_same_keys and not pd.MultiIndex.from_frame(right_keys).isin(
        pd.MultiIndex.from_frame(left_keys)
    ).all():
        raise ValueError(f"{description} contains keys outside the reference cohort.")
    if not require_same_keys:
        shared = left.merge(
            right,
            on=list(KEY_COLUMNS),
            suffixes=("_left", "_right"),
            how="inner",
            validate="one_to_one",
        )
    else:
        shared = left.merge(
            right,
            on=list(KEY_COLUMNS),
            suffixes=("_left", "_right"),
            how="inner",
            validate="one_to_one",
        )
    actual_left = shared[f"{ACTUAL_COLUMN}_left"].to_numpy(dtype="float64")
    actual_right = shared[f"{ACTUAL_COLUMN}_right"].to_numpy(dtype="float64")
    if not np.allclose(actual_left, actual_right, rtol=1e-12, atol=1e-12):
        raise ValueError(f"{description} has mismatching actual AQI values.")


def _prediction_summary(
    predictions: pd.DataFrame,
    *,
    valid_target_rows: int,
) -> dict[str, object]:
    actual = predictions[ACTUAL_COLUMN].to_numpy(dtype="float64")
    predicted = predictions[PREDICTION_COLUMN].to_numpy(dtype="float64")
    finite = np.isfinite(actual) & np.isfinite(predicted)
    actual = actual[finite]
    predicted = predicted[finite]
    metrics = _regression_metrics(actual, predicted)
    evaluated = len(actual)
    return {
        "valid_target_rows": int(valid_target_rows),
        "evaluated_observations": evaluated,
        "missing_or_invalid_predictions": int(valid_target_rows - evaluated),
        "coverage_percent": (
            float(evaluated / valid_target_rows * 100)
            if valid_target_rows
            else 0.0
        ),
        "metrics": metrics,
        "mean_prediction_error": (
            float(np.mean(predicted - actual)) if evaluated else None
        ),
        "prediction_error_convention": (
            "predicted_aqi - actual_aqi; negative means underprediction."
        ),
    }


def _fit_cv_comparison_models(folds: list[TemporalFold]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    fixed_predictors = list(PREDICTOR_COLUMNS)
    for fold in folds:
        for model_name, model in (
            (
                "fixed_experimental_xgboost",
                build_xgboost_pipeline(fixed_predictors),
            ),
            (
                "experimental_random_forest",
                build_random_forest_pipeline(fixed_predictors),
            ),
        ):
            model.fit(
                fold.train.loc[:, fixed_predictors],
                fold.train[TARGET_COLUMN].to_numpy(dtype="float64"),
            )
            prediction = model.predict(
                fold.validation.loc[:, fixed_predictors]
            )
            frames.append(
                _prediction_frame(
                    fold.validation,
                    prediction,
                    model_name=model_name,
                    fold_name=fold.name,
                )
            )
        persistence_rows = fold.validation.loc[
            fold.validation[CURRENT_AQI_COLUMN].notna()
        ]
        frames.append(
            _prediction_frame(
                persistence_rows,
                persistence_rows[CURRENT_AQI_COLUMN],
                model_name="persistence",
                fold_name=fold.name,
            )
        )
    return pd.concat(frames, ignore_index=True)


def _select_model_predictions(
    predictions: pd.DataFrame,
    *,
    model_name: str,
    fold_name: str,
) -> pd.DataFrame:
    return predictions.loc[
        predictions["model"].eq(model_name)
        & predictions["fold"].eq(fold_name)
    ].reset_index(drop=True)


def _comparison_report(
    selected_oof: pd.DataFrame,
    comparison_oof: pd.DataFrame,
    folds: list[TemporalFold],
) -> tuple[dict[str, object], pd.DataFrame]:
    reports: dict[str, object] = {}
    comparison_rows: list[pd.DataFrame] = []
    for fold in folds:
        fold_frames: dict[str, pd.DataFrame] = {
            "tuned_xgboost": _select_model_predictions(
                selected_oof,
                model_name="tuned_xgboost_candidate",
                fold_name=fold.name,
            ),
        }
        for model_name in (
            "fixed_experimental_xgboost",
            "experimental_random_forest",
            "persistence",
        ):
            fold_frames[model_name] = _select_model_predictions(
                comparison_oof,
                model_name=model_name,
                fold_name=fold.name,
            )
        fold_report, fold_frame = _compare_prediction_frames(
            fold_frames,
            cohort_name=fold.name,
        )
        reports[fold.name] = fold_report
        comparison_rows.append(fold_frame.assign(fold=fold.name))
    pooled_frames: dict[str, pd.DataFrame] = {}
    for model_name in (
        "tuned_xgboost",
        "fixed_experimental_xgboost",
        "experimental_random_forest",
        "persistence",
    ):
        selected = selected_oof if model_name == "tuned_xgboost" else comparison_oof
        actual_model_name = (
            "tuned_xgboost_candidate" if model_name == "tuned_xgboost" else model_name
        )
        pooled_frames[model_name] = selected.loc[
            selected["model"].eq(actual_model_name)
        ].reset_index(drop=True)
    pooled_report, pooled_frame = _compare_prediction_frames(
        pooled_frames,
        cohort_name="pooled_out_of_fold",
    )
    reports["pooled_out_of_fold"] = pooled_report
    comparison_rows.append(pooled_frame.assign(fold="pooled_out_of_fold"))
    return reports, pd.concat(comparison_rows, ignore_index=True)


def _error_diagnostics(
    predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    frame = predictions.copy()
    frame["prediction_error"] = frame[PREDICTION_COLUMN] - frame[ACTUAL_COLUMN]
    frame["absolute_error"] = frame["prediction_error"].abs()
    frame["aqi_category"] = frame[ACTUAL_COLUMN].map(classify_aqi)
    frame["target_month"] = pd.to_datetime(frame["target_date"]).dt.month

    def grouped(column: str, include_categories: bool = False) -> pd.DataFrame:
        records: list[dict[str, object]] = []
        groups: list[tuple[object, pd.DataFrame]]
        if include_categories:
            categories = (
                "Good",
                "Satisfactory",
                "Moderate",
                "Poor",
                "Very Poor",
                "Severe",
                "Outside CPCB range",
            )
            mapping = {key: part for key, part in frame.groupby(column)}
            groups = [
                (category, mapping.get(category, frame.iloc[0:0]))
                for category in categories
            ]
        else:
            groups = list(frame.groupby(column, sort=True))
        for value, group in groups:
            records.append(
                {
                    column: value,
                    "observations": len(group),
                    **_regression_metrics(
                        group[ACTUAL_COLUMN],
                        group[PREDICTION_COLUMN],
                    ),
                    "mean_prediction_error": (
                        float(group["prediction_error"].mean())
                        if len(group)
                        else None
                    ),
                }
            )
        return pd.DataFrame(records)

    severe = frame.loc[frame["aqi_category"].eq("Severe")]
    severe_summary = {
        "category_definition": "Severe AQI is >400 and <=500; exact 400 is Very Poor.",
        "observations": len(severe),
        **_prediction_summary(severe, valid_target_rows=len(severe)),
    }
    return (
        grouped("aqi_category", include_categories=True),
        grouped("station_id"),
        grouped("target_month"),
        severe_summary,
    )


def _paired_error_diagnostics(
    tuned: pd.DataFrame,
    forest: pd.DataFrame,
) -> tuple[dict[str, object], pd.DataFrame]:
    _assert_matching_predictions(
        tuned,
        forest,
        description="Tuned XGBoost and experimental Random Forest OOF",
        require_same_keys=True,
    )
    paired = tuned[
        [*KEY_COLUMNS, "target_date", ACTUAL_COLUMN, PREDICTION_COLUMN]
    ].merge(
        forest[[*KEY_COLUMNS, PREDICTION_COLUMN]],
        on=list(KEY_COLUMNS),
        suffixes=("_tuned_xgboost", "_experimental_random_forest"),
        validate="one_to_one",
    )
    paired["tuned_absolute_error"] = (
        paired["predicted_aqi_tuned_xgboost"] - paired[ACTUAL_COLUMN]
    ).abs()
    paired["random_forest_absolute_error"] = (
        paired["predicted_aqi_experimental_random_forest"] - paired[ACTUAL_COLUMN]
    ).abs()
    paired["absolute_error_change_tuned_minus_random_forest"] = (
        paired["tuned_absolute_error"] - paired["random_forest_absolute_error"]
    )
    delta = paired["absolute_error_change_tuned_minus_random_forest"].to_numpy()
    summary = {
        "paired_observations": len(paired),
        "tuned_xgboost_improves": int((delta < -1e-12).sum()),
        "tuned_xgboost_worsens": int((delta > 1e-12).sum()),
        "ties_within_1e-12": int((np.abs(delta) <= 1e-12).sum()),
        "mean_absolute_error_change_tuned_minus_random_forest": (
            float(delta.mean()) if len(delta) else None
        ),
        "negative_change_means_tuned_xgboost_improves": True,
    }
    return summary, paired


def _normalize_existing_predictions(
    frame: pd.DataFrame,
    *,
    model_name: str,
) -> pd.DataFrame:
    result = frame.copy()
    if "actual_aqi" not in result.columns and TARGET_COLUMN in result.columns:
        result = result.rename(columns={TARGET_COLUMN: ACTUAL_COLUMN})
    if PREDICTION_COLUMN not in result.columns and "prediction" in result.columns:
        result = result.rename(columns={"prediction": PREDICTION_COLUMN})
    required = {
        *KEY_COLUMNS,
        ACTUAL_COLUMN,
        PREDICTION_COLUMN,
        CURRENT_AQI_COLUMN,
    }
    missing = sorted(required - set(result.columns))
    if missing:
        raise ValueError(f"{model_name} predictions are missing columns: {missing}")
    result["station_id"] = result["station_id"].astype("string")
    result["date"] = pd.to_datetime(result["date"], errors="raise").dt.normalize()
    for column in (ACTUAL_COLUMN, PREDICTION_COLUMN, CURRENT_AQI_COLUMN):
        result[column] = pd.to_numeric(result[column], errors="coerce")
    if result.duplicated(list(KEY_COLUMNS)).any():
        raise ValueError(f"{model_name} predictions contain duplicate keys.")
    result["target_date"] = result["date"] + pd.Timedelta(days=1)
    result["model"] = model_name
    return result.loc[
        :, [*PREDICTION_COLUMNS, "model"]
    ].reset_index(drop=True)


def _read_existing_predictions(path: Path, model_name: str) -> pd.DataFrame:
    if not Path(path).is_file():
        raise FileNotFoundError(f"{model_name} predictions not found: {path}")
    return _normalize_existing_predictions(
        pd.read_parquet(path, engine="pyarrow"),
        model_name=model_name,
    )


def _final_2024_evaluation(
    *,
    training_data: pd.DataFrame,
    validation_data: pd.DataFrame,
    best_hyperparameters: dict[str, float | int],
    final_boosting_rounds: int,
    fixed_xgboost_predictions_path: Path,
    baseline_rf_predictions_path: Path,
    linear_predictions_path: Path,
    persistence_predictions_path: Path,
) -> tuple[
    dict[str, object],
    pd.DataFrame,
    dict[str, pd.DataFrame],
]:
    training = _finite_target_rows(training_data)
    validation = _finite_target_rows(validation_data)
    if training["date"].dt.year.max() > 2023:
        raise ValueError("Final tuning model training must end by 2023.")
    if validation.empty or not validation["date"].dt.year.eq(2024).all():
        raise ValueError("Final tuning evaluation must contain 2024 targets only.")
    final_parameters = _fixed_estimator_parameters(
        best_hyperparameters,
        n_estimators=final_boosting_rounds,
    )
    tuned_model = build_xgboost_pipeline(list(PREDICTOR_COLUMNS))
    tuned_model.set_params(
        **{
            f"regressor__{key}": value
            for key, value in final_parameters.items()
        }
    )
    tuned_model.fit(
        training.loc[:, list(PREDICTOR_COLUMNS)],
        training[TARGET_COLUMN].to_numpy(dtype="float64"),
    )
    tuned_predictions = _prediction_frame(
        validation,
        tuned_model.predict(validation.loc[:, list(PREDICTOR_COLUMNS)]),
        model_name="tuned_xgboost",
    )

    forest_model = train_random_forest(
        training,
        list(PREDICTOR_COLUMNS),
    )
    forest_predictions = _prediction_frame(
        validation,
        forest_model.predict(validation.loc[:, list(PREDICTOR_COLUMNS)]),
        model_name="experimental_random_forest",
    )
    existing = {
        "fixed_experimental_xgboost": _read_existing_predictions(
            fixed_xgboost_predictions_path,
            "fixed experimental XGBoost",
        ),
        "baseline_random_forest": _read_existing_predictions(
            baseline_rf_predictions_path,
            "baseline Random Forest",
        ),
        "linear_regression": _read_existing_predictions(
            linear_predictions_path,
            "Linear Regression",
        ),
        "persistence": _read_existing_predictions(
            persistence_predictions_path,
            "Persistence",
        ),
    }
    tuned_predictions = _normalize_existing_predictions(
        tuned_predictions,
        model_name="tuned_xgboost",
    )
    forest_predictions = _normalize_existing_predictions(
        forest_predictions,
        model_name="experimental_random_forest",
    )
    full_keys = pd.MultiIndex.from_frame(validation[list(KEY_COLUMNS)])
    for model_name, predictions in existing.items():
        keys = pd.MultiIndex.from_frame(predictions[list(KEY_COLUMNS)])
        if not keys.isin(full_keys).all():
            raise ValueError(f"{model_name} predictions include non-2024 observations.")
        actual_reference = validation[
            [*KEY_COLUMNS, TARGET_COLUMN, CURRENT_AQI_COLUMN]
        ].rename(columns={TARGET_COLUMN: ACTUAL_COLUMN})
        merged = predictions.merge(
            actual_reference,
            on=list(KEY_COLUMNS),
            how="left",
            suffixes=("_saved", "_dataset"),
            validate="one_to_one",
            indicator=True,
        )
        if not merged["_merge"].eq("both").all() or not np.allclose(
            merged[f"{ACTUAL_COLUMN}_saved"].to_numpy(dtype="float64"),
            merged[f"{ACTUAL_COLUMN}_dataset"].to_numpy(dtype="float64"),
            rtol=1e-12,
            atol=1e-12,
        ):
            raise ValueError(f"{model_name} actual AQI differs from the dataset.")
        if not np.allclose(
            merged[f"{CURRENT_AQI_COLUMN}_saved"].to_numpy(dtype="float64"),
            merged[f"{CURRENT_AQI_COLUMN}_dataset"].to_numpy(dtype="float64"),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        ):
            raise ValueError(
                f"{model_name} current-day AQI differs from the dataset."
            )
    all_predictions = {
        "tuned_xgboost": tuned_predictions,
        "fixed_experimental_xgboost": existing["fixed_experimental_xgboost"],
        "experimental_random_forest": forest_predictions,
        "baseline_random_forest": existing["baseline_random_forest"],
        "linear_regression": existing["linear_regression"],
        "persistence": existing["persistence"],
    }
    tuned_reference = tuned_predictions
    expected_persistence = tuned_reference.loc[
        tuned_reference[CURRENT_AQI_COLUMN].notna()
    ]
    _assert_matching_predictions(
        expected_persistence,
        existing["persistence"],
        description="2024 persistence baseline",
        require_same_keys=True,
    )
    persistence_values = existing["persistence"][
        PREDICTION_COLUMN
    ].to_numpy(dtype="float64")
    current_values = existing["persistence"][
        CURRENT_AQI_COLUMN
    ].to_numpy(dtype="float64")
    if not np.allclose(
        persistence_values,
        current_values,
        rtol=1e-12,
        atol=1e-12,
    ):
        raise ValueError("Persistence predictions do not equal current-day AQI.")
    for model_name, predictions in all_predictions.items():
        if model_name == "tuned_xgboost":
            continue
        # Existing benchmark artifacts may contain only the current-AQI cohort.
        _assert_matching_predictions(
            tuned_reference,
            predictions,
            description=f"2024 tuned model and {model_name}",
            require_same_keys=False,
        )
    common_keys = pd.MultiIndex.from_frame(
        all_predictions["persistence"][list(KEY_COLUMNS)]
    )
    for model_name, predictions in all_predictions.items():
        keys = pd.MultiIndex.from_frame(predictions[list(KEY_COLUMNS)])
        common_keys = common_keys.intersection(keys)
    common_key_frame = common_keys.to_frame(index=False)
    common_frames = {
        name: frame.merge(
            common_key_frame,
            on=list(KEY_COLUMNS),
            how="inner",
            validate="one_to_one",
        )
        for name, frame in all_predictions.items()
    }
    common_actuals = {
        name: frame.set_index(list(KEY_COLUMNS))[ACTUAL_COLUMN].sort_index()
        for name, frame in common_frames.items()
    }
    reference_actuals = common_actuals["tuned_xgboost"]
    for model_name, values in common_actuals.items():
        if not reference_actuals.index.equals(values.index) or not np.allclose(
            reference_actuals.to_numpy(dtype="float64"),
            values.to_numpy(dtype="float64"),
            rtol=1e-12,
            atol=1e-12,
        ):
            raise ValueError(
                f"2024 shared cohort actual AQI mismatch for {model_name}."
            )
    total_valid = len(validation)
    full_summaries = {
        name: _prediction_summary(frame, valid_target_rows=total_valid)
        for name, frame in all_predictions.items()
    }
    common_summaries = {
        name: _prediction_summary(frame, valid_target_rows=len(common_key_frame))
        for name, frame in common_frames.items()
    }

    category_frames: list[pd.DataFrame] = []
    station_frames: list[pd.DataFrame] = []
    month_frames: list[pd.DataFrame] = []
    severe_models: dict[str, dict[str, object]] = {}
    for name, frame in common_frames.items():
        diagnostics = frame.copy()
        diagnostics["prediction_error"] = (
            diagnostics[PREDICTION_COLUMN] - diagnostics[ACTUAL_COLUMN]
        )
        diagnostics["aqi_category"] = diagnostics[ACTUAL_COLUMN].map(classify_aqi)
        diagnostics["target_month"] = pd.to_datetime(
            diagnostics["target_date"]
        ).dt.month
        category, station, month, _ = _error_diagnostics(
            diagnostics.loc[:, list(PREDICTION_COLUMNS)]
        )
        category["model"] = name
        station["model"] = name
        month["model"] = name
        category_frames.append(category)
        station_frames.append(station)
        month_frames.append(month)
        severe = diagnostics.loc[diagnostics["aqi_category"].eq("Severe")]
        severe_models[name] = _prediction_summary(
            severe,
            valid_target_rows=len(severe),
        )
    diagnostic_frames = {
        "2024_category_performance.csv": pd.concat(
            category_frames, ignore_index=True
        ),
        "2024_station_performance.csv": pd.concat(station_frames, ignore_index=True),
        "2024_target_month_performance.csv": pd.concat(
            month_frames, ignore_index=True
        ),
    }
    return (
        {
            "evaluation_period": "2024 validation; not an untouched holdout.",
            "2024_previously_examined": True,
            "training_period": "2018–2023 only",
            "selected_configuration": best_hyperparameters,
            "final_boosting_rounds": final_boosting_rounds,
            "model_configuration": {
                **_fixed_estimator_parameters(
                    best_hyperparameters,
                    n_estimators=final_boosting_rounds,
                ),
                "xgboost_version": xgboost.__version__,
            },
            "final_round_selection": (
                "Median of selected candidate's best boosting-round counts across "
                "the three 2021–2023 chronological folds."
            ),
            "full_valid_target_cohort": {
                "evaluated_rows": total_valid,
                "models": full_summaries,
            },
            "shared_all_models_cohort": {
                "evaluated_rows": len(common_key_frame),
                "models": common_summaries,
                "station_date_and_actual_values_verified": True,
            },
            "severe_event_shared_cohort_metrics": severe_models,
            "diagnostic_csvs": {},
        },
        tuned_predictions.loc[:, list(PREDICTION_COLUMNS)],
        diagnostic_frames,
    )


def _json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if pd.isna(value):
        return None
    return value


def _atomic_write(path: Path, writer: Callable[[Path], None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        writer(temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _write_json(report: dict[str, object], path: Path) -> None:
    def write(temporary_path: Path) -> None:
        with temporary_path.open("w", encoding="utf-8") as stream:
            json.dump(_json_safe(report), stream, indent=2, allow_nan=False)
            stream.write("\n")

    _atomic_write(path, write)


def _ensure_outputs_absent(paths: Sequence[Path]) -> None:
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing tuning artifacts: "
            + ", ".join(existing)
        )


def run_tuning(
    *,
    dataset_path: Path = DEFAULT_EXPERIMENTAL_DATASET,
    fixed_xgboost_predictions_path: Path = DEFAULT_FIXED_XGBOOST_VALIDATION_PREDICTIONS,
    baseline_rf_predictions_path: Path = DEFAULT_RANDOM_FOREST_VALIDATION_PREDICTIONS,
    linear_predictions_path: Path = DEFAULT_LINEAR_VALIDATION_PREDICTIONS,
    persistence_predictions_path: Path = DEFAULT_PERSISTENCE_VALIDATION_PREDICTIONS,
    results_path: Path = DEFAULT_RESULTS,
    search_results_path: Path = DEFAULT_SEARCH_RESULTS,
    final_results_path: Path = DEFAULT_2024_RESULTS,
    predictions_path: Path = DEFAULT_2024_PREDICTIONS,
    diagnostics_directory: Path = DEFAULT_DIAGNOSTICS,
    search_iterations: int = SEARCH_ITERATIONS,
    search_seed: int = SEARCH_SEED,
    max_boosting_rounds: int = MAX_BOOSTING_ROUNDS,
    early_stopping_rounds: int = EARLY_STOPPING_ROUNDS,
) -> tuple[dict[str, object], dict[str, object]]:
    """Tune on 2021–2023 folds, then perform one descriptive 2024 evaluation."""
    output_paths = [
        Path(results_path),
        Path(search_results_path),
        Path(final_results_path),
        Path(predictions_path),
        Path(diagnostics_directory),
    ]
    _ensure_outputs_absent(output_paths)
    _validate_feature_order(PREDICTOR_COLUMNS)
    if not 1 <= max_boosting_rounds <= MAX_BOOSTING_ROUNDS:
        raise ValueError("Boosting rounds must be in [1, 2000].")
    if not 1 <= early_stopping_rounds < max_boosting_rounds:
        raise ValueError(
            "Early stopping rounds must be positive and below the round limit."
        )

    # 2024 is loaded only after CV selection is complete; 2025–2026 are never read.
    cv_data = _load_date_range(
        Path(dataset_path),
        start="2018-01-01",
        end_exclusive="2024-01-01",
    )
    folds = build_temporal_folds(cv_data)
    candidates = sample_hyperparameters(
        n_iter=search_iterations,
        random_state=search_seed,
    )
    candidate_records, all_candidate_oof = _evaluate_candidates(
        folds,
        candidates,
        max_boosting_rounds=max_boosting_rounds,
        early_stopping_rounds=early_stopping_rounds,
    )
    selected = min(candidate_records, key=_candidate_rank_key)
    selected_id = str(selected["candidate_id"])
    selected_parameters = dict(selected["hyperparameters"])
    selected_oof = all_candidate_oof.loc[
        all_candidate_oof["candidate_id"].eq(selected_id)
    ].copy()
    selected_oof["model"] = "tuned_xgboost_candidate"

    selected_best_rounds = [
        int(fold_result["best_boosting_rounds"])
        for fold_result in selected["folds"]
    ]
    final_boosting_rounds = int(np.median(selected_best_rounds))
    comparison_oof = _fit_cv_comparison_models(folds)
    cv_comparison, cv_comparison_frame = _comparison_report(
        selected_oof,
        comparison_oof,
        folds,
    )
    selected_cv_diagnostics = selected_oof.loc[
        :, ["fold", *PREDICTION_COLUMNS]
    ].copy()
    category, station, month, severe_summary = _error_diagnostics(
        selected_cv_diagnostics
    )
    selected_rf_oof = pd.concat(
        [
            _select_model_predictions(
                comparison_oof,
                model_name="experimental_random_forest",
                fold_name=fold.name,
            )
            for fold in folds
        ],
        ignore_index=True,
    )
    paired_summary, paired_frame = _paired_error_diagnostics(
        selected_oof,
        selected_rf_oof,
    )

    training_diagnostics: list[dict[str, object]] = []
    for fold, rounds in zip(folds, selected_best_rounds, strict=True):
        model = XGBRegressor(
            **_fixed_estimator_parameters(
                selected_parameters,
                n_estimators=rounds,
            )
        )
        model.fit(
            fold.train.loc[:, list(PREDICTOR_COLUMNS)],
            fold.train[TARGET_COLUMN].to_numpy(dtype="float64"),
        )
        train_prediction = model.predict(
            fold.train.loc[:, list(PREDICTOR_COLUMNS)]
        )
        validation_prediction = _select_model_predictions(
            selected_oof,
            model_name="tuned_xgboost_candidate",
            fold_name=fold.name,
        )[PREDICTION_COLUMN]
        training_metrics = _regression_metrics(
            fold.train[TARGET_COLUMN],
            train_prediction,
        )
        validation_metrics = _regression_metrics(
            fold.validation[TARGET_COLUMN],
            validation_prediction,
        )
        training_diagnostics.append(
            {
                "fold": fold.name,
                "best_boosting_rounds": rounds,
                "training_observations": len(fold.train),
                "validation_observations": len(fold.validation),
                "training_metrics": training_metrics,
                "validation_metrics": validation_metrics,
                "validation_minus_training_mae": (
                    validation_metrics["mae"] - training_metrics["mae"]
                    if validation_metrics["mae"] is not None
                    and training_metrics["mae"] is not None
                    else None
                ),
            }
        )

    # Only now open the 2024 period for final fitting and descriptive evaluation.
    final_training_data = cv_data.loc[
        cv_data["date"].lt(_date_bound("2024-01-01", cv_data["date"]))
    ].copy()
    final_validation_data = _load_date_range(
        Path(dataset_path),
        start="2024-01-01",
        end_exclusive="2025-01-01",
    )
    final_report, final_predictions, final_diagnostics = _final_2024_evaluation(
        training_data=final_training_data,
        validation_data=final_validation_data,
        best_hyperparameters=selected_parameters,
        final_boosting_rounds=final_boosting_rounds,
        fixed_xgboost_predictions_path=Path(fixed_xgboost_predictions_path),
        baseline_rf_predictions_path=Path(baseline_rf_predictions_path),
        linear_predictions_path=Path(linear_predictions_path),
        persistence_predictions_path=Path(persistence_predictions_path),
    )

    diagnostics = {
        "candidate_out_of_fold_predictions.parquet": all_candidate_oof,
        "selected_xgboost_out_of_fold_predictions.csv": selected_cv_diagnostics,
        "cv_model_comparison.csv": cv_comparison_frame,
        "selected_category_performance.csv": category,
        "selected_station_performance.csv": station,
        "selected_target_month_performance.csv": month,
        "selected_vs_random_forest_paired_errors.csv": paired_frame,
        "2024_category_performance.csv": final_diagnostics[
            "2024_category_performance.csv"
        ],
        "2024_station_performance.csv": final_diagnostics[
            "2024_station_performance.csv"
        ],
        "2024_target_month_performance.csv": final_diagnostics[
            "2024_target_month_performance.csv"
        ],
    }
    diagnostic_paths: dict[str, str] = {}
    for filename, frame in diagnostics.items():
        path = Path(diagnostics_directory) / filename
        if filename.endswith(".parquet"):
            writer = lambda temporary, output=frame: output.to_parquet(
                temporary, index=False, engine="pyarrow"
            )
        else:
            writer = lambda temporary, output=frame: output.to_csv(
                temporary, index=False, float_format="%.8f"
            )
        _atomic_write(path, writer)
        diagnostic_paths[filename] = str(path)

    search_results = _candidate_search_frame(candidate_records)
    _atomic_write(
        Path(search_results_path),
        lambda temporary: search_results.to_csv(
            temporary, index=False, float_format="%.8f"
        ),
    )
    _atomic_write(
        Path(predictions_path),
        lambda temporary: final_predictions.to_parquet(
            temporary, index=False, engine="pyarrow"
        ),
    )
    final_report["diagnostic_csvs"] = {
        name: path
        for name, path in diagnostic_paths.items()
        if name.endswith(".csv") and name.startswith("2024_")
    }
    final_report["prediction_output"] = str(predictions_path)
    _write_json(final_report, Path(final_results_path))

    fold_reports = [
        {
            "fold": fold.name,
            "train_start": fold.train_start,
            "train_end": fold.train_end,
            "validation_start": fold.validation_start,
            "validation_end": fold.validation_end,
            "training_origin_date_range": {
                "start": fold.train["date"].min().date().isoformat(),
                "end": fold.train["date"].max().date().isoformat(),
            },
            "validation_origin_date_range": {
                "start": fold.validation["date"].min().date().isoformat(),
                "end": fold.validation["date"].max().date().isoformat(),
            },
            "training_target_date_range": {
                "start": (
                    fold.train["date"].min() + pd.Timedelta(days=1)
                ).date().isoformat(),
                "end": (
                    fold.train["date"].max() + pd.Timedelta(days=1)
                ).date().isoformat(),
            },
            "validation_target_date_range": {
                "start": (
                    fold.validation["date"].min() + pd.Timedelta(days=1)
                ).date().isoformat(),
                "end": (
                    fold.validation["date"].max() + pd.Timedelta(days=1)
                ).date().isoformat(),
            },
            "training_rows": len(fold.train),
            "validation_rows": len(fold.validation),
            "target_date_purge_verified": True,
            "station_date_overlap": False,
        }
        for fold in folds
    ]
    tuning_report: dict[str, object] = {
        "objective": (
            "Tune 41-feature XGBoost using expanding-window validation from "
            "2021–2023, then compare its frozen configuration on previously "
            "examined 2024 validation data."
        ),
        "training_data_period": "2018-01-01 through 2023-12-31",
        "2024_used_for_candidate_selection": False,
        "2025_or_2026_loaded": False,
        "feature_set": {
            "count": len(PREDICTOR_COLUMNS),
            "ordered_features": list(PREDICTOR_COLUMNS),
            "original_feature_count": len(get_feature_names()),
            "experimental_feature_count": len(EXPERIMENTAL_FEATURE_NAMES),
            "target_column_excluded": TARGET_COLUMN not in PREDICTOR_COLUMNS,
        },
        "target_and_date_conventions": {
            "row_date": "Forecast-origin date D in Asia/Kolkata.",
            "target_date": "Exact next calendar date D+1; aqi_next_day.",
            "predictor_cutoff": "23:00 Asia/Kolkata on origin date D.",
            "aqi_current_day_available_at_origin": True,
            "feature_pipeline_checks": {
                "exact_calendar_day_aqi_lags": True,
                "aqi_rolling_means_exclude_current_and_future_dates": True,
                "origin_day_environmental_data_cutoff_inclusive": "23:00 IST",
                "target_day_environmental_data_used_as_predictors": False,
                "station_grouping_prevents_cross_station_contamination": True,
            },
        },
        "chronological_validation": {
            "method": "Three expanding-window, calendar-date folds; no shuffled split.",
            "one_day_purge_reason": (
                "The target is the next calendar day's AQI; training targets "
                "must precede the validation target period."
            ),
            "folds": fold_reports,
        },
        "search": {
            "algorithm": "sklearn.model_selection.ParameterSampler",
            "candidate_count": len(candidates),
            "search_seed": search_seed,
            "primary_selection_metric": "pooled out-of-fold MAE",
            "secondary_metrics": ["RMSE", "R2"],
            "maximum_boosting_rounds": max_boosting_rounds,
            "early_stopping_rounds": early_stopping_rounds,
            "early_stopping_metric": EARLY_STOPPING_METRIC,
            "early_stopping_api": (
                "XGBoost 3.x: early_stopping_rounds in XGBRegressor constructor; "
                "fit receives one chronological eval_set and verbose=False."
            ),
            "fixed_parameters": {
                "objective": "reg:squarederror",
                "eval_metric": "mae",
                "tree_method": "hist",
                "random_state": 42,
                "n_jobs": -1,
            },
            "searched_ranges": SEARCH_SPACE,
        },
        "selected_candidate": {
            "candidate_id": selected_id,
            "hyperparameters": selected_parameters,
            "fold_best_boosting_rounds": selected_best_rounds,
            "final_boosting_rounds": final_boosting_rounds,
            "final_round_selection": (
                "Median of fold-specific best boosting-round counts."
            ),
            "pooled_oof_metrics": selected["pooled_metrics"],
            "fold_metrics": selected["folds"],
        },
        "candidate_results": candidate_records,
        "training_vs_validation_performance": training_diagnostics,
        "cv_model_comparison": cv_comparison,
        "cv_paired_error_comparison_tuned_xgboost_vs_experimental_rf": paired_summary,
        "selected_oof_diagnostics": {
            "severe_events": severe_summary,
            "category_diagnostics_csv": diagnostic_paths[
                "selected_category_performance.csv"
            ],
            "station_diagnostics_csv": diagnostic_paths[
                "selected_station_performance.csv"
            ],
            "target_month_diagnostics_csv": diagnostic_paths[
                "selected_target_month_performance.csv"
            ],
        },
        "comparison_models": {
            "fixed_experimental_xgboost": FIXED_XGBOOST_PARAMETERS,
            "experimental_random_forest": RANDOM_FOREST_PARAMETERS,
            "persistence": "prediction = aqi_current_day",
        },
        "artifacts": {
            "search_results_csv": str(search_results_path),
            "candidate_oof_predictions": diagnostic_paths[
                "candidate_out_of_fold_predictions.parquet"
            ],
            "diagnostics_directory": str(diagnostics_directory),
            "2024_evaluation_report": str(final_results_path),
            "2024_predictions": str(predictions_path),
        },
        "software_versions": {
            "xgboost": xgboost.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "infinite_predictors_converted_to_native_missing": {
            "2018_2023_cv_rows": cv_data.attrs.get(
                "infinite_predictor_values_converted_to_missing", {}
            ),
            "2024_validation_rows": final_validation_data.attrs.get(
                "infinite_predictor_values_converted_to_missing", {}
            ),
        },
        "methodological_caveats": [
            "The same 2021–2023 folds select hyperparameters, so selected pooled OOF scores may be optimistic.",
            "The 2024 period has been examined in previous project experiments and is not an untouched holdout.",
            "No 2025 or 2026 records are loaded or used.",
            "All group-level diagnostics are descriptive and were not used for candidate selection.",
        ],
    }
    _write_json(tuning_report, Path(results_path))
    LOGGER.info(
        "Selected %s with pooled OOF MAE %.4f.",
        selected_id,
        selected["pooled_metrics"]["mae"],
    )
    return _json_safe(tuning_report), _json_safe(final_report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_EXPERIMENTAL_DATASET)
    parser.add_argument(
        "--fixed-xgboost-predictions",
        type=Path,
        default=DEFAULT_FIXED_XGBOOST_VALIDATION_PREDICTIONS,
    )
    parser.add_argument(
        "--baseline-rf-predictions",
        type=Path,
        default=DEFAULT_RANDOM_FOREST_VALIDATION_PREDICTIONS,
    )
    parser.add_argument(
        "--linear-predictions",
        type=Path,
        default=DEFAULT_LINEAR_VALIDATION_PREDICTIONS,
    )
    parser.add_argument(
        "--persistence-predictions",
        type=Path,
        default=DEFAULT_PERSISTENCE_VALIDATION_PREDICTIONS,
    )
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument(
        "--search-results",
        type=Path,
        default=DEFAULT_SEARCH_RESULTS,
    )
    parser.add_argument(
        "--final-results",
        type=Path,
        default=DEFAULT_2024_RESULTS,
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=DEFAULT_2024_PREDICTIONS,
    )
    parser.add_argument(
        "--diagnostics-directory",
        type=Path,
        default=DEFAULT_DIAGNOSTICS,
    )
    parser.add_argument("--search-iterations", type=int, default=SEARCH_ITERATIONS)
    parser.add_argument("--search-seed", type=int, default=SEARCH_SEED)
    parser.add_argument(
        "--max-boosting-rounds",
        type=int,
        default=MAX_BOOSTING_ROUNDS,
    )
    parser.add_argument(
        "--early-stopping-rounds",
        type=int,
        default=EARLY_STOPPING_ROUNDS,
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run_tuning(
        dataset_path=args.dataset,
        fixed_xgboost_predictions_path=args.fixed_xgboost_predictions,
        baseline_rf_predictions_path=args.baseline_rf_predictions,
        linear_predictions_path=args.linear_predictions,
        persistence_predictions_path=args.persistence_predictions,
        results_path=args.results,
        search_results_path=args.search_results,
        final_results_path=args.final_results,
        predictions_path=args.predictions,
        diagnostics_directory=args.diagnostics_directory,
        search_iterations=args.search_iterations,
        search_seed=args.search_seed,
        max_boosting_rounds=args.max_boosting_rounds,
        early_stopping_rounds=args.early_stopping_rounds,
    )


if __name__ == "__main__":
    main()
