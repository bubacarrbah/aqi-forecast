"""Evaluate residual-target XGBoost AQI forecasting chronologically."""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

from src.evaluation.error_analysis import classify_aqi
from src.evaluation.tune_xgboost import (
    ACTUAL_COLUMN,
    CURRENT_AQI_COLUMN,
    DATE_COLUMN,
    KEY_COLUMNS,
    PREDICTOR_COLUMNS,
    PREDICTION_COLUMN,
    TARGET_COLUMN,
    TemporalFold,
    _load_date_range,
    build_temporal_folds,
)
from src.evaluation.two_stage_aqi_forecasting import (
    _load_cv_comparison_predictions,
    _regressor_parameters,
    _selected_configuration,
)
from src.models.baseline import DEFAULT_VALIDATION_PREDICTIONS
from src.models.random_forest import train_random_forest


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXPERIMENTAL_DATASET = (
    PROJECT_ROOT / "data" / "processed" / "experimental_forecasting_dataset.parquet"
)
DEFAULT_TUNING_REPORT = PROJECT_ROOT / "reports" / "xgboost_tuning_results.json"
DEFAULT_CV_COMPARISON = (
    PROJECT_ROOT
    / "reports"
    / "diagnostics"
    / "xgboost_tuning"
    / "cv_model_comparison.csv"
)
DEFAULT_TUNED_2024_PREDICTIONS = (
    PROJECT_ROOT / "data" / "processed" / "tuned_xgboost_2024_predictions.parquet"
)
DEFAULT_PERSISTENCE_2024_PREDICTIONS = DEFAULT_VALIDATION_PREDICTIONS
DEFAULT_CV_PREDICTIONS = (
    PROJECT_ROOT / "data" / "processed" / "residual_learning_cv_predictions.parquet"
)
DEFAULT_2024_PREDICTIONS = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "residual_learning_2024_predictions.parquet"
)
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "residual_learning_evaluation.json"
DEFAULT_DIAGNOSTICS = (
    PROJECT_ROOT / "reports" / "diagnostics" / "residual_learning"
)

RESIDUAL_COLUMN = "aqi_change_next_day"
RESIDUAL_PREDICTION_COLUMN = "predicted_aqi_change"
RESIDUAL_AQI_PREDICTION = "residual_xgboost_prediction"
DIRECT_XGBOOST_PREDICTION = "direct_tuned_xgboost_prediction"
EXPERIMENTAL_RF_PREDICTION = "experimental_random_forest_prediction"
PERSISTENCE_PREDICTION = "persistence_prediction"
MODEL_COLUMNS = {
    "residual_xgboost": RESIDUAL_AQI_PREDICTION,
    "direct_tuned_xgboost": DIRECT_XGBOOST_PREDICTION,
    "experimental_random_forest": EXPERIMENTAL_RF_PREDICTION,
    "persistence": PERSISTENCE_PREDICTION,
}
CV_MODEL_NAMES = {
    "existing_tuned_xgboost": "direct_tuned_xgboost",
    "existing_experimental_random_forest": "experimental_random_forest",
    "persistence": "persistence",
}
CATEGORY_ORDER = (
    "Good",
    "Satisfactory",
    "Moderate",
    "Poor",
    "Very Poor",
    "Severe",
)
AQI_CHANGE_BINS = (-np.inf, -200, -100, -50, -20, 20, 50, 100, 200, np.inf)
AQI_CHANGE_LABELS = (
    "(-inf,-200]",
    "(-200,-100]",
    "(-100,-50]",
    "(-50,-20]",
    "(-20,20]",
    "(20,50]",
    "(50,100]",
    "(100,200]",
    "(200,inf)",
)
EXPECTED_COLUMNS = (
    *KEY_COLUMNS,
    "target_date",
    ACTUAL_COLUMN,
    CURRENT_AQI_COLUMN,
    RESIDUAL_COLUMN,
    RESIDUAL_PREDICTION_COLUMN,
    "actual_category",
    *MODEL_COLUMNS.values(),
)


def _read_json(path: Path) -> dict[str, object]:
    if not Path(path).is_file():
        raise FileNotFoundError(f"Tuning report not found: {path}")
    with Path(path).open(encoding="utf-8") as stream:
        result = json.load(stream)
    if not isinstance(result, dict):
        raise ValueError(f"Tuning report must contain an object: {path}")
    return result


def _validate_predictors() -> None:
    if len(PREDICTOR_COLUMNS) != 41 or len(set(PREDICTOR_COLUMNS)) != 41:
        raise ValueError("Residual XGBoost requires the ordered 41 predictors.")
    forbidden = [
        feature
        for feature in PREDICTOR_COLUMNS
        if feature == TARGET_COLUMN
        or "target" in feature.lower()
        or "next_day" in feature.lower()
        or feature in {"station_id", "station_name", "agency", DATE_COLUMN}
    ]
    if forbidden:
        raise ValueError(f"Forbidden residual-model predictors: {forbidden}")
    if CURRENT_AQI_COLUMN not in PREDICTOR_COLUMNS:
        raise ValueError("Current-day AQI must be part of the 41 predictors.")


def _selected_model(
    tuning_report: dict[str, object],
) -> tuple[dict[str, object], int, str]:
    parameters, rounds, candidate = _selected_configuration(tuning_report)
    if rounds != 336:
        raise ValueError(f"Expected the selected 336 boosting rounds, found {rounds}.")
    return parameters, rounds, candidate


def _with_residual_target(frame: pd.DataFrame) -> pd.DataFrame:
    required = {TARGET_COLUMN, CURRENT_AQI_COLUMN, *PREDICTOR_COLUMNS}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Residual data is missing columns: {missing}")
    result = frame.copy()
    target = result[TARGET_COLUMN].to_numpy(dtype="float64", na_value=np.nan)
    current = result[CURRENT_AQI_COLUMN].to_numpy(dtype="float64", na_value=np.nan)
    valid_current = np.isfinite(current)
    valid_target = np.isfinite(target)
    result[RESIDUAL_COLUMN] = np.where(
        valid_current & valid_target,
        target - current,
        np.nan,
    )
    if not np.allclose(
        result.loc[valid_current & valid_target, RESIDUAL_COLUMN].to_numpy(
            dtype="float64"
        ),
        target[valid_current & valid_target] - current[valid_current & valid_target],
        rtol=0.0,
        atol=0.0,
    ):
        raise ValueError("Residual target does not equal next-day AQI minus current AQI.")
    return result


def _fit_residual_model(
    training: pd.DataFrame,
    parameters: dict[str, object],
) -> XGBRegressor:
    if RESIDUAL_COLUMN not in training:
        raise ValueError("Residual target has not been constructed.")
    residual = training[RESIDUAL_COLUMN].to_numpy(
        dtype="float64",
        na_value=np.nan,
    )
    eligible = (
        np.isfinite(residual)
        & np.isfinite(
            training[CURRENT_AQI_COLUMN].to_numpy(
                dtype="float64",
                na_value=np.nan,
            )
        )
    )
    if not eligible.any():
        raise ValueError("No rows have both valid target and current-day AQI.")
    model = XGBRegressor(**parameters)
    model.fit(
        training.loc[eligible, list(PREDICTOR_COLUMNS)],
        residual[eligible],
    )
    return model


def _predict_residual_model(
    model: XGBRegressor,
    rows: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    current = rows[CURRENT_AQI_COLUMN].to_numpy(
        dtype="float64",
        na_value=np.nan,
    )
    eligible = np.isfinite(current)
    predicted_change = np.full(len(rows), np.nan, dtype="float64")
    predicted_aqi = np.full(len(rows), np.nan, dtype="float64")
    if eligible.any():
        change = model.predict(rows.loc[eligible, list(PREDICTOR_COLUMNS)])
        if not np.isfinite(change).all():
            raise ValueError("Residual XGBoost produced non-finite predictions.")
        predicted_change[eligible] = change
        predicted_aqi[eligible] = current[eligible] + change
    return predicted_change, predicted_aqi


def _metric_summary(
    actual: Sequence[float],
    predicted: Sequence[float],
) -> dict[str, float | int | None]:
    actual_values = np.asarray(actual, dtype="float64").reshape(-1)
    predicted_values = np.asarray(predicted, dtype="float64").reshape(-1)
    valid = np.isfinite(actual_values) & np.isfinite(predicted_values)
    actual_values = actual_values[valid]
    predicted_values = predicted_values[valid]
    count = len(actual_values)
    if not count:
        return {
            "evaluated_rows": 0,
            "mae": None,
            "rmse": None,
            "r2": None,
            "mean_signed_error": None,
        }
    errors = predicted_values - actual_values
    return {
        "evaluated_rows": count,
        "mae": float(mean_absolute_error(actual_values, predicted_values)),
        "rmse": float(mean_squared_error(actual_values, predicted_values) ** 0.5),
        "r2": float(r2_score(actual_values, predicted_values)) if count > 1 else None,
        "mean_signed_error": float(errors.mean()),
    }


def _comparison_summary(frame: pd.DataFrame) -> dict[str, object]:
    valid_target_rows = int(
        np.isfinite(frame[ACTUAL_COLUMN].to_numpy(dtype="float64")).sum()
    )
    valid_current_rows = int(
        np.isfinite(
            frame[CURRENT_AQI_COLUMN].to_numpy(
                dtype="float64",
                na_value=np.nan,
            )
        ).sum()
    )
    full: dict[str, object] = {}
    shared_mask = np.ones(len(frame), dtype=bool)
    for model_name, prediction_column in MODEL_COLUMNS.items():
        predicted = frame[prediction_column].to_numpy(
            dtype="float64",
            na_value=np.nan,
        )
        finite = np.isfinite(predicted)
        shared_mask &= finite
        full[model_name] = {
            "valid_target_rows": valid_target_rows,
            "valid_current_day_aqi_rows": valid_current_rows,
            "evaluated_rows": int(finite.sum()),
            "coverage_percent_of_valid_targets": (
                float(finite.sum() / valid_target_rows * 100)
                if valid_target_rows
                else 0.0
            ),
            **_metric_summary(frame[ACTUAL_COLUMN], predicted),
        }
    shared = frame.loc[shared_mask]
    return {
        "valid_target_rows": valid_target_rows,
        "valid_current_day_aqi_rows": valid_current_rows,
        "missing_current_day_aqi_rows": valid_target_rows - valid_current_rows,
        "residual_model_coverage_percent": (
            float(valid_current_rows / valid_target_rows * 100)
            if valid_target_rows
            else 0.0
        ),
        "full_valid_target_cohort": full,
        "common_all_model_cohort": {
            "evaluated_rows": len(shared),
            "station_date_and_actual_aqi_alignment_verified": True,
            "models": {
                model_name: _metric_summary(
                    shared[ACTUAL_COLUMN],
                    shared[column],
                )
                for model_name, column in MODEL_COLUMNS.items()
            },
        },
    }


def _prediction_frame(
    rows: pd.DataFrame,
    predicted_change: np.ndarray,
    residual_prediction: np.ndarray,
    *,
    period: str,
    fold_name: str | None = None,
) -> pd.DataFrame:
    if len(rows) != len(predicted_change) or len(rows) != len(residual_prediction):
        raise ValueError("Residual predictions do not align to source rows.")
    actual = rows[TARGET_COLUMN].to_numpy(dtype="float64")
    current = rows[CURRENT_AQI_COLUMN].to_numpy(dtype="float64", na_value=np.nan)
    residual = np.full(len(rows), np.nan, dtype="float64")
    eligible = np.isfinite(current) & np.isfinite(actual)
    residual[eligible] = actual[eligible] - current[eligible]
    result = pd.DataFrame(
        {
            "station_id": rows["station_id"].astype("string").to_numpy(),
            DATE_COLUMN: pd.DatetimeIndex(rows[DATE_COLUMN]),
            "target_date": pd.DatetimeIndex(
                rows[DATE_COLUMN] + pd.Timedelta(days=1)
            ),
            ACTUAL_COLUMN: actual,
            CURRENT_AQI_COLUMN: current,
            RESIDUAL_COLUMN: residual,
            RESIDUAL_PREDICTION_COLUMN: predicted_change,
            "actual_category": pd.Series(actual).map(classify_aqi).to_numpy(),
            RESIDUAL_AQI_PREDICTION: residual_prediction,
            "period": period,
        }
    )
    if fold_name is not None:
        result.insert(0, "fold", fold_name)
    return result


def _assert_origin_and_target_rows(
    reference: pd.DataFrame,
    saved: pd.DataFrame,
    *,
    description: str,
) -> pd.DataFrame:
    left = reference.loc[
        :, [*KEY_COLUMNS, TARGET_COLUMN, CURRENT_AQI_COLUMN]
    ].copy()
    right = saved.copy()
    left["station_id"] = left["station_id"].astype("string")
    right["station_id"] = right["station_id"].astype("string")
    left[DATE_COLUMN] = pd.to_datetime(left[DATE_COLUMN], errors="raise")
    right[DATE_COLUMN] = pd.to_datetime(right[DATE_COLUMN], errors="raise")
    if right.duplicated(list(KEY_COLUMNS)).any():
        raise ValueError(f"{description} contains duplicate station/date keys.")
    actual_column = ACTUAL_COLUMN if ACTUAL_COLUMN in right else TARGET_COLUMN
    if actual_column not in right:
        raise ValueError(f"{description} lacks actual target AQI.")
    rename_columns = {actual_column: "_saved_actual_aqi"}
    if CURRENT_AQI_COLUMN in right:
        rename_columns[CURRENT_AQI_COLUMN] = "_saved_current_aqi"
    right = right.rename(columns=rename_columns)
    joined = left.merge(
        right,
        on=list(KEY_COLUMNS),
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if len(joined) != len(left) or not joined["_merge"].eq("both").all():
        raise ValueError(f"{description} does not exactly cover station/date keys.")
    if not np.allclose(
        joined["_saved_actual_aqi"].to_numpy(dtype="float64"),
        joined[TARGET_COLUMN].to_numpy(dtype="float64"),
        rtol=1e-12,
        atol=1e-8,
    ):
        raise ValueError(f"{description} actual AQI differs from the source dataset.")
    if "_saved_current_aqi" in joined and not np.allclose(
        joined["_saved_current_aqi"].to_numpy(dtype="float64"),
        joined[CURRENT_AQI_COLUMN].to_numpy(dtype="float64"),
        rtol=1e-12,
        atol=1e-8,
        equal_nan=True,
    ):
        raise ValueError(f"{description} current-day AQI differs from the source.")
    return joined


def _join_cv_benchmarks(
    residual_predictions: pd.DataFrame,
    saved_comparisons: pd.DataFrame,
) -> pd.DataFrame:
    result = residual_predictions.copy()
    for model_name, group in saved_comparisons.groupby("model", sort=False):
        output_column = MODEL_COLUMNS[CV_MODEL_NAMES[model_name]]
        reference = result.loc[
            :, ["fold", *KEY_COLUMNS, ACTUAL_COLUMN]
        ]
        merged = group.loc[
            :, ["fold", *KEY_COLUMNS, ACTUAL_COLUMN, PREDICTION_COLUMN]
        ].merge(
            reference,
            on=["fold", *KEY_COLUMNS],
            how="left",
            validate="one_to_one",
            suffixes=("_saved", "_reference"),
            indicator=True,
        )
        if not merged["_merge"].eq("both").all() or not np.allclose(
            merged[f"{ACTUAL_COLUMN}_saved"].to_numpy(dtype="float64"),
            merged[f"{ACTUAL_COLUMN}_reference"].to_numpy(dtype="float64"),
            rtol=1e-12,
            atol=1e-8,
        ):
            raise ValueError(f"CV {model_name} differs from residual cohort actuals.")
        mapped = group.rename(columns={PREDICTION_COLUMN: output_column})
        result = result.merge(
            mapped.loc[:, ["fold", *KEY_COLUMNS, output_column]],
            on=["fold", *KEY_COLUMNS],
            how="left",
            validate="one_to_one",
        )
    return result


def _load_2024_benchmarks(
    *,
    training: pd.DataFrame,
    validation: pd.DataFrame,
    tuned_path: Path,
    persistence_path: Path,
) -> tuple[pd.DataFrame, int]:
    tuned_saved = pd.read_parquet(tuned_path, engine="pyarrow")
    if PREDICTION_COLUMN not in tuned_saved and "prediction" in tuned_saved:
        tuned_saved = tuned_saved.rename(columns={"prediction": PREDICTION_COLUMN})
    _assert_origin_and_target_rows(
        validation,
        tuned_saved,
        description="Saved tuned XGBoost 2024 predictions",
    )
    tuned = tuned_saved.loc[
        :, [*KEY_COLUMNS, PREDICTION_COLUMN]
    ].rename(columns={PREDICTION_COLUMN: DIRECT_XGBOOST_PREDICTION})
    tuned["station_id"] = tuned["station_id"].astype("string")
    tuned[DATE_COLUMN] = pd.to_datetime(tuned[DATE_COLUMN], errors="raise")

    persistence_saved = pd.read_parquet(persistence_path, engine="pyarrow")
    if "prediction" in persistence_saved and PREDICTION_COLUMN not in persistence_saved:
        persistence_saved = persistence_saved.rename(
            columns={"prediction": PREDICTION_COLUMN}
        )
    if TARGET_COLUMN in persistence_saved and ACTUAL_COLUMN not in persistence_saved:
        persistence_saved = persistence_saved.rename(
            columns={TARGET_COLUMN: ACTUAL_COLUMN}
        )
    current_rows = validation.loc[
        np.isfinite(
            validation[CURRENT_AQI_COLUMN].to_numpy(
                dtype="float64",
                na_value=np.nan,
            )
        )
    ]
    _assert_origin_and_target_rows(
        current_rows,
        persistence_saved,
        description="Saved persistence 2024 predictions",
    )
    if not np.allclose(
        persistence_saved[PREDICTION_COLUMN].to_numpy(dtype="float64"),
        persistence_saved[CURRENT_AQI_COLUMN].to_numpy(dtype="float64"),
        rtol=1e-12,
        atol=1e-8,
    ):
        raise ValueError("Persistence values must equal current-day AQI.")

    result = validation.merge(
        tuned.loc[:, [*KEY_COLUMNS, DIRECT_XGBOOST_PREDICTION]],
        on=list(KEY_COLUMNS),
        how="left",
        validate="one_to_one",
    )
    result = result.merge(
        persistence_saved.loc[
            :, [*KEY_COLUMNS, PREDICTION_COLUMN]
        ].rename(columns={PREDICTION_COLUMN: PERSISTENCE_PREDICTION}),
        on=list(KEY_COLUMNS),
        how="left",
        validate="one_to_one",
    )
    forest = train_random_forest(training, list(PREDICTOR_COLUMNS))
    result[EXPERIMENTAL_RF_PREDICTION] = forest.predict(
        validation.loc[:, list(PREDICTOR_COLUMNS)]
    )
    return result, len(training)


def _with_outcomes(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["actual_aqi_change"] = (
        result[ACTUAL_COLUMN] - result[CURRENT_AQI_COLUMN]
    )
    result["absolute_actual_aqi_change"] = result["actual_aqi_change"].abs()
    result["aqi_change_range"] = pd.cut(
        result["actual_aqi_change"],
        bins=AQI_CHANGE_BINS,
        labels=AQI_CHANGE_LABELS,
        right=True,
        include_lowest=True,
    )
    result["target_month"] = pd.to_datetime(result["target_date"]).dt.month
    for model_name, prediction_column in MODEL_COLUMNS.items():
        result[f"{model_name}_signed_error"] = (
            result[prediction_column] - result[ACTUAL_COLUMN]
        )
        result[f"{model_name}_absolute_error"] = result[
            f"{model_name}_signed_error"
        ].abs()
    return result


def _diagnostic_table(
    frame: pd.DataFrame,
    *,
    group_column: str,
    period: str,
    current_required: bool,
) -> pd.DataFrame:
    data = frame
    if current_required:
        data = data.loc[np.isfinite(data[CURRENT_AQI_COLUMN].to_numpy(dtype="float64"))]
    records: list[dict[str, object]] = []
    for value, group in data.groupby(group_column, observed=False, dropna=False):
        shared_mask = np.ones(len(group), dtype=bool)
        for prediction_column in MODEL_COLUMNS.values():
            shared_mask &= np.isfinite(
                group[prediction_column].to_numpy(dtype="float64", na_value=np.nan)
            )
        for cohort, cohort_frame in (
            ("available_model_rows", group),
            ("common_all_model_cohort", group.loc[shared_mask]),
        ):
            for model_name, prediction_column in MODEL_COLUMNS.items():
                metrics = _metric_summary(
                    cohort_frame[ACTUAL_COLUMN],
                    cohort_frame[prediction_column],
                )
                records.append(
                    {
                        "period": period,
                        "group": value,
                        "cohort": cohort,
                        "model": model_name,
                        "group_rows": len(group),
                        "common_cohort_rows": int(shared_mask.sum()),
                        **metrics,
                    }
                )
    return pd.DataFrame(records)


def _severe_table(frame: pd.DataFrame, *, period: str) -> pd.DataFrame:
    severe = frame.loc[frame["actual_category"].eq("Severe")].copy()
    common = np.ones(len(severe), dtype=bool)
    for prediction_column in MODEL_COLUMNS.values():
        common &= np.isfinite(
            severe[prediction_column].to_numpy(dtype="float64", na_value=np.nan)
        )
    records: list[dict[str, object]] = []
    for cohort, data in (
        ("all_severe_targets", severe),
        ("common_all_model_severe_cohort", severe.loc[common]),
    ):
        for model_name, prediction_column in MODEL_COLUMNS.items():
            records.append(
                {
                    "period": period,
                    "cohort": cohort,
                    "model": model_name,
                    "severe_targets": len(severe),
                    "common_severe_targets": int(common.sum()),
                    **_metric_summary(data[ACTUAL_COLUMN], data[prediction_column]),
                }
            )
    return pd.DataFrame(records)


def _classification_table(frame: pd.DataFrame, *, period: str) -> pd.DataFrame:
    categories = frame.loc[frame["actual_category"].notna()]
    records: list[dict[str, object]] = []
    for category, group in categories.groupby("actual_category", sort=False):
        shared_mask = np.ones(len(group), dtype=bool)
        for prediction_column in MODEL_COLUMNS.values():
            shared_mask &= np.isfinite(
                group[prediction_column].to_numpy(dtype="float64", na_value=np.nan)
            )
        for cohort, data in (
            ("available_model_rows", group),
            ("common_all_model_cohort", group.loc[shared_mask]),
        ):
            for model_name, prediction_column in MODEL_COLUMNS.items():
                records.append(
                    {
                        "period": period,
                        "aqi_category": category,
                        "cohort": cohort,
                        "model": model_name,
                        "category_rows": len(group),
                        **_metric_summary(data[ACTUAL_COLUMN], data[prediction_column]),
                    }
                )
    return pd.DataFrame(records)


def _temporal_report(fold: TemporalFold) -> dict[str, object]:
    train_targets = fold.train[DATE_COLUMN] + pd.Timedelta(days=1)
    validation_targets = fold.validation[DATE_COLUMN] + pd.Timedelta(days=1)
    if train_targets.max() >= validation_targets.min():
        raise ValueError(f"{fold.name} violates one-day target-date purge.")
    train_keys = pd.MultiIndex.from_frame(fold.train.loc[:, list(KEY_COLUMNS)])
    validation_keys = pd.MultiIndex.from_frame(
        fold.validation.loc[:, list(KEY_COLUMNS)]
    )
    if len(train_keys.intersection(validation_keys)):
        raise ValueError(f"{fold.name} crosses station/date rows.")
    return {
        "training_origin_date_range": [
            fold.train[DATE_COLUMN].min().date().isoformat(),
            fold.train[DATE_COLUMN].max().date().isoformat(),
        ],
        "validation_origin_date_range": [
            fold.validation[DATE_COLUMN].min().date().isoformat(),
            fold.validation[DATE_COLUMN].max().date().isoformat(),
        ],
        "training_target_date_range": [
            train_targets.min().date().isoformat(),
            train_targets.max().date().isoformat(),
        ],
        "validation_target_date_range": [
            validation_targets.min().date().isoformat(),
            validation_targets.max().date().isoformat(),
        ],
        "target_date_purge_verified": True,
        "station_date_overlap": False,
    }


def _json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if value is pd.NA or value is pd.NaT:
        return None
    return value


def _atomic_write(path: Path, writer) -> None:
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
    def writer(temporary: Path) -> None:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(_json_safe(report), stream, indent=2, allow_nan=False)
            stream.write("\n")

    _atomic_write(path, writer)


def _write_outputs(
    *,
    report: dict[str, object],
    cv_predictions: pd.DataFrame,
    validation_predictions: pd.DataFrame,
    diagnostics: dict[str, pd.DataFrame],
    report_path: Path,
    cv_predictions_path: Path,
    validation_predictions_path: Path,
    diagnostics_directory: Path,
) -> None:
    destinations = [
        report_path,
        cv_predictions_path,
        validation_predictions_path,
        diagnostics_directory,
    ]
    existing = [str(path) for path in destinations if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing residual-learning artifacts: "
            + ", ".join(existing)
        )
    diagnostics_directory.mkdir(parents=True, exist_ok=False)
    for filename, table in diagnostics.items():
        _atomic_write(
            diagnostics_directory / filename,
            lambda temporary, output=table: output.to_csv(
                temporary,
                index=False,
                float_format="%.8f",
            ),
        )
    _atomic_write(
        cv_predictions_path,
        lambda temporary: cv_predictions.to_parquet(
            temporary,
            index=False,
            engine="pyarrow",
        ),
    )
    _atomic_write(
        validation_predictions_path,
        lambda temporary: validation_predictions.to_parquet(
            temporary,
            index=False,
            engine="pyarrow",
        ),
    )
    _write_json(report, report_path)


def run_residual_learning(
    *,
    dataset_path: Path = DEFAULT_EXPERIMENTAL_DATASET,
    tuning_report_path: Path = DEFAULT_TUNING_REPORT,
    cv_comparison_path: Path = DEFAULT_CV_COMPARISON,
    tuned_2024_predictions_path: Path = DEFAULT_TUNED_2024_PREDICTIONS,
    persistence_2024_predictions_path: Path = DEFAULT_PERSISTENCE_2024_PREDICTIONS,
    report_path: Path = DEFAULT_REPORT,
    cv_predictions_path: Path = DEFAULT_CV_PREDICTIONS,
    validation_predictions_path: Path = DEFAULT_2024_PREDICTIONS,
    diagnostics_directory: Path = DEFAULT_DIAGNOSTICS,
) -> dict[str, object]:
    """Fit residual AQI models on chronological folds and evaluate 2024."""
    _validate_predictors()
    tuning_report = _read_json(Path(tuning_report_path))
    selected_parameters, boosting_rounds, candidate_id = _selected_model(
        tuning_report
    )
    model_parameters = _regressor_parameters(
        selected_parameters,
        boosting_rounds,
    )
    dataset = _load_date_range(
        Path(dataset_path),
        start="2018-01-01",
        end_exclusive="2025-01-01",
    )
    if dataset[DATE_COLUMN].dt.year.max() > 2024:
        raise ValueError("No origin rows after 2024 may be loaded.")
    dataset = dataset.loc[
        np.isfinite(dataset[TARGET_COLUMN].to_numpy(dtype="float64", na_value=np.nan))
    ].copy()
    dataset = _with_residual_target(dataset)
    cv_data = dataset.loc[dataset[DATE_COLUMN].dt.year.between(2018, 2023)]
    folds = build_temporal_folds(cv_data)
    if len(folds) != 3:
        raise ValueError("Expected the three established chronological CV folds.")
    saved_cv = _load_cv_comparison_predictions(
        Path(cv_comparison_path),
        selected_candidate_id=candidate_id,
    )
    cv_frames: list[pd.DataFrame] = []
    cv_fold_reports: dict[str, object] = {}
    for fold in folds:
        model = _fit_residual_model(fold.train, model_parameters)
        change, reconstructed = _predict_residual_model(model, fold.validation)
        prediction_frame = _prediction_frame(
            fold.validation,
            change,
            reconstructed,
            period="cv",
            fold_name=fold.name,
        )
        prediction_frame = _join_cv_benchmarks(
            prediction_frame,
            saved_cv.loc[saved_cv["fold"].eq(fold.name)],
        )
        cv_frames.append(prediction_frame)
        cv_fold_reports[fold.name] = {
            **_temporal_report(fold),
            "training_valid_target_rows": len(fold.train),
            "training_rows_with_valid_current_aqi": int(
                fold.train[RESIDUAL_COLUMN].notna().sum()
            ),
            "validation_valid_target_rows": len(fold.validation),
            "validation_rows_with_valid_current_aqi": int(
                fold.validation[CURRENT_AQI_COLUMN].notna().sum()
            ),
            "regression": _comparison_summary(prediction_frame),
        }
    cv_predictions = pd.concat(cv_frames, ignore_index=True)

    training = dataset.loc[dataset[DATE_COLUMN].dt.year.between(2018, 2023)]
    validation = dataset.loc[dataset[DATE_COLUMN].dt.year.eq(2024)]
    if training.empty or validation.empty:
        raise ValueError("Both 2018–2023 training and 2024 validation are required.")
    final_target_dates = training[DATE_COLUMN] + pd.Timedelta(days=1)
    validation_target_dates = validation[DATE_COLUMN] + pd.Timedelta(days=1)
    if final_target_dates.max() >= validation_target_dates.min():
        raise ValueError("Final training violates one-day 2024 target-date purge.")
    final_model = _fit_residual_model(training, model_parameters)
    final_change, final_prediction = _predict_residual_model(final_model, validation)
    validation_predictions = _prediction_frame(
        validation,
        final_change,
        final_prediction,
        period="2024",
    )
    external_2024, random_forest_training_rows = _load_2024_benchmarks(
        training=training,
        validation=validation,
        tuned_path=Path(tuned_2024_predictions_path),
        persistence_path=Path(persistence_2024_predictions_path),
    )
    external_2024["station_id"] = external_2024["station_id"].astype("string")
    external_2024[DATE_COLUMN] = pd.to_datetime(
        external_2024[DATE_COLUMN], errors="raise"
    )
    validation_predictions = validation_predictions.merge(
        external_2024.loc[
            :,
            [
                *KEY_COLUMNS,
                DIRECT_XGBOOST_PREDICTION,
                EXPERIMENTAL_RF_PREDICTION,
                PERSISTENCE_PREDICTION,
            ],
        ],
        on=list(KEY_COLUMNS),
        how="left",
        validate="one_to_one",
    )

    cv_summary = _comparison_summary(cv_predictions)
    validation_summary = _comparison_summary(validation_predictions)
    cv_report: dict[str, object] = {
        "folds": cv_fold_reports,
        "pooled_validation": cv_summary,
    }
    cv_outcomes = _with_outcomes(cv_predictions)
    validation_outcomes = _with_outcomes(validation_predictions)
    diagnostics: dict[str, pd.DataFrame] = {}
    for label, column, need_current in (
        ("aqi_category", "actual_category", False),
        ("station", "station_id", False),
        ("target_month", "target_month", False),
        ("aqi_change_range", "aqi_change_range", True),
    ):
        source_cv = cv_outcomes
        source_validation = validation_outcomes
        if column in {"target_month", "aqi_change_range"}:
            source_cv = source_cv.assign(
                target_month=pd.to_datetime(source_cv["target_date"]).dt.month
            )
            source_validation = source_validation.assign(
                target_month=pd.to_datetime(source_validation["target_date"]).dt.month
            )
        diagnostics[f"cv_{label}_performance.csv"] = _diagnostic_table(
            source_cv,
            group_column=column,
            period="cv_pooled",
            current_required=need_current,
        )
        diagnostics[f"2024_{label}_performance.csv"] = _diagnostic_table(
            source_validation,
            group_column=column,
            period="2024",
            current_required=need_current,
        )
    diagnostics["cv_severe_performance.csv"] = _severe_table(
        cv_outcomes,
        period="cv_pooled",
    )
    diagnostics["2024_severe_performance.csv"] = _severe_table(
        validation_outcomes,
        period="2024",
    )
    diagnostics["cv_actual_aqi_change_distribution.csv"] = (
        cv_outcomes.loc[
            np.isfinite(
                cv_outcomes[CURRENT_AQI_COLUMN].to_numpy(
                    dtype="float64",
                    na_value=np.nan,
                )
            )
        ]
        .groupby("aqi_change_range", observed=False)
        .agg(
            observations=(ACTUAL_COLUMN, "size"),
            mean_actual_aqi_change=("actual_aqi_change", "mean"),
            median_actual_aqi_change=("actual_aqi_change", "median"),
        )
        .reset_index()
    )
    diagnostics["2024_actual_aqi_change_distribution.csv"] = (
        validation_outcomes.loc[
            np.isfinite(
                validation_outcomes[CURRENT_AQI_COLUMN].to_numpy(
                    dtype="float64",
                    na_value=np.nan,
                )
            )
        ]
        .groupby("aqi_change_range", observed=False)
        .agg(
            observations=(ACTUAL_COLUMN, "size"),
            mean_actual_aqi_change=("actual_aqi_change", "mean"),
            median_actual_aqi_change=("actual_aqi_change", "median"),
        )
        .reset_index()
    )
    report: dict[str, object] = {
        "title": "Controlled residual-learning AQI forecasting experiment",
        "scope": {
            "training_origin_period": "2018–2023",
            "chronological_validation": "2021, 2022, 2023 existing expanding-window folds",
            "final_evaluation": "2024",
            "no_2025_or_2026_origin_rows_loaded": True,
            "target_date_convention": "Origin date D forecasts exact next calendar date D+1.",
            "2024_december_31_target_boundary": (
                "The existing 2024 origin partition includes 2024-12-31, whose "
                "next-day target date is 2025-01-01. No 2025 origin rows are loaded."
            ),
            "ordered_predictors": list(PREDICTOR_COLUMNS),
            "predictor_count": len(PREDICTOR_COLUMNS),
            "target_and_target_derived_predictors_excluded": True,
            "xgboost_native_missing_predictor_handling": True,
        },
        "residual_definition": {
            "name": RESIDUAL_COLUMN,
            "formula": "aqi_next_day - aqi_current_day",
            "forecast_reconstruction": (
                "aqi_current_day + predicted_aqi_change = predicted_next_day_aqi"
            ),
            "training_rows_require_valid_current_day_aqi": True,
            "observations_with_missing_current_aqi_are_not_imputed": True,
        },
        "model_configuration": {
            "selected_candidate_id": candidate_id,
            "selected_hyperparameters": selected_parameters,
            "boosting_rounds": boosting_rounds,
            "parameters": model_parameters,
            "xgboost_version": xgboost.__version__,
            "scikit_learn_version": sklearn.__version__,
        },
        "temporal_integrity": {
            "folds": {
                name: {
                    key: value
                    for key, value in report.items()
                    if key
                    in {
                        "training_origin_date_range",
                        "validation_origin_date_range",
                        "training_target_date_range",
                        "validation_target_date_range",
                        "target_date_purge_verified",
                        "station_date_overlap",
                        "training_valid_target_rows",
                        "training_rows_with_valid_current_aqi",
                        "validation_valid_target_rows",
                        "validation_rows_with_valid_current_aqi",
                    }
                }
                for name, report in cv_fold_reports.items()
            },
            "final_training_period": [
                training[DATE_COLUMN].min().date().isoformat(),
                training[DATE_COLUMN].max().date().isoformat(),
            ],
            "final_validation_period": [
                validation[DATE_COLUMN].min().date().isoformat(),
                validation[DATE_COLUMN].max().date().isoformat(),
            ],
            "final_training_target_date_precedes_validation_target_date": True,
            "station_grouping_verified": True,
            "target_used_as_predictor": False,
        },
        "chronological_validation": cv_report,
        "2024_evaluation": {
            "training_period": "2018–2023",
            "validation_year": 2024,
            "2024_used_for_tuning_or_selection": False,
            "experimental_random_forest_training_rows": random_forest_training_rows,
            **validation_summary,
        },
        "comparison_policy": {
            "full_valid_target_cohort_and_common_cohort_both_reported": True,
            "common_cohort_requires_predictions_from_all_four_methods": True,
            "station_date_actual_aqi_alignment_verified": True,
            "missing_current_aqi_does_not_receive_fallback_prediction": True,
            "prediction_bias_sign_convention": (
                "predicted_aqi - actual_aqi; negative values underpredict."
            ),
        },
        "diagnostics": {
            "csv_files": {
                name: str(Path(diagnostics_directory) / name)
                for name in diagnostics
            },
            "cv_predictions": str(cv_predictions_path),
            "2024_predictions": str(validation_predictions_path),
        },
    }
    _write_outputs(
        report=report,
        cv_predictions=cv_predictions,
        validation_predictions=validation_predictions,
        diagnostics=diagnostics,
        report_path=Path(report_path),
        cv_predictions_path=Path(cv_predictions_path),
        validation_predictions_path=Path(validation_predictions_path),
        diagnostics_directory=Path(diagnostics_directory),
    )
    LOGGER.info("Wrote residual-learning experiment report to %s.", report_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_EXPERIMENTAL_DATASET)
    parser.add_argument("--tuning-report", type=Path, default=DEFAULT_TUNING_REPORT)
    parser.add_argument("--cv-comparison", type=Path, default=DEFAULT_CV_COMPARISON)
    parser.add_argument(
        "--tuned-2024-predictions",
        type=Path,
        default=DEFAULT_TUNED_2024_PREDICTIONS,
    )
    parser.add_argument(
        "--persistence-2024-predictions",
        type=Path,
        default=DEFAULT_PERSISTENCE_2024_PREDICTIONS,
    )
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--cv-predictions", type=Path, default=DEFAULT_CV_PREDICTIONS)
    parser.add_argument(
        "--validation-predictions",
        type=Path,
        default=DEFAULT_2024_PREDICTIONS,
    )
    parser.add_argument(
        "--diagnostics-directory",
        type=Path,
        default=DEFAULT_DIAGNOSTICS,
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run_residual_learning(
        dataset_path=args.dataset,
        tuning_report_path=args.tuning_report,
        cv_comparison_path=args.cv_comparison,
        tuned_2024_predictions_path=args.tuned_2024_predictions,
        persistence_2024_predictions_path=args.persistence_2024_predictions,
        report_path=args.report,
        cv_predictions_path=args.cv_predictions,
        validation_predictions_path=args.validation_predictions,
        diagnostics_directory=args.diagnostics_directory,
    )


if __name__ == "__main__":
    main()
