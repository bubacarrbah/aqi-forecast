"""Evaluate XGBoost on the same 41-feature representation as experimental RF."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost

from src.evaluation.error_analysis import classify_aqi
from src.features.build_features import get_feature_names
from src.features.experimental_features import (
    DEFAULT_OUTPUT as DEFAULT_EXPERIMENTAL_DATASET,
    EXPERIMENTAL_FEATURE_NAMES,
)
from src.models.baseline import DEFAULT_AUDIT
from src.models.experimental_random_forest_evaluation import (
    _assert_same_keys,
    _assert_same_values,
    _error_frame,
    _group_metrics,
    _json_safe,
    _paired_absolute_error_analysis,
    _write_atomically,
    _write_json,
)
from src.models.linear_regression import (
    DEFAULT_VALIDATION_PREDICTIONS as DEFAULT_LINEAR_VALIDATION_PREDICTIONS,
    calculate_metrics,
    predict_partition,
    train_linear_regression,
)
from src.models.prepare_data import DEFAULT_DATASET, PARTITION_PERIODS, partition_dataset
from src.models.random_forest import (
    DEFAULT_VALIDATION_PREDICTIONS as DEFAULT_RANDOM_FOREST_VALIDATION_PREDICTIONS,
    MODEL_PARAMETERS as RANDOM_FOREST_PARAMETERS,
    train_random_forest,
)
from src.models.xgboost_model import (
    MODEL_PARAMETERS as XGBOOST_PARAMETERS,
    sanitize_partition,
    train_xgboost,
)


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = (
    PROJECT_ROOT / "reports" / "experimental_xgboost_2024_evaluation.json"
)
DEFAULT_PREDICTIONS = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "experimental_xgboost_validation_predictions.parquet"
)
DEFAULT_DIAGNOSTICS = (
    PROJECT_ROOT / "reports" / "diagnostics" / "experimental_xgboost_2024"
)
TARGET_COLUMN = "aqi_next_day"
CURRENT_AQI_COLUMN = "aqi_current_day"
ACTUAL_COLUMN = "actual_aqi"
PREDICTION_COLUMN = "predicted_aqi"
KEY_COLUMNS = ("station_id", "date")
PREDICTION_COLUMNS = (
    "station_id",
    "date",
    ACTUAL_COLUMN,
    PREDICTION_COLUMN,
    CURRENT_AQI_COLUMN,
)
def _predictor_order() -> list[str]:
    return [*get_feature_names(), *EXPERIMENTAL_FEATURE_NAMES]


def _validate_feature_datasets(
    baseline: pd.DataFrame,
    experimental: pd.DataFrame,
) -> list[str]:
    predictors = _predictor_order()
    if len(predictors) != 41 or len(set(predictors)) != len(predictors):
        raise ValueError("Experimental model must use 41 unique predictors.")
    if "aqi_next_day" in predictors:
        raise ValueError("The next-day target cannot be used as a predictor.")
    for label, frame, feature_set in (
        ("Baseline", baseline, list(get_feature_names())),
        ("Experimental", experimental, predictors),
    ):
        missing = sorted(
            {*KEY_COLUMNS, TARGET_COLUMN, CURRENT_AQI_COLUMN, *feature_set}
            - set(frame.columns)
        )
        if missing:
            raise ValueError(f"{label} dataset is missing columns: {missing}")
        non_numeric = [
            feature
            for feature in feature_set
            if not pd.api.types.is_numeric_dtype(frame[feature])
        ]
        if non_numeric:
            raise ValueError(
                f"{label} predictors must be numeric: {non_numeric}"
            )
    return predictors


def _assert_original_columns_match(
    baseline: pd.DataFrame,
    experimental: pd.DataFrame,
    *,
    partition_name: str,
) -> None:
    columns = [
        *KEY_COLUMNS,
        TARGET_COLUMN,
        *get_feature_names(),
    ]
    left = baseline.loc[:, columns].sort_values(
        list(KEY_COLUMNS), kind="stable"
    ).reset_index(drop=True)
    right = experimental.loc[:, columns].sort_values(
        list(KEY_COLUMNS), kind="stable"
    ).reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(
            left,
            right,
            check_dtype=False,
            check_exact=True,
        )
    except AssertionError as error:
        raise ValueError(
            f"Baseline and experimental original features differ in "
            f"{partition_name}."
        ) from error


def _validate_predictions(
    predictions: pd.DataFrame,
    *,
    model_name: str,
) -> pd.DataFrame:
    missing = sorted(set(PREDICTION_COLUMNS) - set(predictions.columns))
    if missing:
        raise ValueError(f"{model_name} predictions are missing columns: {missing}")
    frame = predictions.loc[:, list(PREDICTION_COLUMNS)].copy()
    frame["station_id"] = frame["station_id"].astype("string")
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    for column in (ACTUAL_COLUMN, PREDICTION_COLUMN, CURRENT_AQI_COLUMN):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame.duplicated(list(KEY_COLUMNS)).any():
        raise ValueError(
            f"{model_name} predictions contain duplicate station/date keys."
        )
    predicted = frame[PREDICTION_COLUMN].to_numpy(dtype="float64")
    if not np.isfinite(predicted).all():
        raise ValueError(f"{model_name} produced non-finite predictions.")
    return frame.reset_index(drop=True)


def _read_model_predictions(path: Path, model_name: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{model_name} validation predictions not found: {path}")
    predictions = pd.read_parquet(path, engine="pyarrow")
    return _validate_predictions(predictions, model_name=model_name)


def _validate_audit_counts(
    audit: dict[str, object],
    *,
    training: pd.DataFrame,
    validation: pd.DataFrame,
) -> dict[str, object]:
    partitions = audit.get("partitions")
    if not isinstance(partitions, dict):
        raise ValueError("Model data audit does not contain partition summaries.")
    result: dict[str, object] = {}
    for name, frame in (("training", training), ("validation", validation)):
        saved = partitions.get(name)
        if not isinstance(saved, dict):
            raise ValueError(f"Model data audit is missing {name} partition.")
        expected_count = saved.get("rows_with_valid_targets")
        if expected_count != len(frame):
            raise ValueError(
                f"{name} row count does not match model_data_audit.json."
            )
        actual_range = (
            {
                "start": frame["date"].min().date().isoformat(),
                "end": frame["date"].max().date().isoformat(),
            }
            if not frame.empty
            else {"start": None, "end": None}
        )
        if saved.get("date_range") != actual_range:
            raise ValueError(
                f"{name} date range does not match model_data_audit.json."
            )
        result[name] = {
            "valid_target_rows": len(frame),
            "date_range": actual_range,
            "matches_model_data_audit": True,
        }
    return result


def _finite_target_rows(frame: pd.DataFrame) -> pd.DataFrame:
    target = pd.to_numeric(frame[TARGET_COLUMN], errors="raise").to_numpy(
        dtype="float64", na_value=np.nan
    )
    return frame.loc[np.isfinite(target)].copy()


def _raw_validation_row_count(dataset: pd.DataFrame) -> int:
    dates = pd.to_datetime(dataset["date"], errors="raise")
    timezone = dates.dt.tz
    start, end = PARTITION_PERIODS["validation"]
    start_bound = pd.Timestamp(start, tz=timezone)
    end_bound = pd.Timestamp(end, tz=timezone)
    return int((dates.ge(start_bound) & dates.lt(end_bound)).sum())


def _summary(
    predictions: pd.DataFrame,
    *,
    valid_target_rows: int,
) -> dict[str, object]:
    actual = predictions[ACTUAL_COLUMN].to_numpy(dtype="float64")
    predicted = predictions[PREDICTION_COLUMN].to_numpy(dtype="float64")
    finite = np.isfinite(actual) & np.isfinite(predicted)
    actual = actual[finite]
    predicted = predicted[finite]
    count = len(actual)
    return {
        "valid_target_rows": int(valid_target_rows),
        "evaluated_rows": count,
        "missing_or_invalid_prediction_rows": int(valid_target_rows - count),
        "evaluation_coverage_percent": (
            float(count / valid_target_rows * 100) if valid_target_rows else 0.0
        ),
        "metrics": calculate_metrics(actual, predicted),
        "mean_prediction_error": (
            float(np.mean(predicted - actual)) if count else None
        ),
        "mean_prediction_error_convention": (
            "predicted_aqi - actual_aqi; positive is overprediction, negative "
            "is underprediction."
        ),
    }


def _assert_prediction_matches_saved(
    reproduced: pd.DataFrame,
    saved: pd.DataFrame,
    *,
    model_name: str,
) -> None:
    expected = reproduced.loc[reproduced[CURRENT_AQI_COLUMN].notna()]
    _assert_same_keys(
        expected,
        saved,
        description=f"Reproduced and saved {model_name} validation predictions",
    )
    for column in (ACTUAL_COLUMN, PREDICTION_COLUMN, CURRENT_AQI_COLUMN):
        _assert_same_values(
            expected,
            saved,
            column=column,
            description=f"Reproduced and saved {model_name} {column}",
        )


def _severity_metrics(
    frames: dict[str, pd.DataFrame],
    *,
    full_severe_count: int,
) -> dict[str, dict[str, object]]:
    result: dict[str, dict[str, object]] = {}
    for name, frame in frames.items():
        severe = frame.loc[frame[ACTUAL_COLUMN].map(classify_aqi).eq("Severe")]
        result[name] = _summary(
            severe,
            valid_target_rows=full_severe_count,
        )
    return result


def _group_comparison_report(
    frame: pd.DataFrame,
    *,
    model_column: str,
    group_column: str,
) -> dict[str, object]:
    if frame.empty:
        return {
            "groups_with_lower_experimental_xgboost_mae": 0,
            "groups_with_higher_experimental_xgboost_mae": 0,
            "groups_with_equal_mae": 0,
            "total_groups": 0,
        }
    pivot = frame.pivot(index=group_column, columns=model_column, values="mae")
    if (
        "experimental_xgboost" not in pivot.columns
        or "experimental_random_forest" not in pivot.columns
    ):
        return {
            "groups_with_lower_experimental_xgboost_mae": 0,
            "groups_with_higher_experimental_xgboost_mae": 0,
            "groups_with_equal_mae": 0,
            "total_groups": 0,
        }
    difference = (
        pivot["experimental_xgboost"] - pivot["experimental_random_forest"]
    ).dropna()
    better = difference < -1e-12
    worse = difference > 1e-12
    return {
        "groups_with_lower_experimental_xgboost_mae": int(better.sum()),
        "groups_with_higher_experimental_xgboost_mae": int(worse.sum()),
        "groups_with_equal_mae": int((~(better | worse)).sum()),
        "total_groups": len(difference),
        "interpretation": (
            "Descriptive group counts only; they do not establish causal feature "
            "effects or model superiority outside this validation cohort."
        ),
    }


def run_evaluation(
    *,
    baseline_dataset_path: Path = DEFAULT_DATASET,
    experimental_dataset_path: Path = DEFAULT_EXPERIMENTAL_DATASET,
    audit_path: Path = DEFAULT_AUDIT,
    baseline_rf_predictions_path: Path = (
        DEFAULT_RANDOM_FOREST_VALIDATION_PREDICTIONS
    ),
    linear_predictions_path: Path = DEFAULT_LINEAR_VALIDATION_PREDICTIONS,
    predictions_path: Path = DEFAULT_PREDICTIONS,
    results_path: Path = DEFAULT_RESULTS,
    diagnostics_directory: Path = DEFAULT_DIAGNOSTICS,
) -> dict[str, object]:
    """Train on 2018–2023 and compare expanded-feature models on 2024 only."""
    for path in (baseline_dataset_path, experimental_dataset_path, audit_path):
        if not Path(path).is_file():
            raise FileNotFoundError(f"Required model input not found: {path}")
    baseline_dataset = pd.read_parquet(baseline_dataset_path, engine="pyarrow")
    experimental_dataset = pd.read_parquet(
        experimental_dataset_path, engine="pyarrow"
    )
    experimental_features = _validate_feature_datasets(
        baseline_dataset,
        experimental_dataset,
    )
    baseline_partitions, _ = partition_dataset(baseline_dataset)
    experimental_partitions, _ = partition_dataset(experimental_dataset)
    training = _finite_target_rows(baseline_partitions["training"])
    experimental_training = _finite_target_rows(
        experimental_partitions["training"]
    )
    validation = _finite_target_rows(baseline_partitions["validation"])
    experimental_validation = _finite_target_rows(
        experimental_partitions["validation"]
    )
    _assert_same_keys(
        training,
        experimental_training,
        description="Baseline and experimental training partitions",
    )
    _assert_same_keys(
        validation,
        experimental_validation,
        description="Baseline and experimental validation partitions",
    )
    _assert_original_columns_match(
        training,
        experimental_training,
        partition_name="training",
    )
    _assert_original_columns_match(
        validation,
        experimental_validation,
        partition_name="validation",
    )

    with Path(audit_path).open(encoding="utf-8") as stream:
        audit = json.load(stream)
    if not isinstance(audit, dict):
        raise ValueError("Model data audit must contain a JSON object.")
    audit_check = _validate_audit_counts(
        audit,
        training=baseline_partitions["training"],
        validation=baseline_partitions["validation"],
    )

    baseline_features = list(get_feature_names())
    baseline_training = _finite_target_rows(baseline_partitions["training"])
    baseline_validation = _finite_target_rows(baseline_partitions["validation"])

    xgb_train, train_infinite_report = sanitize_partition(
        experimental_training,
        experimental_features,
    )
    xgb_validation, validation_infinite_report = sanitize_partition(
        experimental_validation,
        experimental_features,
    )
    xgb_model = train_xgboost(xgb_train, experimental_features)
    xgb_predictions = _validate_predictions(
        predict_partition(
            xgb_model,
            xgb_validation,
            experimental_features,
        ),
        model_name="Experimental XGBoost",
    )

    baseline_rf_model = train_random_forest(
        baseline_training,
        baseline_features,
    )
    experimental_rf_model = train_random_forest(
        experimental_training,
        experimental_features,
    )
    linear_model = train_linear_regression(
        baseline_training,
        baseline_features,
    )
    baseline_rf_predictions = _validate_predictions(
        predict_partition(
            baseline_rf_model,
            baseline_validation,
            baseline_features,
        ),
        model_name="Baseline Random Forest",
    )
    experimental_rf_predictions = _validate_predictions(
        predict_partition(
            experimental_rf_model,
            experimental_validation,
            experimental_features,
        ),
        model_name="Experimental Random Forest",
    )
    linear_predictions = _validate_predictions(
        predict_partition(
            linear_model,
            baseline_validation,
            baseline_features,
        ),
        model_name="Linear Regression",
    )

    saved_baseline_rf = _read_model_predictions(
        Path(baseline_rf_predictions_path),
        "Baseline Random Forest",
    )
    saved_linear = _read_model_predictions(
        Path(linear_predictions_path),
        "Linear Regression",
    )
    _assert_prediction_matches_saved(
        baseline_rf_predictions,
        saved_baseline_rf,
        model_name="Baseline Random Forest",
    )
    _assert_prediction_matches_saved(
        linear_predictions,
        saved_linear,
        model_name="Linear Regression",
    )

    full_predictions = {
        "experimental_xgboost": xgb_predictions,
        "experimental_random_forest": experimental_rf_predictions,
        "baseline_random_forest": baseline_rf_predictions,
        "linear_regression": linear_predictions,
    }
    reference = xgb_predictions
    for model_name, frame in full_predictions.items():
        _assert_same_keys(
            reference,
            frame,
            description=f"Experimental XGBoost and {model_name} full validation cohort",
        )
        _assert_same_values(
            reference,
            frame,
            column=ACTUAL_COLUMN,
            description=f"Experimental XGBoost and {model_name} actual AQI",
        )

    shared_keys = reference.loc[
        reference[CURRENT_AQI_COLUMN].notna(), list(KEY_COLUMNS)
    ]
    shared_predictions = {
        model_name: frame.merge(
            shared_keys,
            on=list(KEY_COLUMNS),
            how="inner",
            validate="one_to_one",
        )
        for model_name, frame in full_predictions.items()
    }
    for model_name, frame in shared_predictions.items():
        _assert_same_keys(
            shared_predictions["experimental_xgboost"],
            frame,
            description=f"Shared validation cohort: XGBoost and {model_name}",
        )
        _assert_same_values(
            shared_predictions["experimental_xgboost"],
            frame,
            column=ACTUAL_COLUMN,
            description=f"Shared validation actual AQI: XGBoost and {model_name}",
        )
    full_valid_rows = len(validation)
    shared_count = len(shared_predictions["experimental_xgboost"])

    def summarize_cohort(
        frames: dict[str, pd.DataFrame], valid_count: int
    ) -> dict[str, dict[str, object]]:
        return {
            name: _summary(frame, valid_target_rows=valid_count)
            for name, frame in frames.items()
        }

    full_summaries = summarize_cohort(full_predictions, full_valid_rows)
    shared_summaries = summarize_cohort(shared_predictions, shared_count)

    paired_summary, paired_frame = _paired_absolute_error_analysis(
        shared_predictions["experimental_random_forest"],
        shared_predictions["experimental_xgboost"],
    )
    paired_frame = paired_frame.rename(
        columns={
            "predicted_aqi_baseline": "predicted_aqi_experimental_random_forest",
            "predicted_aqi_experimental": "predicted_aqi_experimental_xgboost",
        }
    )
    paired_frame["target_month"] = (
        pd.to_datetime(paired_frame["date"]) + pd.Timedelta(days=1)
    ).dt.month

    full_error_frames = {
        name: _error_frame(frame, name) for name, frame in full_predictions.items()
    }
    shared_error_frames = {
        name: _error_frame(frame, name)
        for name, frame in shared_predictions.items()
    }
    diagnostics: dict[str, pd.DataFrame] = {
        "aqi_category_performance.csv": pd.concat(
            [
                _group_metrics(
                    full_error_frames,
                    group_column="aqi_category",
                    include_empty_categories=True,
                ).assign(cohort="full_valid_target"),
                _group_metrics(
                    shared_error_frames,
                    group_column="aqi_category",
                    include_empty_categories=True,
                ).assign(cohort="shared_all_models"),
            ],
            ignore_index=True,
        ),
        "station_performance.csv": pd.concat(
            [
                _group_metrics(
                    full_error_frames, group_column="station_id"
                ).assign(cohort="full_valid_target"),
                _group_metrics(
                    shared_error_frames, group_column="station_id"
                ).assign(cohort="shared_all_models"),
            ],
            ignore_index=True,
        ),
        "monthly_performance.csv": pd.concat(
            [
                _group_metrics(
                    full_error_frames, group_column="target_month"
                ).assign(cohort="full_valid_target"),
                _group_metrics(
                    shared_error_frames, group_column="target_month"
                ).assign(cohort="shared_all_models"),
            ],
            ignore_index=True,
        ),
        "paired_xgboost_random_forest_errors.csv": paired_frame,
    }
    diagnostic_paths: dict[str, str] = {}
    for filename, frame in diagnostics.items():
        output_path = Path(diagnostics_directory) / filename
        _write_atomically(
            output_path,
            lambda temporary_path, output=frame: output.to_csv(
                temporary_path,
                index=False,
                float_format="%.8f",
            ),
        )
        diagnostic_paths[filename] = str(output_path)

    full_severe_count = int(
        reference[ACTUAL_COLUMN].map(classify_aqi).eq("Severe").sum()
    )
    shared_severe_count = int(
        shared_predictions["experimental_xgboost"][ACTUAL_COLUMN]
        .map(classify_aqi)
        .eq("Severe")
        .sum()
    )
    severe_full = _severity_metrics(
        full_predictions,
        full_severe_count=full_severe_count,
    )
    severe_shared = _severity_metrics(
        shared_predictions,
        full_severe_count=shared_severe_count,
    )

    category_summary = diagnostics["aqi_category_performance.csv"]
    shared_category = category_summary.loc[
        category_summary["cohort"].eq("shared_all_models")
    ]
    station_summary = diagnostics["station_performance.csv"]
    shared_station = station_summary.loc[
        station_summary["cohort"].eq("shared_all_models")
    ]
    monthly_summary = diagnostics["monthly_performance.csv"]
    shared_monthly = monthly_summary.loc[
        monthly_summary["cohort"].eq("shared_all_models")
    ]
    report: dict[str, object] = {
        "objective": (
            "Compare XGBoost using the same 41 predictors as experimental "
            "Random Forest to isolate the expanded feature representation."
        ),
        "evaluation_period": "2024 validation only.",
        "model_selection_policy": {
            "training_period": "2018–2023 only",
            "validation_2024_used_for_hyperparameter_tuning": False,
            "test_2025_used": False,
            "forward_2026_used": False,
            "hyperparameter_tuning_performed": False,
        },
        "feature_set": {
            "count": len(experimental_features),
            "features": experimental_features,
            "original_feature_count": len(baseline_features),
            "experimental_feature_count": len(EXPERIMENTAL_FEATURE_NAMES),
            "target_column_excluded": TARGET_COLUMN not in experimental_features,
        },
        "training": {
            "valid_target_rows": len(xgb_train),
            "baseline_model_training_rows": len(baseline_training),
            "date_range": audit_check["training"]["date_range"],
            "xgboost_configuration": {
                **XGBOOST_PARAMETERS,
                "xgboost_version": xgboost.__version__,
                "scikit_learn_version": sklearn.__version__,
            },
            "random_forest_configuration": RANDOM_FOREST_PARAMETERS,
            "linear_regression_configuration": {
                "estimator": "sklearn.linear_model.LinearRegression",
                "preprocessing": [
                    "SimpleImputer(strategy='median', keep_empty_features=True)",
                    "StandardScaler()",
                ],
            },
            "preprocessing_scope": (
                "XGBoost passes numeric predictors through with NaN preserved; "
                "Random Forest/Linear Regression median imputers fit on training "
                "rows only."
            ),
            "xgboost_infinite_value_handling": {
                "training": train_infinite_report,
                "validation": validation_infinite_report,
                "infinite_predictors_converted_to_nan": True,
                "target_imputation": False,
            },
        },
        "validation_cohorts": {
            "total_rows_in_2024_date_range": _raw_validation_row_count(
                baseline_dataset
            ),
            "full_valid_target": {
                "evaluated_rows": full_valid_rows,
                "valid_target_rows": full_valid_rows,
                "coverage_percent": 100.0 if full_valid_rows else 0.0,
                "models": full_summaries,
            },
            "shared_all_models": {
                "evaluated_rows": shared_count,
                "valid_target_rows": full_valid_rows,
                "excluded_rows": full_valid_rows - shared_count,
                "coverage_percent_of_valid_target_cohort": (
                    float(shared_count / full_valid_rows * 100)
                    if full_valid_rows
                    else 0.0
                ),
                "within_cohort_coverage_percent": 100.0 if shared_count else 0.0,
                "station_date_and_actual_values_verified": True,
                "models": shared_summaries,
            },
            "audit_check": audit_check,
        },
        "paired_experimental_xgboost_vs_experimental_random_forest": paired_summary,
        "severe_events": {
            "category_definition": (
                "CPCB Severe continuous AQI interval: >400 and <=500; exact 400 "
                "belongs to Very Poor."
            ),
            "full_valid_target_count": full_severe_count,
            "shared_cohort_count": shared_severe_count,
            "full_cohort_metrics": severe_full,
            "shared_cohort_metrics": severe_shared,
        },
        "group_consistency_shared_cohort": {
            "category": _group_comparison_report(
                shared_category,
                model_column="model",
                group_column="aqi_category",
            ),
            "station": _group_comparison_report(
                shared_station,
                model_column="model",
                group_column="station_id",
            ),
            "target_month": _group_comparison_report(
                shared_monthly,
                model_column="model",
                group_column="target_month",
            ),
            "interpretation": (
                "Descriptive MAE comparisons on groups with observations; no "
                "causal claims are made."
            ),
        },
        "diagnostic_csvs": diagnostic_paths,
        "prediction_output": str(predictions_path),
        "limitations": [
            "This is one fixed-configuration validation experiment; no hyperparameter tuning was performed.",
            "2025 and 2026 were not loaded for model training, validation, or feature selection.",
            "XGBoost handles predictor NaN natively; only infinite predictor values, if any, are converted to NaN and counted.",
            "Group metrics and model-specific feature comparisons are descriptive, not causal.",
        ],
    }
    predictions_path = Path(predictions_path)
    _write_atomically(
        predictions_path,
        lambda temporary_path: xgb_predictions.loc[
            :, list(PREDICTION_COLUMNS)
        ].to_parquet(temporary_path, index=False, engine="pyarrow"),
    )
    report = _json_safe(report)
    _write_json(report, Path(results_path))
    LOGGER.info(
        "Wrote experimental XGBoost predictions for %d validation rows to %s.",
        len(xgb_predictions),
        predictions_path,
    )
    return report


def main() -> None:
    """Run the experimental 41-feature XGBoost comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument(
        "--experimental-dataset",
        type=Path,
        default=DEFAULT_EXPERIMENTAL_DATASET,
    )
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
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
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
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
    run_evaluation(
        baseline_dataset_path=args.baseline_dataset,
        experimental_dataset_path=args.experimental_dataset,
        audit_path=args.audit,
        baseline_rf_predictions_path=args.baseline_rf_predictions,
        linear_predictions_path=args.linear_predictions,
        predictions_path=args.predictions,
        results_path=args.results,
        diagnostics_directory=args.diagnostics_directory,
    )


if __name__ == "__main__":
    main()
