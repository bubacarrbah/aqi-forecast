"""Train and evaluate a Ridge Regression AQI forecasting benchmark."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import tempfile
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.build_features import get_feature_names
from src.models.baseline import (
    DEFAULT_VALIDATION_PREDICTIONS as DEFAULT_BASELINE_VALIDATION_PREDICTIONS,
    evaluate_persistence,
)
from src.models.linear_regression import (
    calculate_metrics,
    predict_partition,
    select_predictor_columns,
)
from src.models.prepare_data import (
    DEFAULT_DATASET,
    PARTITION_PERIODS,
    partition_dataset,
)
from src.models.random_forest import (
    DEFAULT_VALIDATION_PREDICTIONS as DEFAULT_RANDOM_FOREST_VALIDATION_PREDICTIONS,
    EXPECTED_PREDICTORS,
)
from src.models.xgboost_model import (
    DEFAULT_VALIDATION_PREDICTIONS as DEFAULT_XGBOOST_VALIDATION_PREDICTIONS,
)


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = PROJECT_ROOT / "reports" / "ridge_regression_results.json"
DEFAULT_VALIDATION_PREDICTIONS = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ridge_regression_validation_predictions.parquet"
)
DEFAULT_LINEAR_REGRESSION_VALIDATION_PREDICTIONS = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "linear_regression_validation_predictions.parquet"
)
DEFAULT_VALIDATION_INPUTS = {
    "persistence": DEFAULT_BASELINE_VALIDATION_PREDICTIONS,
    "linear_regression": DEFAULT_LINEAR_REGRESSION_VALIDATION_PREDICTIONS,
    "random_forest": DEFAULT_RANDOM_FOREST_VALIDATION_PREDICTIONS,
    "xgboost": DEFAULT_XGBOOST_VALIDATION_PREDICTIONS,
}
TARGET_COLUMN = "aqi_next_day"
CURRENT_AQI_COLUMN = "aqi_current_day"
ACTUAL_COLUMN = "actual_aqi"
PREDICTION_COLUMN = "predicted_aqi"
PREDICTION_COLUMNS = (
    "station_id",
    "date",
    ACTUAL_COLUMN,
    PREDICTION_COLUMN,
    CURRENT_AQI_COLUMN,
)
PREDICTION_MODEL_NAMES = (
    "persistence",
    "linear_regression",
    "random_forest",
    "xgboost",
)
EVALUATION_PARTITIONS = ("validation",)
IDENTIFIER_AND_METADATA_COLUMNS = {
    "station_id",
    "station_name",
    "agency",
    "date",
    TARGET_COLUMN,
    "target_status",
    "target",
}


def build_ridge_regression_pipeline(
    predictor_columns: Sequence[str], *, alpha: float = 1.0
) -> Pipeline:
    """Create training-fitted median imputation, scaling, and Ridge Regression."""
    try:
        alpha_value = float(alpha)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("alpha must be a finite non-negative number.") from error
    if not math.isfinite(alpha_value) or alpha_value < 0:
        raise ValueError("alpha must be a finite non-negative number.")

    forbidden = set(predictor_columns) & IDENTIFIER_AND_METADATA_COLUMNS
    forbidden.update(
        name
        for name in predictor_columns
        if "target" in name.lower() or "next_day" in name.lower()
    )
    if forbidden:
        raise ValueError(f"Forbidden model predictors: {sorted(forbidden)}")
    if not predictor_columns:
        raise ValueError("At least one predictor column is required.")

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median", keep_empty_features=True),
            ),
            ("scaler", StandardScaler()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, list(predictor_columns))
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", Ridge(alpha=alpha_value)),
        ]
    )


def train_ridge_regression(
    training_partition: pd.DataFrame,
    predictor_columns: Sequence[str],
    *,
    alpha: float = 1.0,
) -> Pipeline:
    """Fit the entire Ridge pipeline on valid-target training rows only."""
    missing_columns = sorted(
        (set(predictor_columns) | {TARGET_COLUMN}) - set(training_partition.columns)
    )
    if missing_columns:
        raise ValueError(f"Training data is missing columns: {missing_columns}")
    training_target = pd.to_numeric(
        training_partition[TARGET_COLUMN], errors="raise"
    )
    target_values = training_target.to_numpy(dtype="float64", na_value=np.nan)
    valid_target = np.isfinite(target_values)
    if not valid_target.any():
        raise ValueError("Training data contains no finite next-day AQI targets.")

    model = build_ridge_regression_pipeline(predictor_columns, alpha=alpha)
    model.fit(
        training_partition.loc[valid_target, list(predictor_columns)],
        training_target.loc[valid_target],
    )
    return model


def _raw_partition_row_counts(dataset: pd.DataFrame) -> dict[str, int]:
    dates = pd.to_datetime(dataset["date"], errors="raise")
    timezone = dates.dt.tz
    counts: dict[str, int] = {}
    for name in ("training", "validation"):
        start, end = PARTITION_PERIODS[name]
        start_date = pd.Timestamp(start, tz=timezone)
        end_date = pd.Timestamp(end, tz=timezone)
        counts[name] = int((dates.ge(start_date) & dates.lt(end_date)).sum())
    return counts


def _date_range(frame: pd.DataFrame) -> dict[str, str | None]:
    if frame.empty:
        return {"start": None, "end": None}
    return {
        "start": frame["date"].min().date().isoformat(),
        "end": frame["date"].max().date().isoformat(),
    }


def _evaluation_summary(
    predictions: pd.DataFrame,
    *,
    total_rows: int,
    valid_target_rows: int,
) -> dict[str, object]:
    evaluated_rows = len(predictions)
    return {
        "total_rows": total_rows,
        "valid_target_rows": valid_target_rows,
        "evaluated_rows": evaluated_rows,
        "excluded_rows": total_rows - evaluated_rows,
        "evaluation_coverage_percent": (
            float(evaluated_rows / valid_target_rows * 100)
            if valid_target_rows
            else 0.0
        ),
        "metrics": calculate_metrics(
            predictions[ACTUAL_COLUMN], predictions[PREDICTION_COLUMN]
        ),
    }


def _assert_same_prediction_keys(
    expected: pd.DataFrame,
    observed: pd.DataFrame,
    *,
    description: str,
) -> None:
    key_columns = ["station_id", "date"]
    expected_keys = (
        expected.loc[:, key_columns]
        .sort_values(key_columns, kind="stable")
        .reset_index(drop=True)
    )
    observed_keys = (
        observed.loc[:, key_columns]
        .sort_values(key_columns, kind="stable")
        .reset_index(drop=True)
    )
    try:
        pd.testing.assert_frame_equal(
            expected_keys,
            observed_keys,
            check_dtype=False,
            check_exact=True,
        )
    except AssertionError as error:
        raise ValueError(
            f"{description} do not contain matching station IDs and dates."
        ) from error


def _assert_values_match(
    expected: pd.DataFrame,
    observed: pd.DataFrame,
    *,
    expected_value_column: str,
    observed_value_column: str,
    description: str,
) -> None:
    key_columns = ["station_id", "date"]
    left = expected[[*key_columns, expected_value_column]].rename(
        columns={expected_value_column: "_expected"}
    )
    right = observed[[*key_columns, observed_value_column]].rename(
        columns={observed_value_column: "_observed"}
    )
    merged = left.merge(
        right,
        on=key_columns,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    values_match = (
        merged["_merge"].eq("both").all()
        and np.allclose(
            merged["_expected"].to_numpy(dtype="float64"),
            merged["_observed"].to_numpy(dtype="float64"),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )
    )
    if not values_match:
        raise ValueError(f"{description} do not match on station/date keys.")


def _metric_improvement(
    reference_mae: float | None, ridge_mae: float | None
) -> dict[str, object]:
    if reference_mae is None or ridge_mae is None:
        return {
            "mae_improvement_aqi_points": None,
            "mae_improvement_percent": None,
            "result": "unavailable",
        }
    improvement = float(reference_mae - ridge_mae)
    percent = float(improvement / reference_mae * 100) if reference_mae else None
    return {
        "mae_improvement_aqi_points": improvement,
        "mae_improvement_percent": percent,
        "result": (
            "improvement"
            if improvement > 0
            else "deterioration"
            if improvement < 0
            else "unchanged"
        ),
    }


def _write_atomically(path: Path, writer: Callable[[Path], None]) -> None:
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
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")

    _write_atomically(path, write)


def _validate_comparison_predictions(
    *,
    expected_persistence: pd.DataFrame,
    comparison_predictions: dict[str, pd.DataFrame],
) -> dict[str, dict[str, float | None]]:
    """Verify exact 2024 keys, actuals, and current AQI across saved models."""
    missing_models = sorted(set(PREDICTION_MODEL_NAMES) - set(comparison_predictions))
    if missing_models:
        raise ValueError(f"Validation comparison predictions are missing: {missing_models}")

    baseline = comparison_predictions["persistence"]
    expected_persistence = expected_persistence.rename(
        columns={"aqi_next_day": ACTUAL_COLUMN, "prediction": PREDICTION_COLUMN}
    )
    _assert_same_prediction_keys(
        expected_persistence,
        baseline,
        description="Persistence predictions and the expected 2024 persistence cohort",
    )
    _assert_values_match(
        expected_persistence,
        baseline,
        expected_value_column=ACTUAL_COLUMN,
        observed_value_column=ACTUAL_COLUMN,
        description="Persistence actual AQI and validation targets",
    )

    metrics: dict[str, dict[str, float | None]] = {
        "persistence": calculate_metrics(
            baseline[ACTUAL_COLUMN], baseline[PREDICTION_COLUMN]
        )
    }
    for model_name in PREDICTION_MODEL_NAMES[1:]:
        model_predictions = comparison_predictions[model_name]
        _assert_same_prediction_keys(
            baseline,
            model_predictions,
            description=f"Persistence and {model_name} validation predictions",
        )
        _assert_values_match(
            baseline,
            model_predictions,
            expected_value_column=ACTUAL_COLUMN,
            observed_value_column=ACTUAL_COLUMN,
            description=f"Persistence and {model_name} actual AQI",
        )
        _assert_values_match(
            baseline,
            model_predictions,
            expected_value_column=CURRENT_AQI_COLUMN,
            observed_value_column=CURRENT_AQI_COLUMN,
            description=f"Persistence and {model_name} current-day AQI",
        )
        metrics[model_name] = calculate_metrics(
            model_predictions[ACTUAL_COLUMN],
            model_predictions[PREDICTION_COLUMN],
        )

    expected_current = expected_persistence[
        ["station_id", "date", CURRENT_AQI_COLUMN]
    ]
    _assert_values_match(
        expected_current,
        baseline,
        expected_value_column=CURRENT_AQI_COLUMN,
        observed_value_column=CURRENT_AQI_COLUMN,
        description="Persistence current-day AQI and validation origin values",
    )
    return metrics


def run_ridge_regression(
    dataset_path: Path = DEFAULT_DATASET,
    results_path: Path = DEFAULT_RESULTS,
    validation_predictions_path: Path = DEFAULT_VALIDATION_PREDICTIONS,
    *,
    alpha: float = 1.0,
    validation_prediction_paths: dict[str, Path] | None = None,
) -> dict[str, object]:
    """Fit on 2018–2023 and evaluate 2024 without using test/forward data."""
    dataset_path = Path(dataset_path)
    dataset = pd.read_parquet(dataset_path, engine="pyarrow")
    partitions, _ = partition_dataset(dataset)

    predictor_columns = select_predictor_columns(dataset)
    expected_predictors = list(EXPECTED_PREDICTORS)
    if predictor_columns != expected_predictors or predictor_columns != get_feature_names():
        raise ValueError(
            "Ridge Regression predictors must match the validated 20-feature list."
        )

    alpha_value = float(alpha)
    if not math.isfinite(alpha_value) or alpha_value < 0:
        raise ValueError("alpha must be a finite non-negative number.")
    training = partitions["training"]
    validation = partitions["validation"]
    model = train_ridge_regression(
        training, predictor_columns, alpha=alpha_value
    )
    full_validation_predictions = predict_partition(
        model, validation, predictor_columns
    )
    raw_counts = _raw_partition_row_counts(dataset)
    full_summary = _evaluation_summary(
        full_validation_predictions,
        total_rows=raw_counts["validation"],
        valid_target_rows=len(validation),
    )

    expected_persistence_predictions, _ = evaluate_persistence(validation)
    shared_predictions = full_validation_predictions.loc[
        full_validation_predictions[CURRENT_AQI_COLUMN].notna()
    ].reset_index(drop=True)
    _assert_same_prediction_keys(
        expected_persistence_predictions,
        shared_predictions,
        description="Ridge Regression and persistence validation predictions",
    )
    _assert_values_match(
        expected_persistence_predictions.rename(
            columns={"aqi_next_day": ACTUAL_COLUMN}
        ),
        shared_predictions,
        expected_value_column=ACTUAL_COLUMN,
        observed_value_column=ACTUAL_COLUMN,
        description="Ridge Regression and persistence actual AQI",
    )

    if validation_prediction_paths is None:
        validation_prediction_paths = DEFAULT_VALIDATION_INPUTS
    existing_predictions: dict[str, pd.DataFrame] = {}
    for model_name in PREDICTION_MODEL_NAMES:
        prediction_path = Path(validation_prediction_paths[model_name])
        if not prediction_path.is_file():
            raise FileNotFoundError(
                f"{model_name} validation predictions not found: {prediction_path}"
            )
        existing = pd.read_parquet(
            prediction_path, engine="pyarrow"
        )
        if model_name == "persistence":
            existing = existing.rename(
                columns={
                    "aqi_next_day": ACTUAL_COLUMN,
                    "prediction": PREDICTION_COLUMN,
                }
            )
        existing_predictions[model_name] = existing
    comparison_metrics = _validate_comparison_predictions(
        expected_persistence=expected_persistence_predictions,
        comparison_predictions=existing_predictions,
    )
    # Verify existing model cohorts against the prepared target rows before
    # calculating Ridge metrics on that exact shared station/date cohort.
    for model_name, predictions in existing_predictions.items():
        _assert_same_prediction_keys(
            shared_predictions,
            predictions,
            description=f"Ridge Regression and {model_name} validation predictions",
        )
    ridge_comparison_metrics = calculate_metrics(
        shared_predictions[ACTUAL_COLUMN],
        shared_predictions[PREDICTION_COLUMN],
    )
    comparison_metrics["ridge_regression"] = ridge_comparison_metrics
    metric_differences = {
        f"ridge_minus_{model_name}": {
            metric: (
                float(
                    ridge_comparison_metrics[metric]
                    - comparison_metrics[model_name][metric]
                )
                if ridge_comparison_metrics[metric] is not None
                and comparison_metrics[model_name][metric] is not None
                else None
            )
            for metric in ("mae", "rmse", "r2")
        }
        for model_name in PREDICTION_MODEL_NAMES
    }
    mae_improvements = {
        f"ridge_vs_{model_name}": _metric_improvement(
            comparison_metrics[model_name]["mae"],
            ridge_comparison_metrics["mae"],
        )
        for model_name in PREDICTION_MODEL_NAMES
    }
    total_valid_target_rows = len(validation)
    shared_evaluated_rows = len(shared_predictions)

    output_path = Path(validation_predictions_path)
    _write_atomically(
        output_path,
        lambda temporary_path: shared_predictions.loc[
            :, list(PREDICTION_COLUMNS)
        ].to_parquet(temporary_path, index=False, engine="pyarrow"),
    )

    report: dict[str, object] = {
        "model": "RidgeRegression",
        "model_configuration": {
            "estimator": "sklearn.linear_model.Ridge",
            "alpha": alpha_value,
            "fit_intercept": True,
            "solver": "auto",
            "scikit_learn_version": sklearn.__version__,
        },
        "target_column": TARGET_COLUMN,
        "predictor_columns": predictor_columns,
        "preprocessing": {
            "transformer": "ColumnTransformer",
            "numerical_pipeline": [
                "SimpleImputer(strategy='median', keep_empty_features=True)",
                "StandardScaler()",
            ],
            "fit_scope": "training partition only (2018–2023)",
            "target_imputation": False,
        },
        "missing_value_handling": (
            "Missing numeric predictors are median-imputed and standardized using "
            "training-only statistics. Missing targets are excluded from fitting "
            "and evaluation. No source dataset values are changed."
        ),
        "date_ranges": {
            "training": _date_range(training),
            "validation": _date_range(validation),
        },
        "row_counts": {
            "training": {
                "total_rows": raw_counts["training"],
                "valid_target_rows": len(training),
            },
            "validation": {
                "total_rows": raw_counts["validation"],
                "valid_target_rows": total_valid_target_rows,
            },
        },
        "partition_usage": {
            "training": "2018–2023",
            "validation": "2024",
            "test_2025_used": False,
            "forward_2026_used": False,
            "validation_used_for_alpha_tuning": False,
        },
        "evaluations": {
            "validation": {
                "full_valid_target_cohort": full_summary,
                "persistence_comparison_identical_cohort": {
                    "valid_target_rows": total_valid_target_rows,
                    "evaluated_rows": shared_evaluated_rows,
                    "excluded_rows": total_valid_target_rows
                    - shared_evaluated_rows,
                    "evaluation_coverage_percent": (
                        float(
                            shared_evaluated_rows
                            / total_valid_target_rows
                            * 100
                        )
                        if total_valid_target_rows
                        else 0.0
                    ),
                    "cohort": (
                        "Valid next-day target and valid current-day AQI; "
                        "identical station/date/actual rows across all five models."
                    ),
                    "metrics_by_model": comparison_metrics,
                    "ridge_minus_existing_model_metrics": metric_differences,
                    "ridge_mae_comparisons": mae_improvements,
                    "prediction_keys_match_all_models": True,
                },
            }
        },
        "prediction_output": str(output_path),
        "warnings_and_limitations": [
            "Alpha was fixed at 1.0; validation was not used for hyperparameter tuning.",
            "2025 test and January–September 2026 forward-evaluation data were not used for fitting or model selection.",
            "The prediction Parquet follows the established persistence comparison cohort; full valid-target validation metrics are reported separately.",
        ],
    }
    _write_json(report, Path(results_path))
    LOGGER.info(
        "Wrote Ridge Regression results to %s; validation cohort has %d rows.",
        results_path,
        shared_evaluated_rows,
    )
    return report


def main() -> None:
    """Run Ridge Regression training and validation evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument(
        "--validation-predictions",
        type=Path,
        default=DEFAULT_VALIDATION_PREDICTIONS,
    )
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument(
        "--persistence-validation-predictions",
        type=Path,
        default=DEFAULT_BASELINE_VALIDATION_PREDICTIONS,
    )
    parser.add_argument(
        "--linear-validation-predictions",
        type=Path,
        default=DEFAULT_LINEAR_REGRESSION_VALIDATION_PREDICTIONS,
    )
    parser.add_argument(
        "--random-forest-validation-predictions",
        type=Path,
        default=DEFAULT_RANDOM_FOREST_VALIDATION_PREDICTIONS,
    )
    parser.add_argument(
        "--xgboost-validation-predictions",
        type=Path,
        default=DEFAULT_XGBOOST_VALIDATION_PREDICTIONS,
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run_ridge_regression(
        dataset_path=args.dataset,
        results_path=args.results,
        validation_predictions_path=args.validation_predictions,
        alpha=args.alpha,
        validation_prediction_paths={
            "persistence": args.persistence_validation_predictions,
            "linear_regression": args.linear_validation_predictions,
            "random_forest": args.random_forest_validation_predictions,
            "xgboost": args.xgboost_validation_predictions,
        },
    )


if __name__ == "__main__":
    main()
