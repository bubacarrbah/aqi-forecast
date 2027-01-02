"""Train and evaluate a leakage-safe linear regression AQI forecast."""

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
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.build_features import get_feature_names
from src.models.baseline import (
    DEFAULT_AUDIT,
    DEFAULT_RESULTS as DEFAULT_BASELINE_RESULTS,
    DEFAULT_TEST_PREDICTIONS as DEFAULT_BASELINE_TEST_PREDICTIONS,
    DEFAULT_VALIDATION_PREDICTIONS as DEFAULT_BASELINE_VALIDATION_PREDICTIONS,
    evaluate_persistence,
)
from src.models.prepare_data import (
    DEFAULT_DATASET,
    PARTITION_PERIODS,
    partition_dataset,
)


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = PROJECT_ROOT / "reports" / "linear_regression_results.json"
DEFAULT_VALIDATION_PREDICTIONS = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "linear_regression_validation_predictions.parquet"
)
DEFAULT_TEST_PREDICTIONS = (
    PROJECT_ROOT / "data" / "processed" / "linear_regression_test_predictions.parquet"
)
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
IDENTIFIER_AND_METADATA_COLUMNS = {
    "station_id",
    "station_name",
    "agency",
    "date",
    TARGET_COLUMN,
    "target_status",
    "target",
}
EVALUATION_PARTITIONS = ("validation", "testing")
BASELINE_PREDICTION_PATHS = {
    "validation": DEFAULT_BASELINE_VALIDATION_PREDICTIONS,
    "testing": DEFAULT_BASELINE_TEST_PREDICTIONS,
}
MODEL_PREDICTION_PATHS = {
    "validation": DEFAULT_VALIDATION_PREDICTIONS,
    "testing": DEFAULT_TEST_PREDICTIONS,
}


def _resolve_predictors(dataset: pd.DataFrame) -> tuple[list[str], dict[str, list[str]]]:
    """Select numeric forecasting features present in the dataset, excluding metadata."""
    predictors: list[str] = []
    unavailable: list[str] = []
    non_numeric: list[str] = []
    excluded: list[str] = []
    for name in get_feature_names():
        if (
            name in IDENTIFIER_AND_METADATA_COLUMNS
            or "target" in name.lower()
            or "next_day" in name.lower()
        ):
            excluded.append(name)
        elif name not in dataset.columns:
            unavailable.append(name)
        elif not pd.api.types.is_numeric_dtype(dataset[name]):
            non_numeric.append(name)
        else:
            predictors.append(name)

    if not predictors:
        raise ValueError("No numeric forecasting predictors are available.")
    return predictors, {
        "unavailable": unavailable,
        "non_numeric": non_numeric,
        "excluded": excluded,
    }


def select_predictor_columns(dataset: pd.DataFrame) -> list[str]:
    """Return available numeric predictor names, excluding identifiers and targets."""
    predictors, _ = _resolve_predictors(dataset)
    return predictors


def build_linear_regression_pipeline(
    predictor_columns: Sequence[str],
) -> Pipeline:
    """Create a median-impute, scale, and linear-regression training pipeline."""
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
        transformers=[("numerical", numerical_pipeline, list(predictor_columns))],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )


def train_linear_regression(
    training_partition: pd.DataFrame,
    predictor_columns: Sequence[str],
) -> Pipeline:
    """Fit the complete preprocessing/model pipeline using valid-target training rows."""
    missing_columns = sorted(
        (set(predictor_columns) | {TARGET_COLUMN}) - set(training_partition.columns)
    )
    if missing_columns:
        raise ValueError(f"Training data is missing columns: {missing_columns}")
    training_target = pd.to_numeric(
        training_partition[TARGET_COLUMN], errors="raise"
    )
    valid_target = training_target.notna()
    if not valid_target.any():
        raise ValueError("Training data contains no valid next-day AQI targets.")

    model = build_linear_regression_pipeline(predictor_columns)
    model.fit(
        training_partition.loc[valid_target, list(predictor_columns)],
        training_target.loc[valid_target],
    )
    return model


def predict_partition(
    model: Pipeline,
    partition: pd.DataFrame,
    predictor_columns: Sequence[str],
) -> pd.DataFrame:
    """Predict all valid-target rows while preserving evaluation identifiers."""
    required = {
        "station_id",
        "date",
        TARGET_COLUMN,
        CURRENT_AQI_COLUMN,
        *predictor_columns,
    }
    missing_columns = sorted(required - set(partition.columns))
    if missing_columns:
        raise ValueError(f"Prediction data is missing columns: {missing_columns}")

    target = pd.to_numeric(partition[TARGET_COLUMN], errors="raise")
    valid_target = target.notna()
    output = partition.loc[
        valid_target, ["station_id", "date", CURRENT_AQI_COLUMN]
    ].copy()
    output[ACTUAL_COLUMN] = target.loc[valid_target].to_numpy()
    if output.empty:
        output[PREDICTION_COLUMN] = pd.Series(dtype="float64")
    else:
        model_predictions = model.predict(
            partition.loc[valid_target, list(predictor_columns)]
        )
        if not np.isfinite(model_predictions).all():
            raise ValueError("Linear Regression produced non-finite predictions.")
        output[PREDICTION_COLUMN] = model_predictions
    return output.loc[:, list(PREDICTION_COLUMNS)].reset_index(drop=True)


def calculate_metrics(
    actual: Sequence[float] | np.ndarray,
    predicted: Sequence[float] | np.ndarray,
) -> dict[str, float | None]:
    """Calculate MAE, RMSE, and R², returning null metrics for empty inputs."""
    actual_values = np.asarray(actual, dtype="float64").reshape(-1)
    predicted_values = np.asarray(predicted, dtype="float64").reshape(-1)
    if actual_values.size != predicted_values.size:
        raise ValueError("Actual and predicted values must have the same length.")
    if not actual_values.size:
        return {"mae": None, "rmse": None, "r2": None}
    if not np.isfinite(actual_values).all() or not np.isfinite(predicted_values).all():
        raise ValueError("Metrics require finite actual and predicted values.")

    return {
        "mae": float(mean_absolute_error(actual_values, predicted_values)),
        "rmse": float(mean_squared_error(actual_values, predicted_values) ** 0.5),
        "r2": (
            float(r2_score(actual_values, predicted_values))
            if actual_values.size >= 2
            else None
        ),
    }


def _date_range(frame: pd.DataFrame) -> dict[str, str | None]:
    if frame.empty:
        return {"start": None, "end": None}
    return {
        "start": frame["date"].min().date().isoformat(),
        "end": frame["date"].max().date().isoformat(),
    }


def _raw_partition_row_counts(dataset: pd.DataFrame) -> dict[str, int]:
    dates = pd.to_datetime(dataset["date"], errors="raise")
    timezone = dates.dt.tz
    counts: dict[str, int] = {}
    for name in ("training", "validation", "testing"):
        start, end = PARTITION_PERIODS[name]
        start_date = pd.Timestamp(start, tz=timezone)
        end_date = pd.Timestamp(end, tz=timezone)
        counts[name] = int((dates.ge(start_date) & dates.lt(end_date)).sum())
    return counts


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
    baseline_predictions: pd.DataFrame,
    model_predictions: pd.DataFrame,
    *,
    partition_name: str,
) -> None:
    key_columns = ["station_id", "date"]
    baseline_keys = (
        baseline_predictions.loc[:, key_columns]
        .sort_values(key_columns, kind="stable")
        .reset_index(drop=True)
    )
    model_keys = (
        model_predictions.loc[:, key_columns]
        .sort_values(key_columns, kind="stable")
        .reset_index(drop=True)
    )
    try:
        pd.testing.assert_frame_equal(
            baseline_keys,
            model_keys,
            check_dtype=False,
            check_exact=True,
        )
    except AssertionError as error:
        raise ValueError(
            f"Baseline and Linear Regression {partition_name} predictions "
            "do not contain matching station IDs and dates."
        ) from error


def _load_json(path: Path, description: str) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"{description} not found: {path}")
    with path.open(encoding="utf-8") as stream:
        result = json.load(stream)
    if not isinstance(result, dict):
        raise ValueError(f"{description} must contain a JSON object.")
    return result


def _check_audit_counts(
    audit: dict[str, object], partitions: dict[str, pd.DataFrame]
) -> None:
    summaries = audit.get("partitions")
    if not isinstance(summaries, dict):
        raise ValueError("Model data audit does not contain partition summaries.")
    for name in ("training", *EVALUATION_PARTITIONS):
        summary = summaries.get(name)
        if not isinstance(summary, dict):
            raise ValueError(f"Model data audit is missing the {name} partition.")
        if summary.get("rows_with_valid_targets") != len(partitions[name]):
            raise ValueError(
                f"The {name} partition does not match model_data_audit.json."
            )


def _check_baseline_results(
    baseline_results: dict[str, object],
    partition_name: str,
    baseline_predictions: pd.DataFrame,
    calculated_summary: dict[str, object],
) -> None:
    partitions = baseline_results.get("partitions")
    if not isinstance(partitions, dict):
        raise ValueError("Baseline results do not contain partition metrics.")
    saved = partitions.get(partition_name)
    if not isinstance(saved, dict):
        raise ValueError(
            f"Baseline results are missing the {partition_name} partition."
        )
    if saved.get("rows_eligible_for_persistence_evaluation") != len(
        baseline_predictions
    ):
        raise ValueError(
            f"Baseline {partition_name} prediction count does not match its report."
        )
    saved_metrics = saved.get("metrics")
    calculated_metrics = calculated_summary["metrics"]
    if not isinstance(saved_metrics, dict) or not isinstance(calculated_metrics, dict):
        raise ValueError(f"Baseline {partition_name} metrics are missing.")
    for metric in ("mae", "rmse", "r2"):
        saved_value = saved_metrics.get(metric)
        calculated_value = calculated_metrics.get(metric)
        if saved_value is None or calculated_value is None:
            if saved_value != calculated_value:
                raise ValueError(
                    f"Baseline {partition_name} {metric} does not match its report."
                )
        elif not math.isclose(
            float(saved_value), float(calculated_value), rel_tol=1e-10, abs_tol=1e-10
        ):
            raise ValueError(
                f"Baseline {partition_name} {metric} does not match its report."
            )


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


def run_linear_regression(
    dataset_path: Path = DEFAULT_DATASET,
    audit_path: Path = DEFAULT_AUDIT,
    baseline_results_path: Path = DEFAULT_BASELINE_RESULTS,
    results_path: Path = DEFAULT_RESULTS,
    validation_predictions_path: Path = DEFAULT_VALIDATION_PREDICTIONS,
    test_predictions_path: Path = DEFAULT_TEST_PREDICTIONS,
    baseline_validation_predictions_path: Path = (
        DEFAULT_BASELINE_VALIDATION_PREDICTIONS
    ),
    baseline_test_predictions_path: Path = DEFAULT_BASELINE_TEST_PREDICTIONS,
) -> dict[str, object]:
    """Fit on 2018–2023 and evaluate validation/test without using forward data."""
    dataset_path = Path(dataset_path)
    dataset = pd.read_parquet(dataset_path, engine="pyarrow")
    partitions, _ = partition_dataset(dataset)
    audit = _load_json(Path(audit_path), "Model data audit")
    baseline_results = _load_json(
        Path(baseline_results_path), "Persistence baseline results"
    )
    _check_audit_counts(audit, partitions)

    predictor_columns, skipped_predictors = _resolve_predictors(dataset)
    training = partitions["training"]
    model = train_linear_regression(training, predictor_columns)
    raw_row_counts = _raw_partition_row_counts(dataset)

    comparison_data: dict[str, object] = {}
    prediction_paths = {
        "validation": Path(validation_predictions_path),
        "testing": Path(test_predictions_path),
    }
    baseline_prediction_paths = {
        "validation": Path(baseline_validation_predictions_path),
        "testing": Path(baseline_test_predictions_path),
    }
    for name in EVALUATION_PARTITIONS:
        partition = partitions[name]
        full_predictions = predict_partition(model, partition, predictor_columns)
        full_summary = _evaluation_summary(
            full_predictions,
            total_rows=raw_row_counts[name],
            valid_target_rows=len(partition),
        )

        baseline_predictions = pd.read_parquet(
            baseline_prediction_paths[name], engine="pyarrow"
        )
        calculated_baseline_predictions, baseline_summary = evaluate_persistence(
            partition
        )
        _assert_same_prediction_keys(
            baseline_predictions,
            calculated_baseline_predictions,
            partition_name=name,
        )
        _check_baseline_results(
            baseline_results, name, baseline_predictions, baseline_summary
        )

        same_cohort = full_predictions.loc[
            full_predictions[CURRENT_AQI_COLUMN].notna()
        ].reset_index(drop=True)
        _assert_same_prediction_keys(
            baseline_predictions,
            same_cohort,
            partition_name=name,
        )
        baseline_metrics = calculate_metrics(
            baseline_predictions["aqi_next_day"],
            baseline_predictions["prediction"],
        )
        model_same_cohort_metrics = calculate_metrics(
            same_cohort[ACTUAL_COLUMN], same_cohort[PREDICTION_COLUMN]
        )
        baseline_mae = baseline_metrics["mae"]
        model_mae = model_same_cohort_metrics["mae"]
        mae_improvement = (
            float(baseline_mae - model_mae)
            if baseline_mae is not None and model_mae is not None
            else None
        )
        mae_improvement_percent = (
            float(mae_improvement / baseline_mae * 100)
            if mae_improvement is not None and baseline_mae
            else None
        )
        comparison = {
            "total_valid_target_rows": len(partition),
            "evaluated_rows": len(same_cohort),
            "excluded_rows": len(partition) - len(same_cohort),
            "evaluation_coverage_percent": (
                float(len(same_cohort) / len(partition) * 100)
                if len(partition)
                else 0.0
            ),
            "cohort": "valid target and valid aqi_current_day; identical to persistence",
            "baseline_metrics": baseline_metrics,
            "linear_regression_metrics": model_same_cohort_metrics,
            "mae_comparison": {
                "improvement_aqi_points": mae_improvement,
                "improvement_percent": mae_improvement_percent,
                "result": (
                    "improvement"
                    if mae_improvement is not None and mae_improvement > 0
                    else "deterioration"
                    if mae_improvement is not None and mae_improvement < 0
                    else "unchanged"
                    if mae_improvement is not None
                    else "unavailable"
                ),
            },
            "prediction_keys_match_baseline": True,
        }
        comparison_data[name] = {
            "full_model_evaluation": full_summary,
            "persistence_comparison_identical_cohort": comparison,
        }
        _write_atomically(
            prediction_paths[name],
            lambda temporary_path, output=same_cohort: output.to_parquet(
                temporary_path, index=False, engine="pyarrow"
            ),
        )

    report: dict[str, object] = {
        "model": "LinearRegression",
        "model_configuration": {
            "estimator": "sklearn.linear_model.LinearRegression",
            "fit_intercept": True,
            "copy_X": True,
            "n_jobs": None,
            "positive": False,
            "sklearn_version": sklearn.__version__,
        },
        "target_column": TARGET_COLUMN,
        "predictor_columns": predictor_columns,
        "predictors_skipped": skipped_predictors,
        "preprocessing": {
            "transformer": "ColumnTransformer",
            "numerical_pipeline": [
                "SimpleImputer(strategy='median', keep_empty_features=True)",
                "StandardScaler()",
            ],
            "remainder": "drop",
            "fit_scope": "training partition only (2018–2023)",
            "target_imputation": False,
        },
        "missing_value_handling": (
            "Missing numerical predictors are median-imputed and scaled using "
            "training-partition statistics only. Rows with missing targets are "
            "excluded. The source Parquet is not modified."
        ),
        "date_ranges": {
            name: _date_range(partitions[name])
            for name in ("training", "validation", "testing")
        },
        "row_counts": {
            name: {
                "total_rows": raw_row_counts[name],
                "valid_target_rows": len(partitions[name]),
            }
            for name in ("training", "validation", "testing")
        },
        "training_rows": len(training),
        "forward_evaluation": {
            "date_range": {
                "start": PARTITION_PERIODS["forward_evaluation"][0],
                "end": "2026-09-30",
            },
            "used_for_training_or_model_selection": False,
        },
        "evaluations": comparison_data,
        "prediction_file_cohort": (
            "Rows with valid aqi_next_day and aqi_current_day, matching the "
            "persistence prediction files exactly. Full-model metrics also "
            "include target-valid rows with missing aqi_current_day."
        ),
        "prediction_outputs": {
            "validation": str(prediction_paths["validation"]),
            "testing": str(prediction_paths["testing"]),
        },
        "warnings_and_limitations": [
            "Linear Regression is unregularized; correlated predictors may make coefficients unstable.",
            "The forward-evaluation partition was not used for fitting or model selection.",
            "R² is null for evaluation cohorts with fewer than two rows.",
        ],
    }
    results_path = Path(results_path)
    _write_json(report, results_path)
    LOGGER.info("Wrote Linear Regression results to %s.", results_path)
    return report


def main() -> None:
    """Run Linear Regression training and evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument(
        "--baseline-results", type=Path, default=DEFAULT_BASELINE_RESULTS
    )
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument(
        "--validation-predictions",
        type=Path,
        default=DEFAULT_VALIDATION_PREDICTIONS,
    )
    parser.add_argument(
        "--test-predictions", type=Path, default=DEFAULT_TEST_PREDICTIONS
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run_linear_regression(
        dataset_path=args.dataset,
        audit_path=args.audit,
        baseline_results_path=args.baseline_results,
        results_path=args.results,
        validation_predictions_path=args.validation_predictions,
        test_predictions_path=args.test_predictions,
    )


if __name__ == "__main__":
    main()
