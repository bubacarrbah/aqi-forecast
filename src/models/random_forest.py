"""Train and evaluate a Random Forest AQI forecasting benchmark."""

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
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.models.baseline import (
    DEFAULT_AUDIT,
    DEFAULT_RESULTS as DEFAULT_BASELINE_RESULTS,
    DEFAULT_TEST_PREDICTIONS as DEFAULT_BASELINE_TEST_PREDICTIONS,
    DEFAULT_VALIDATION_PREDICTIONS as DEFAULT_BASELINE_VALIDATION_PREDICTIONS,
    evaluate_persistence,
)
from src.models.linear_regression import (
    DEFAULT_RESULTS as DEFAULT_LINEAR_REGRESSION_RESULTS,
    DEFAULT_TEST_PREDICTIONS as DEFAULT_LINEAR_REGRESSION_TEST_PREDICTIONS,
    DEFAULT_VALIDATION_PREDICTIONS as DEFAULT_LINEAR_REGRESSION_VALIDATION_PREDICTIONS,
    calculate_metrics,
    predict_partition,
    select_predictor_columns,
)
from src.models.prepare_data import (
    DEFAULT_DATASET,
    PARTITION_PERIODS,
    partition_dataset,
)


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = PROJECT_ROOT / "reports" / "random_forest_results.json"
DEFAULT_FEATURE_IMPORTANCE = (
    PROJECT_ROOT / "reports" / "random_forest_feature_importance.json"
)
DEFAULT_VALIDATION_PREDICTIONS = (
    PROJECT_ROOT / "data" / "processed" / "random_forest_validation_predictions.parquet"
)
DEFAULT_TEST_PREDICTIONS = (
    PROJECT_ROOT / "data" / "processed" / "random_forest_test_predictions.parquet"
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
MODEL_PARAMETERS: dict[str, object] = {
    "n_estimators": 300,
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 2,
    "max_features": 1.0,
    "random_state": 42,
    "n_jobs": -1,
}
EVALUATION_PARTITIONS = ("validation", "testing")
PREDICTION_PATHS = {
    "validation": DEFAULT_VALIDATION_PREDICTIONS,
    "testing": DEFAULT_TEST_PREDICTIONS,
}
BASELINE_PREDICTION_PATHS = {
    "validation": DEFAULT_BASELINE_VALIDATION_PREDICTIONS,
    "testing": DEFAULT_BASELINE_TEST_PREDICTIONS,
}
LINEAR_REGRESSION_PREDICTION_PATHS = {
    "validation": DEFAULT_LINEAR_REGRESSION_VALIDATION_PREDICTIONS,
    "testing": DEFAULT_LINEAR_REGRESSION_TEST_PREDICTIONS,
}
EXPECTED_PREDICTORS = (
    "aqi_current_day",
    "aqi_lag_1d",
    "aqi_lag_2d",
    "aqi_lag_3d",
    "aqi_lag_7d",
    "aqi_rolling_mean_3d",
    "aqi_rolling_mean_7d",
    "pm25_mean_origin_day",
    "pm10_mean_origin_day",
    "no2_mean_origin_day",
    "so2_mean_origin_day",
    "co_mean_origin_day",
    "ozone_mean_origin_day",
    "nh3_mean_origin_day",
    "temperature_mean_origin_day",
    "humidity_mean_origin_day",
    "wind_speed_mean_origin_day",
    "month",
    "day_of_week",
    "day_of_year",
)


def build_random_forest_pipeline(
    predictor_columns: Sequence[str],
) -> Pipeline:
    """Create training-fitted median imputation followed by Random Forest."""
    forbidden = {
        name
        for name in predictor_columns
        if name in {"station_id", "station_name", "agency", "date", TARGET_COLUMN}
        or "target" in name.lower()
        or "next_day" in name.lower()
    }
    if forbidden:
        raise ValueError(f"Forbidden model predictors: {sorted(forbidden)}")
    if not predictor_columns:
        raise ValueError("At least one predictor column is required.")

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                SimpleImputer(strategy="median", keep_empty_features=True),
                list(predictor_columns),
            )
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", RandomForestRegressor(**MODEL_PARAMETERS)),
        ]
    )


def train_random_forest(
    training_partition: pd.DataFrame,
    predictor_columns: Sequence[str],
) -> Pipeline:
    """Fit the Random Forest pipeline on valid-target training rows only."""
    required = set(predictor_columns) | {TARGET_COLUMN}
    missing_columns = sorted(required - set(training_partition.columns))
    if missing_columns:
        raise ValueError(f"Training data is missing columns: {missing_columns}")

    target = pd.to_numeric(training_partition[TARGET_COLUMN], errors="raise")
    valid_target = target.notna()
    if not valid_target.any():
        raise ValueError("Training data contains no valid next-day AQI targets.")

    model = build_random_forest_pipeline(predictor_columns)
    model.fit(
        training_partition.loc[valid_target, list(predictor_columns)],
        target.loc[valid_target],
    )
    return model


def feature_importance_records(
    model: Pipeline, predictor_columns: Sequence[str]
) -> list[dict[str, object]]:
    """Return all fitted feature importances sorted by rank and score."""
    importances = model.named_steps["regressor"].feature_importances_
    if len(importances) != len(predictor_columns):
        raise ValueError("Feature importance count does not match predictor columns.")
    records = [
        {"feature": feature, "importance": float(importance)}
        for feature, importance in zip(predictor_columns, importances, strict=True)
    ]
    records.sort(key=lambda record: (-float(record["importance"]), str(record["feature"])))
    for rank, record in enumerate(records, start=1):
        record["rank"] = rank
    return records


def _raw_partition_row_counts(dataset: pd.DataFrame) -> dict[str, int]:
    dates = pd.to_datetime(dataset["date"], errors="raise")
    timezone = dates.dt.tz
    counts: dict[str, int] = {}
    for name in ("training", *EVALUATION_PARTITIONS):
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
        if not isinstance(summary, dict) or summary.get(
            "rows_with_valid_targets"
        ) != len(partitions[name]):
            raise ValueError(
                f"The {name} partition does not match model_data_audit.json."
            )


def _assert_same_prediction_keys(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    partition_name: str,
    model_names: str,
) -> None:
    key_columns = ["station_id", "date"]
    left_keys = (
        left.loc[:, key_columns]
        .sort_values(key_columns, kind="stable")
        .reset_index(drop=True)
    )
    right_keys = (
        right.loc[:, key_columns]
        .sort_values(key_columns, kind="stable")
        .reset_index(drop=True)
    )
    try:
        pd.testing.assert_frame_equal(
            left_keys, right_keys, check_dtype=False, check_exact=True
        )
    except AssertionError as error:
        raise ValueError(
            f"{model_names} {partition_name} predictions do not contain matching "
            "station IDs and dates."
        ) from error


def _assert_metrics_match(
    actual: dict[str, float | None],
    expected: object,
    description: str,
) -> None:
    if not isinstance(expected, dict):
        raise ValueError(f"{description} metrics are missing.")
    for name in ("mae", "rmse", "r2"):
        expected_value = expected.get(name)
        actual_value = actual[name]
        if expected_value is None or actual_value is None:
            if expected_value != actual_value:
                raise ValueError(f"{description} {name} does not match its report.")
        elif not math.isclose(
            float(expected_value), float(actual_value), rel_tol=1e-10, abs_tol=1e-10
        ):
            raise ValueError(f"{description} {name} does not match its report.")


def _metric_improvement(
    reference_mae: float | None, random_forest_mae: float | None
) -> dict[str, object]:
    if reference_mae is None or random_forest_mae is None:
        return {
            "mae_improvement_aqi_points": None,
            "mae_improvement_percent": None,
            "result": "unavailable",
        }
    improvement = float(reference_mae - random_forest_mae)
    percent = (
        float(improvement / reference_mae * 100) if reference_mae != 0 else None
    )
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


def run_random_forest(
    dataset_path: Path = DEFAULT_DATASET,
    audit_path: Path = DEFAULT_AUDIT,
    baseline_results_path: Path = DEFAULT_BASELINE_RESULTS,
    linear_regression_results_path: Path = DEFAULT_LINEAR_REGRESSION_RESULTS,
    results_path: Path = DEFAULT_RESULTS,
    feature_importance_path: Path = DEFAULT_FEATURE_IMPORTANCE,
    validation_predictions_path: Path = DEFAULT_VALIDATION_PREDICTIONS,
    test_predictions_path: Path = DEFAULT_TEST_PREDICTIONS,
    baseline_validation_predictions_path: Path = (
        DEFAULT_BASELINE_VALIDATION_PREDICTIONS
    ),
    baseline_test_predictions_path: Path = DEFAULT_BASELINE_TEST_PREDICTIONS,
    linear_regression_validation_predictions_path: Path = (
        DEFAULT_LINEAR_REGRESSION_VALIDATION_PREDICTIONS
    ),
    linear_regression_test_predictions_path: Path = (
        DEFAULT_LINEAR_REGRESSION_TEST_PREDICTIONS
    ),
) -> dict[str, object]:
    """Train on 2018–2023, evaluate two holdouts, and compare identical cohorts."""
    dataset_path = Path(dataset_path)
    dataset = pd.read_parquet(dataset_path, engine="pyarrow")
    partitions, _ = partition_dataset(dataset)
    audit = _load_json(Path(audit_path), "Model data audit")
    baseline_results = _load_json(
        Path(baseline_results_path), "Persistence baseline results"
    )
    linear_results = _load_json(
        Path(linear_regression_results_path), "Linear Regression results"
    )
    _check_audit_counts(audit, partitions)

    predictor_columns = select_predictor_columns(dataset)
    if predictor_columns != list(EXPECTED_PREDICTORS):
        raise ValueError(
            "Forecasting dataset predictors differ from the expected 20-feature set: "
            f"{predictor_columns}"
        )
    linear_predictors = linear_results.get("predictor_columns")
    if linear_predictors != predictor_columns:
        raise ValueError(
            "Random Forest predictors do not match the validated Linear Regression list."
        )

    model = train_random_forest(partitions["training"], predictor_columns)
    importance = feature_importance_records(model, predictor_columns)
    raw_row_counts = _raw_partition_row_counts(dataset)
    evaluation_results: dict[str, object] = {}
    prediction_paths = {
        "validation": Path(validation_predictions_path),
        "testing": Path(test_predictions_path),
    }
    baseline_paths = {
        "validation": Path(baseline_validation_predictions_path),
        "testing": Path(baseline_test_predictions_path),
    }
    linear_paths = {
        "validation": Path(linear_regression_validation_predictions_path),
        "testing": Path(linear_regression_test_predictions_path),
    }

    for name in EVALUATION_PARTITIONS:
        partition = partitions[name]
        full_predictions = predict_partition(model, partition, predictor_columns)
        full_summary = _evaluation_summary(
            full_predictions,
            total_rows=raw_row_counts[name],
            valid_target_rows=len(partition),
        )
        common_predictions = full_predictions.loc[
            full_predictions[CURRENT_AQI_COLUMN].notna()
        ].reset_index(drop=True)

        baseline_predictions = pd.read_parquet(baseline_paths[name], engine="pyarrow")
        linear_predictions = pd.read_parquet(linear_paths[name], engine="pyarrow")
        expected_baseline_predictions, baseline_summary = evaluate_persistence(
            partition
        )
        _assert_same_prediction_keys(
            baseline_predictions,
            expected_baseline_predictions,
            partition_name=name,
            model_names="Persistence and expected cohort",
        )
        _assert_same_prediction_keys(
            common_predictions,
            baseline_predictions,
            partition_name=name,
            model_names="Random Forest and persistence",
        )
        _assert_same_prediction_keys(
            common_predictions,
            linear_predictions,
            partition_name=name,
            model_names="Random Forest and Linear Regression",
        )

        baseline_metrics = calculate_metrics(
            baseline_predictions["aqi_next_day"],
            baseline_predictions["prediction"],
        )
        linear_metrics = calculate_metrics(
            linear_predictions[ACTUAL_COLUMN],
            linear_predictions[PREDICTION_COLUMN],
        )
        random_forest_metrics = calculate_metrics(
            common_predictions[ACTUAL_COLUMN],
            common_predictions[PREDICTION_COLUMN],
        )

        baseline_partitions = baseline_results.get("partitions")
        if not isinstance(baseline_partitions, dict):
            raise ValueError("Baseline results do not contain partition metrics.")
        baseline_report = baseline_partitions.get(name)
        if not isinstance(baseline_report, dict):
            raise ValueError(f"Baseline results are missing {name} metrics.")
        if baseline_report.get("rows_eligible_for_persistence_evaluation") != len(
            baseline_predictions
        ):
            raise ValueError(f"Baseline {name} results do not match predictions.")
        _assert_metrics_match(
            baseline_metrics,
            baseline_report.get("metrics"),
            f"Persistence {name}",
        )

        linear_partitions = linear_results.get("evaluations")
        if not isinstance(linear_partitions, dict):
            raise ValueError(
                "Linear Regression results do not contain evaluation partitions."
            )
        linear_report = linear_partitions.get(name)
        if not isinstance(linear_report, dict):
            raise ValueError(f"Linear Regression results are missing {name} metrics.")
        linear_comparison = linear_report.get(
            "persistence_comparison_identical_cohort"
        )
        if not isinstance(linear_comparison, dict):
            raise ValueError(
                f"Linear Regression {name} identical-cohort metrics are missing."
            )
        if linear_comparison.get("evaluated_rows") != len(linear_predictions):
            raise ValueError(
                f"Linear Regression {name} results do not match predictions."
            )
        _assert_metrics_match(
            linear_metrics,
            linear_comparison.get("linear_regression_metrics"),
            f"Linear Regression {name}",
        )

        comparison = {
            "evaluated_rows": len(common_predictions),
            "evaluation_coverage_percent": (
                float(len(common_predictions) / len(partition) * 100)
                if len(partition)
                else 0.0
            ),
            "cohort": (
                "Valid next-day target and valid current-day AQI; station/date "
                "keys match persistence and Linear Regression prediction files."
            ),
            "metrics_by_model": {
                "persistence": baseline_metrics,
                "linear_regression": linear_metrics,
                "random_forest": random_forest_metrics,
            },
            "random_forest_vs_persistence_mae": _metric_improvement(
                baseline_metrics["mae"], random_forest_metrics["mae"]
            ),
            "random_forest_vs_linear_regression_mae": _metric_improvement(
                linear_metrics["mae"], random_forest_metrics["mae"]
            ),
            "random_forest_minus_persistence_metrics": {
                metric: (
                    float(random_forest_metrics[metric] - baseline_metrics[metric])
                    if random_forest_metrics[metric] is not None
                    and baseline_metrics[metric] is not None
                    else None
                )
                for metric in ("mae", "rmse", "r2")
            },
            "random_forest_minus_linear_regression_metrics": {
                metric: (
                    float(random_forest_metrics[metric] - linear_metrics[metric])
                    if random_forest_metrics[metric] is not None
                    and linear_metrics[metric] is not None
                    else None
                )
                for metric in ("mae", "rmse", "r2")
            },
            "prediction_keys_match_all_models": True,
        }
        evaluation_results[name] = {
            "full_model_evaluation": full_summary,
            "identical_cohort_comparison": comparison,
        }
        _write_atomically(
            prediction_paths[name],
            lambda temporary_path, output=common_predictions: output.to_parquet(
                temporary_path, index=False, engine="pyarrow"
            ),
        )
        LOGGER.info(
            "%s: full evaluation %d/%d; identical comparison cohort %d rows.",
            name,
            full_summary["evaluated_rows"],
            full_summary["valid_target_rows"],
            len(common_predictions),
        )

    feature_importance_report = {
        "model": "RandomForestRegressor",
        "importance_interpretation": (
            "Feature importance describes predictive contribution in this fitted "
            "model and does not establish causation or scientific importance."
        ),
        "features": importance,
    }
    importance_path = Path(feature_importance_path)
    _write_json(feature_importance_report, importance_path)

    report: dict[str, object] = {
        "model": "RandomForestRegressor",
        "model_configuration": {
            "estimator": "sklearn.ensemble.RandomForestRegressor",
            **MODEL_PARAMETERS,
            "sklearn_version": sklearn.__version__,
        },
        "target_column": TARGET_COLUMN,
        "predictor_columns": predictor_columns,
        "preprocessing": {
            "transformer": "ColumnTransformer",
            "numerical_pipeline": [
                "SimpleImputer(strategy='median', keep_empty_features=True)"
            ],
            "scaling": False,
            "fit_scope": "training partition only (2018–2023)",
            "target_imputation": False,
        },
        "missing_value_handling": (
            "Missing numerical predictors are median-imputed using training-only "
            "statistics. Missing targets are excluded. The source Parquet is unchanged."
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
        "training_rows": len(partitions["training"]),
        "forward_evaluation": {
            "date_range": {
                "start": PARTITION_PERIODS["forward_evaluation"][0],
                "end": "2026-09-30",
            },
            "used_for_training_tuning_or_model_selection": False,
        },
        "evaluations": evaluation_results,
        "prediction_file_cohort": (
            "Prediction files contain valid-target rows with valid aqi_current_day, "
            "matching the persistence and Linear Regression files. Full-model "
            "metrics also include valid-target rows with missing aqi_current_day."
        ),
        "feature_importance_report": str(importance_path),
        "top_10_feature_importances": importance[:10],
        "warnings_and_limitations": [
            "Feature importance describes model-specific predictive contribution, not causation or scientific importance.",
            "The 2026 forward-evaluation partition was not used for training, tuning, or model selection.",
            "Prediction artifacts contain the identical persistence/Linear Regression comparison cohort; full-cohort predictions with missing current AQI are summarized in this report but not written to those artifacts.",
            "Random Forest feature importance can be biased toward features with many possible split points and should not be interpreted causally.",
        ],
    }
    _write_json(report, Path(results_path))
    LOGGER.info("Wrote Random Forest results to %s.", results_path)
    return report


def main() -> None:
    """Run Random Forest training and evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument(
        "--baseline-results", type=Path, default=DEFAULT_BASELINE_RESULTS
    )
    parser.add_argument(
        "--linear-regression-results",
        type=Path,
        default=DEFAULT_LINEAR_REGRESSION_RESULTS,
    )
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument(
        "--feature-importance", type=Path, default=DEFAULT_FEATURE_IMPORTANCE
    )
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
    run_random_forest(
        dataset_path=args.dataset,
        audit_path=args.audit,
        baseline_results_path=args.baseline_results,
        linear_regression_results_path=args.linear_regression_results,
        results_path=args.results,
        feature_importance_path=args.feature_importance,
        validation_predictions_path=args.validation_predictions,
        test_predictions_path=args.test_predictions,
    )


if __name__ == "__main__":
    main()
