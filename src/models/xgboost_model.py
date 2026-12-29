"""Train and evaluate an XGBoost AQI forecasting benchmark."""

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
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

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
from src.models.random_forest import (
    DEFAULT_RESULTS as DEFAULT_RANDOM_FOREST_RESULTS,
    DEFAULT_TEST_PREDICTIONS as DEFAULT_RANDOM_FOREST_TEST_PREDICTIONS,
    DEFAULT_VALIDATION_PREDICTIONS as DEFAULT_RANDOM_FOREST_VALIDATION_PREDICTIONS,
    EXPECTED_PREDICTORS,
)


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = PROJECT_ROOT / "reports" / "xgboost_results.json"
DEFAULT_FEATURE_IMPORTANCE = (
    PROJECT_ROOT / "reports" / "xgboost_feature_importance.json"
)
DEFAULT_VALIDATION_PREDICTIONS = (
    PROJECT_ROOT / "data" / "processed" / "xgboost_validation_predictions.parquet"
)
DEFAULT_TEST_PREDICTIONS = (
    PROJECT_ROOT / "data" / "processed" / "xgboost_test_predictions.parquet"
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
    "n_estimators": 600,
    "learning_rate": 0.05,
    "max_depth": 6,
    "min_child_weight": 3,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "objective": "reg:squarederror",
    "eval_metric": "mae",
    "tree_method": "hist",
    "random_state": 42,
    "n_jobs": -1,
}
EVALUATION_PARTITIONS = ("validation", "testing")
BASELINE_PREDICTION_PATHS = {
    "validation": DEFAULT_BASELINE_VALIDATION_PREDICTIONS,
    "testing": DEFAULT_BASELINE_TEST_PREDICTIONS,
}
LINEAR_PREDICTION_PATHS = {
    "validation": DEFAULT_LINEAR_REGRESSION_VALIDATION_PREDICTIONS,
    "testing": DEFAULT_LINEAR_REGRESSION_TEST_PREDICTIONS,
}
RANDOM_FOREST_PREDICTION_PATHS = {
    "validation": DEFAULT_RANDOM_FOREST_VALIDATION_PREDICTIONS,
    "testing": DEFAULT_RANDOM_FOREST_TEST_PREDICTIONS,
}


def build_xgboost_pipeline(predictor_columns: Sequence[str]) -> Pipeline:
    """Create a numeric-column selector and XGBoost pipeline with native NaN support."""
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
            ("numerical", "passthrough", list(predictor_columns)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", XGBRegressor(**MODEL_PARAMETERS)),
        ]
    )


def train_xgboost(
    training_partition: pd.DataFrame,
    predictor_columns: Sequence[str],
) -> Pipeline:
    """Fit XGBoost on finite-target training rows, preserving predictor NaNs."""
    required = set(predictor_columns) | {TARGET_COLUMN}
    missing_columns = sorted(required - set(training_partition.columns))
    if missing_columns:
        raise ValueError(f"Training data is missing columns: {missing_columns}")

    target = pd.to_numeric(training_partition[TARGET_COLUMN], errors="raise")
    target_values = target.to_numpy(dtype="float64", na_value=np.nan)
    valid_target = np.isfinite(target_values)
    if not valid_target.any():
        raise ValueError("Training data contains no finite next-day AQI targets.")

    model = build_xgboost_pipeline(predictor_columns)
    model.fit(
        training_partition.loc[valid_target, list(predictor_columns)],
        target.loc[valid_target],
    )
    return model


def sanitize_partition(
    partition: pd.DataFrame, predictor_columns: Sequence[str]
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Exclude infinite targets and convert infinite predictors to native missing values."""
    target = pd.to_numeric(partition[TARGET_COLUMN], errors="raise")
    target_values = target.to_numpy(dtype="float64", na_value=np.nan)
    finite_target = np.isfinite(target_values)
    result = partition.loc[finite_target].copy()

    infinite_predictors: dict[str, int] = {}
    for column in predictor_columns:
        values = pd.to_numeric(result[column], errors="raise").to_numpy(
            dtype="float64", na_value=np.nan
        )
        infinite = np.isinf(values)
        count = int(infinite.sum())
        if count:
            result.loc[infinite, column] = np.nan
        infinite_predictors[column] = count
    return result, {
        "non_finite_targets_excluded": int((~finite_target).sum()),
        "infinite_predictor_values_converted_to_missing": infinite_predictors,
        "infinite_predictor_values_converted_count": sum(infinite_predictors.values()),
    }


def gain_importance_records(
    model: Pipeline, predictor_columns: Sequence[str]
) -> list[dict[str, object]]:
    """Return all XGBoost gain importances, including unused predictors as zero."""
    gain_by_feature = model.named_steps["regressor"].get_booster().get_score(
        importance_type="gain"
    )
    scores = {feature: 0.0 for feature in predictor_columns}
    for key, importance in gain_by_feature.items():
        if key.startswith("f") and key[1:].isdigit():
            index = int(key[1:])
            if index < len(predictor_columns):
                scores[predictor_columns[index]] = float(importance)
        elif key in scores:
            scores[key] = float(importance)

    records: list[dict[str, object]] = [
        {"feature": feature, "gain_importance": score}
        for feature, score in scores.items()
    ]
    records.sort(
        key=lambda record: (
            -float(record["gain_importance"]),
            str(record["feature"]),
        )
    )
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
    actual: dict[str, float | None], expected: object, description: str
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
    reference_mae: float | None, xgboost_mae: float | None
) -> dict[str, object]:
    if reference_mae is None or xgboost_mae is None:
        return {
            "mae_improvement_aqi_points": None,
            "mae_improvement_percent": None,
            "result": "unavailable",
        }
    improvement = float(reference_mae - xgboost_mae)
    percent = float(improvement / reference_mae * 100) if reference_mae != 0 else None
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


def run_xgboost(
    dataset_path: Path = DEFAULT_DATASET,
    audit_path: Path = DEFAULT_AUDIT,
    baseline_results_path: Path = DEFAULT_BASELINE_RESULTS,
    linear_regression_results_path: Path = DEFAULT_LINEAR_REGRESSION_RESULTS,
    random_forest_results_path: Path = DEFAULT_RANDOM_FOREST_RESULTS,
    results_path: Path = DEFAULT_RESULTS,
    feature_importance_path: Path = DEFAULT_FEATURE_IMPORTANCE,
    validation_predictions_path: Path = DEFAULT_VALIDATION_PREDICTIONS,
    test_predictions_path: Path = DEFAULT_TEST_PREDICTIONS,
    baseline_validation_predictions_path: Path = (
        DEFAULT_BASELINE_VALIDATION_PREDICTIONS
    ),
    baseline_test_predictions_path: Path = DEFAULT_BASELINE_TEST_PREDICTIONS,
    linear_validation_predictions_path: Path = (
        DEFAULT_LINEAR_REGRESSION_VALIDATION_PREDICTIONS
    ),
    linear_test_predictions_path: Path = DEFAULT_LINEAR_REGRESSION_TEST_PREDICTIONS,
    random_forest_validation_predictions_path: Path = (
        DEFAULT_RANDOM_FOREST_VALIDATION_PREDICTIONS
    ),
    random_forest_test_predictions_path: Path = DEFAULT_RANDOM_FOREST_TEST_PREDICTIONS,
) -> dict[str, object]:
    """Fit on 2018–2023 and evaluate validation/test without using 2026."""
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
    random_forest_results = _load_json(
        Path(random_forest_results_path), "Random Forest results"
    )
    _check_audit_counts(audit, partitions)

    predictor_columns = select_predictor_columns(dataset)
    if predictor_columns != list(EXPECTED_PREDICTORS):
        raise ValueError(
            "Dataset predictors differ from the validated 20-feature list: "
            f"{predictor_columns}"
        )
    for name, result in (
        ("Linear Regression", linear_results),
        ("Random Forest", random_forest_results),
    ):
        if result.get("predictor_columns") != predictor_columns:
            raise ValueError(
                f"XGBoost predictors do not match {name}'s validated feature list."
            )

    clean_partitions: dict[str, pd.DataFrame] = {}
    infinite_value_report: dict[str, object] = {}
    for name in ("training", *EVALUATION_PARTITIONS):
        clean_partitions[name], infinite_value_report[name] = sanitize_partition(
            partitions[name], predictor_columns
        )
    model = train_xgboost(clean_partitions["training"], predictor_columns)
    raw_row_counts = _raw_partition_row_counts(dataset)
    evaluation_results: dict[str, object] = {}

    prediction_paths = {
        "validation": Path(validation_predictions_path),
        "testing": Path(test_predictions_path),
    }
    comparison_paths = {
        "persistence": {
            "validation": Path(baseline_validation_predictions_path),
            "testing": Path(baseline_test_predictions_path),
        },
        "linear_regression": {
            "validation": Path(linear_validation_predictions_path),
            "testing": Path(linear_test_predictions_path),
        },
        "random_forest": {
            "validation": Path(random_forest_validation_predictions_path),
            "testing": Path(random_forest_test_predictions_path),
        },
    }
    for name in EVALUATION_PARTITIONS:
        partition = clean_partitions[name]
        full_predictions = predict_partition(model, partition, predictor_columns)
        full_summary = _evaluation_summary(
            full_predictions,
            total_rows=raw_row_counts[name],
            valid_target_rows=len(partition),
        )
        common_predictions = full_predictions.loc[
            full_predictions[CURRENT_AQI_COLUMN].notna()
        ].reset_index(drop=True)

        model_prediction_frames = {
            model_name: pd.read_parquet(paths[name], engine="pyarrow")
            for model_name, paths in comparison_paths.items()
        }
        expected_baseline_predictions, _ = evaluate_persistence(partition)
        _assert_same_prediction_keys(
            model_prediction_frames["persistence"],
            expected_baseline_predictions,
            partition_name=name,
            model_names="Persistence and expected cohort",
        )
        for model_name, predictions in model_prediction_frames.items():
            _assert_same_prediction_keys(
                common_predictions,
                predictions,
                partition_name=name,
                model_names=f"XGBoost and {model_name}",
            )

        metrics_by_model = {
            "persistence": calculate_metrics(
                model_prediction_frames["persistence"]["aqi_next_day"],
                model_prediction_frames["persistence"]["prediction"],
            ),
            "linear_regression": calculate_metrics(
                model_prediction_frames["linear_regression"][ACTUAL_COLUMN],
                model_prediction_frames["linear_regression"][PREDICTION_COLUMN],
            ),
            "random_forest": calculate_metrics(
                model_prediction_frames["random_forest"][ACTUAL_COLUMN],
                model_prediction_frames["random_forest"][PREDICTION_COLUMN],
            ),
            "xgboost": calculate_metrics(
                common_predictions[ACTUAL_COLUMN],
                common_predictions[PREDICTION_COLUMN],
            ),
        }

        baseline_partition_report = baseline_results.get("partitions", {}).get(name)
        if not isinstance(baseline_partition_report, dict):
            raise ValueError(f"Persistence results are missing {name} metrics.")
        if baseline_partition_report.get(
            "rows_eligible_for_persistence_evaluation"
        ) != len(model_prediction_frames["persistence"]):
            raise ValueError(f"Persistence {name} predictions do not match its report.")
        _assert_metrics_match(
            metrics_by_model["persistence"],
            baseline_partition_report.get("metrics"),
            f"Persistence {name}",
        )

        linear_partition_report = linear_results.get("evaluations", {}).get(name)
        if not isinstance(linear_partition_report, dict):
            raise ValueError(f"Linear Regression results are missing {name} metrics.")
        linear_comparison = linear_partition_report.get(
            "persistence_comparison_identical_cohort"
        )
        if not isinstance(linear_comparison, dict):
            raise ValueError(
                f"Linear Regression {name} identical-cohort metrics are missing."
            )
        if linear_comparison.get("evaluated_rows") != len(
            model_prediction_frames["linear_regression"]
        ):
            raise ValueError(
                f"Linear Regression {name} prediction count does not match its report."
            )
        _assert_metrics_match(
            metrics_by_model["linear_regression"],
            linear_comparison.get("linear_regression_metrics"),
            f"Linear Regression {name}",
        )

        forest_partition_report = random_forest_results.get(
            "evaluations", {}
        ).get(name)
        if not isinstance(forest_partition_report, dict):
            raise ValueError(f"Random Forest results are missing {name} metrics.")
        forest_comparison = forest_partition_report.get(
            "identical_cohort_comparison"
        )
        if not isinstance(forest_comparison, dict):
            raise ValueError(
                f"Random Forest {name} identical-cohort metrics are missing."
            )
        if forest_comparison.get("evaluated_rows") != len(
            model_prediction_frames["random_forest"]
        ):
            raise ValueError(
                f"Random Forest {name} prediction count does not match its report."
            )
        _assert_metrics_match(
            metrics_by_model["random_forest"],
            forest_comparison.get("metrics_by_model", {}).get("random_forest"),
            f"Random Forest {name}",
        )

        comparisons = {
            f"xgboost_vs_{model_name}_mae": _metric_improvement(
                model_metrics["mae"], metrics_by_model["xgboost"]["mae"]
            )
            for model_name, model_metrics in metrics_by_model.items()
            if model_name != "xgboost"
        }
        metric_differences = {
            f"xgboost_minus_{model_name}": {
                metric: (
                    float(
                        metrics_by_model["xgboost"][metric]
                        - metrics_by_model[model_name][metric]
                    )
                    if metrics_by_model["xgboost"][metric] is not None
                    and metrics_by_model[model_name][metric] is not None
                    else None
                )
                for metric in ("mae", "rmse", "r2")
            }
            for model_name in ("persistence", "linear_regression", "random_forest")
        }
        evaluation_results[name] = {
            "full_model_evaluation": full_summary,
            "identical_cohort_comparison": {
                "evaluated_rows": len(common_predictions),
                "evaluation_coverage_percent": (
                    float(len(common_predictions) / len(partition) * 100)
                    if len(partition)
                    else 0.0
                ),
                "cohort": (
                    "Valid target and valid current-day AQI; station/date keys "
                    "match persistence, Linear Regression and Random Forest."
                ),
                "metrics_by_model": metrics_by_model,
                "mae_improvements": comparisons,
                "metric_differences": metric_differences,
                "prediction_keys_match_all_models": True,
            },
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

    importance = gain_importance_records(model, predictor_columns)
    importance_path = Path(feature_importance_path)
    _write_json(
        {
            "model": "XGBRegressor",
            "importance_type": "gain",
            "importance_interpretation": (
                "Gain importance describes model-specific predictive contribution; "
                "it does not establish causation or scientific importance."
            ),
            "features": importance,
        },
        importance_path,
    )

    warnings_and_limitations = [
        "Gain feature importance describes predictive contribution, not causation or scientific importance.",
        "The 2026 forward-evaluation partition was not used for training or model selection.",
        "Prediction artifacts contain only the shared persistence/Linear Regression/Random Forest cohort; full-cohort predictions with missing current AQI are summarized separately.",
    ]
    infinite_predictors_total = sum(
        int(details["infinite_predictor_values_converted_count"])
        for details in infinite_value_report.values()
    )
    non_finite_targets_total = sum(
        int(details["non_finite_targets_excluded"])
        for details in infinite_value_report.values()
    )
    if infinite_predictors_total:
        message = (
            f"{infinite_predictors_total} infinite predictor values were converted "
            "to NaN in in-memory partitions and handled natively by XGBoost."
        )
        LOGGER.warning(message)
        warnings_and_limitations.append(message)
    else:
        warnings_and_limitations.append(
            "No infinite predictor values were found in training, validation, or test data."
        )
    if non_finite_targets_total:
        message = (
            f"{non_finite_targets_total} non-finite target values were excluded "
            "from training and evaluation."
        )
        LOGGER.warning(message)
        warnings_and_limitations.append(message)

    report: dict[str, object] = {
        "model": "XGBRegressor",
        "model_configuration": {
            "estimator": "xgboost.XGBRegressor",
            **MODEL_PARAMETERS,
            "xgboost_version": xgboost.__version__,
            "scikit_learn_version": sklearn.__version__,
        },
        "target_column": TARGET_COLUMN,
        "predictor_columns": predictor_columns,
        "preprocessing": {
            "transformer": "ColumnTransformer",
            "numerical_pipeline": ["passthrough; XGBoost handles NaN natively"],
            "missing_predictor_imputation": False,
            "scaling": False,
            "fit_scope": "training partition only (2018–2023)",
            "target_imputation": False,
        },
        "missing_value_handling": (
            "Predictor NaN values are preserved for native XGBoost handling. "
            "Infinite predictor values, if any, are converted to NaN on in-memory "
            "partition copies and counted below. Non-finite targets are excluded."
        ),
        "infinite_value_handling": infinite_value_report,
        "date_ranges": {
            name: _date_range(clean_partitions[name])
            for name in ("training", "validation", "testing")
        },
        "row_counts": {
            name: {
                "total_rows": raw_row_counts[name],
                "valid_target_rows": len(clean_partitions[name]),
            }
            for name in ("training", "validation", "testing")
        },
        "training_rows": len(clean_partitions["training"]),
        "forward_evaluation": {
            "date_range": {
                "start": PARTITION_PERIODS["forward_evaluation"][0],
                "end": "2026-09-30",
            },
            "used_for_training_tuning_or_model_selection": False,
        },
        "evaluations": evaluation_results,
        "prediction_file_cohort": (
            "Valid-target rows with valid aqi_current_day, matching all three "
            "existing model prediction files. Full-cohort results are separately "
            "reported above."
        ),
        "feature_importance_report": str(importance_path),
        "top_10_feature_importances": importance[:10],
        "warnings_and_limitations": warnings_and_limitations,
    }
    _write_json(report, Path(results_path))
    LOGGER.info("Wrote XGBoost results to %s.", results_path)
    return report


def main() -> None:
    """Run XGBoost training and evaluation."""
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
    parser.add_argument(
        "--random-forest-results",
        type=Path,
        default=DEFAULT_RANDOM_FOREST_RESULTS,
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
    run_xgboost(
        dataset_path=args.dataset,
        audit_path=args.audit,
        baseline_results_path=args.baseline_results,
        linear_regression_results_path=args.linear_regression_results,
        random_forest_results_path=args.random_forest_results,
        results_path=args.results,
        feature_importance_path=args.feature_importance,
        validation_predictions_path=args.validation_predictions,
        test_predictions_path=args.test_predictions,
    )


if __name__ == "__main__":
    main()
