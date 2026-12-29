"""Forward-evaluate baseline and experimental Random Forests on 2026 data."""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from src.evaluation.error_analysis import classify_aqi
from src.features.build_features import get_feature_names
from src.features.experimental_features import (
    DEFAULT_OUTPUT as DEFAULT_EXPERIMENTAL_DATASET,
    EXPERIMENTAL_FEATURE_NAMES,
)
from src.models.baseline import (
    DEFAULT_AUDIT,
    evaluate_persistence,
)
from src.models.experimental_random_forest_evaluation import (
    CATEGORY_ORDER,
    _assert_same_keys,
    _assert_same_values,
    _error_frame,
    _group_metrics,
    _json_safe,
    _paired_absolute_error_analysis,
    _summary,
    _write_atomically,
    _write_json,
)
from src.models.linear_regression import predict_partition
from src.models.prepare_data import (
    DEFAULT_DATASET as DEFAULT_BASELINE_DATASET,
    partition_dataset,
)
from src.models.random_forest import (
    MODEL_PARAMETERS,
)
from src.models.random_forest import train_random_forest


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PREDICTIONS = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "experimental_random_forest_2026_predictions.parquet"
)
DEFAULT_REPORT = (
    PROJECT_ROOT / "reports" / "experimental_random_forest_2026_evaluation.json"
)
DEFAULT_DIAGNOSTICS = (
    PROJECT_ROOT / "reports" / "diagnostics" / "experimental_rf_2026"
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
MODEL_NAMES = (
    "baseline_random_forest",
    "experimental_random_forest",
    "persistence",
)


def _validate_feature_frames(
    baseline: pd.DataFrame, experimental: pd.DataFrame
) -> None:
    baseline_predictors = list(get_feature_names())
    experimental_predictors = [
        *baseline_predictors,
        *EXPERIMENTAL_FEATURE_NAMES,
    ]
    if len(experimental_predictors) != len(set(experimental_predictors)):
        raise ValueError("Experimental predictor list contains duplicate features.")
    for label, frame, expected in (
        ("Baseline", baseline, baseline_predictors),
        ("Experimental", experimental, experimental_predictors),
    ):
        missing = sorted(
            {*KEY_COLUMNS, TARGET_COLUMN, CURRENT_AQI_COLUMN, *expected}
            - set(frame.columns)
        )
        if missing:
            raise ValueError(f"{label} dataset is missing columns: {missing}")
        non_numeric = [
            feature
            for feature in expected
            if not pd.api.types.is_numeric_dtype(frame[feature])
        ]
        if non_numeric:
            raise ValueError(
                f"{label} predictors must be numeric: {non_numeric}"
            )
        forbidden = {
            "station_id",
            "date",
            TARGET_COLUMN,
            "station_name",
            "agency",
        } & set(expected)
        if forbidden:
            raise ValueError(f"Forbidden model predictors: {sorted(forbidden)}")


def _assert_original_features_match(
    baseline_partition: pd.DataFrame,
    experimental_partition: pd.DataFrame,
    *,
    partition_name: str,
) -> None:
    columns = [
        *KEY_COLUMNS,
        TARGET_COLUMN,
        *get_feature_names(),
    ]
    baseline_sorted = baseline_partition.loc[:, columns].sort_values(
        list(KEY_COLUMNS), kind="stable"
    ).reset_index(drop=True)
    experimental_sorted = experimental_partition.loc[:, columns].sort_values(
        list(KEY_COLUMNS), kind="stable"
    ).reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(
            baseline_sorted,
            experimental_sorted,
            check_dtype=False,
            check_exact=True,
        )
    except AssertionError as error:
        raise ValueError(
            f"Original features or targets differ in the {partition_name} partition."
        ) from error


def _normalise_predictions(
    predictions: pd.DataFrame, *, model_name: str
) -> pd.DataFrame:
    required = {
        *KEY_COLUMNS,
        ACTUAL_COLUMN,
        PREDICTION_COLUMN,
        CURRENT_AQI_COLUMN,
    }
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError(f"{model_name} predictions are missing columns: {missing}")
    frame = predictions.loc[:, list(PREDICTION_COLUMNS)].copy()
    frame["station_id"] = frame["station_id"].astype("string")
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    for column in (ACTUAL_COLUMN, PREDICTION_COLUMN, CURRENT_AQI_COLUMN):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame.duplicated(list(KEY_COLUMNS)).any():
        raise ValueError(f"{model_name} predictions contain duplicate keys.")
    return frame.reset_index(drop=True)


def _validate_partition_audit(
    audit: dict[str, object],
    *,
    training: pd.DataFrame,
    forward: pd.DataFrame,
) -> dict[str, object]:
    partition_summaries = audit.get("partitions")
    if not isinstance(partition_summaries, dict):
        raise ValueError("Model data audit does not contain partition summaries.")
    checked: dict[str, object] = {}
    for name, partition in (("training", training), ("forward_evaluation", forward)):
        summary = partition_summaries.get(name)
        if not isinstance(summary, dict):
            raise ValueError(f"Model data audit is missing {name} partition.")
        expected_rows = summary.get("rows_with_valid_targets")
        if expected_rows != len(partition):
            raise ValueError(
                f"The {name} partition has {len(partition)} valid targets, "
                f"but the audit reports {expected_rows}."
            )
        expected_range = summary.get("date_range")
        actual_range = (
            {
                "start": partition["date"].min().date().isoformat(),
                "end": partition["date"].max().date().isoformat(),
            }
            if not partition.empty
            else {"start": None, "end": None}
        )
        if expected_range != actual_range:
            raise ValueError(
                f"The {name} partition date range does not match model_data_audit.json."
            )
        checked[name] = {
            "rows_with_valid_targets": len(partition),
            "date_range": actual_range,
            "matches_model_data_audit": True,
        }
    return checked


def _add_prediction_bias(summary: dict[str, object], frame: pd.DataFrame) -> None:
    values = frame[[ACTUAL_COLUMN, PREDICTION_COLUMN]].to_numpy(dtype="float64")
    finite = np.isfinite(values).all(axis=1)
    error = values[finite, 1] - values[finite, 0]
    summary["mean_prediction_error"] = (
        float(error.mean()) if error.size else None
    )
    summary["mean_prediction_error_interpretation"] = (
        "predicted_aqi - actual_aqi; positive means overprediction and negative "
        "means underprediction."
    )


def _paired_group_comparison(
    paired: pd.DataFrame,
    *,
    group_column: str,
) -> pd.DataFrame:
    if group_column == "target_month":
        group_column = "target_month"
    records: list[dict[str, object]] = []
    for group_value, group in paired.groupby(group_column, sort=True, dropna=True):
        differences = group[
            "absolute_error_difference_experimental_minus_baseline"
        ].to_numpy(dtype="float64")
        improves = differences < -1e-12
        worsens = differences > 1e-12
        ties = ~(improves | worsens)
        baseline_mae = float(group["baseline_absolute_error"].mean())
        experimental_mae = float(group["experimental_absolute_error"].mean())
        records.append(
            {
                group_column: group_value,
                "observations": len(group),
                "baseline_mae": baseline_mae,
                "experimental_mae": experimental_mae,
                "experimental_minus_baseline_mae": (
                    experimental_mae - baseline_mae
                ),
                "experimental_improves_observations": int(improves.sum()),
                "experimental_worsens_observations": int(worsens.sum()),
                "ties_within_1e-12": int(ties.sum()),
                "experimental_improvement_rate_percent": (
                    float(improves.mean() * 100) if len(group) else None
                ),
            }
        )
    return pd.DataFrame(records)


def _consistency_summary(group_comparison: pd.DataFrame, group_name: str) -> dict[str, object]:
    if group_comparison.empty:
        return {
            "groups_with_lower_experimental_mae": 0,
            "groups_with_higher_experimental_mae": 0,
            "groups_with_equal_mae": 0,
            "total_groups": 0,
            "interpretation": f"No {group_name} groups had paired observations.",
        }
    difference = group_comparison[
        "experimental_minus_baseline_mae"
    ].to_numpy(dtype="float64")
    better = difference < -1e-12
    worse = difference > 1e-12
    return {
        "groups_with_lower_experimental_mae": int(better.sum()),
        "groups_with_higher_experimental_mae": int(worse.sum()),
        "groups_with_equal_mae": int((~(better | worse)).sum()),
        "total_groups": len(group_comparison),
        "interpretation": (
            f"Descriptive count of {group_name} groups; it does not establish "
            "cause or consistent future generalization."
        ),
    }


def _safe_json(value: object) -> object:
    return _json_safe(value)


def run_evaluation(
    *,
    baseline_dataset_path: Path = DEFAULT_BASELINE_DATASET,
    experimental_dataset_path: Path = DEFAULT_EXPERIMENTAL_DATASET,
    audit_path: Path = DEFAULT_AUDIT,
    predictions_path: Path = DEFAULT_PREDICTIONS,
    report_path: Path = DEFAULT_REPORT,
    diagnostics_directory: Path = DEFAULT_DIAGNOSTICS,
) -> dict[str, object]:
    """Train only on 2018–2023 and evaluate against the audited 2026 partition."""
    for path in (baseline_dataset_path, experimental_dataset_path, audit_path):
        if not Path(path).is_file():
            raise FileNotFoundError(f"Required evaluation input not found: {path}")
    baseline_dataset = pd.read_parquet(baseline_dataset_path, engine="pyarrow")
    experimental_dataset = pd.read_parquet(
        experimental_dataset_path, engine="pyarrow"
    )
    _validate_feature_frames(baseline_dataset, experimental_dataset)
    baseline_partitions, _ = partition_dataset(baseline_dataset)
    experimental_partitions, _ = partition_dataset(experimental_dataset)
    training = baseline_partitions["training"]
    experimental_training = experimental_partitions["training"]
    forward = baseline_partitions["forward_evaluation"]
    experimental_forward = experimental_partitions["forward_evaluation"]

    _assert_same_keys(
        training,
        experimental_training,
        description="Baseline and experimental training partitions",
    )
    _assert_same_keys(
        forward,
        experimental_forward,
        description="Baseline and experimental forward partitions",
    )
    _assert_original_features_match(
        training,
        experimental_training,
        partition_name="training",
    )
    _assert_original_features_match(
        forward,
        experimental_forward,
        partition_name="forward_evaluation",
    )

    with Path(audit_path).open(encoding="utf-8") as stream:
        audit = json.load(stream)
    if not isinstance(audit, dict):
        raise ValueError("Model data audit must contain a JSON object.")
    audit_validation = _validate_partition_audit(
        audit,
        training=training,
        forward=forward,
    )

    baseline_features = list(get_feature_names())
    experimental_features = [
        *baseline_features,
        *EXPERIMENTAL_FEATURE_NAMES,
    ]
    baseline_model = train_random_forest(training, baseline_features)
    experimental_model = train_random_forest(
        experimental_training,
        experimental_features,
    )
    baseline_predictions = _normalise_predictions(
        predict_partition(baseline_model, forward, baseline_features),
        model_name="Baseline Random Forest",
    )
    experimental_predictions = _normalise_predictions(
        predict_partition(
            experimental_model,
            experimental_forward,
            experimental_features,
        ),
        model_name="Experimental Random Forest",
    )
    persistence_predictions, persistence_summary = evaluate_persistence(forward)
    persistence_predictions = persistence_predictions.rename(
        columns={
            "aqi_next_day": ACTUAL_COLUMN,
            "prediction": PREDICTION_COLUMN,
        }
    )
    persistence_predictions = _normalise_predictions(
        persistence_predictions,
        model_name="Persistence",
    )

    full_target_count = len(forward)
    full_frames = {
        "baseline_random_forest": baseline_predictions,
        "experimental_random_forest": experimental_predictions,
        "persistence": persistence_predictions,
    }
    _assert_same_keys(
        baseline_predictions,
        experimental_predictions,
        description="Baseline and experimental forward predictions",
    )
    _assert_same_values(
        baseline_predictions,
        experimental_predictions,
        column=ACTUAL_COLUMN,
        description="Baseline and experimental forward actual AQI",
    )
    persistence_eligible_expected = baseline_predictions.loc[
        baseline_predictions[CURRENT_AQI_COLUMN].notna()
    ].reset_index(drop=True)
    _assert_same_keys(
        persistence_eligible_expected,
        persistence_predictions,
        description="Persistence and current-AQI-eligible forward predictions",
    )
    _assert_same_values(
        persistence_eligible_expected,
        persistence_predictions,
        column=ACTUAL_COLUMN,
        description="Persistence and model forward actual AQI",
    )
    _assert_same_values(
        persistence_eligible_expected,
        persistence_predictions,
        column=CURRENT_AQI_COLUMN,
        description="Persistence predictions and current-day AQI",
    )

    full_metrics: dict[str, dict[str, object]] = {}
    for name, frame in full_frames.items():
        summary = _summary(frame, total_target_rows=full_target_count)
        _add_prediction_bias(summary, frame)
        full_metrics[name] = summary

    shared_keys = persistence_predictions.loc[:, list(KEY_COLUMNS)]
    shared_frames = {
        name: frame.merge(
            shared_keys,
            on=list(KEY_COLUMNS),
            how="inner",
            validate="one_to_one",
        )
        for name, frame in full_frames.items()
    }
    for name, frame in shared_frames.items():
        _assert_same_keys(
            shared_frames["baseline_random_forest"],
            frame,
            description=f"Shared cohort baseline Random Forest and {name}",
        )
        _assert_same_values(
            shared_frames["baseline_random_forest"],
            frame,
            column=ACTUAL_COLUMN,
            description=f"Shared cohort actual AQI: baseline Random Forest and {name}",
        )
    shared_count = len(shared_frames["baseline_random_forest"])
    shared_metrics: dict[str, dict[str, object]] = {}
    for name, frame in shared_frames.items():
        summary = _summary(frame, total_target_rows=shared_count)
        _add_prediction_bias(summary, frame)
        shared_metrics[name] = summary

    paired_summary, paired_errors = _paired_absolute_error_analysis(
        shared_frames["baseline_random_forest"],
        shared_frames["experimental_random_forest"],
    )
    paired_errors["target_date"] = (
        pd.to_datetime(paired_errors["date"]) + pd.Timedelta(days=1)
    )
    paired_errors["target_month"] = paired_errors["target_date"].dt.month
    station_pair_comparison = _paired_group_comparison(
        paired_errors, group_column="station_id"
    )
    month_pair_comparison = _paired_group_comparison(
        paired_errors, group_column="target_month"
    )

    full_error_frames = {
        name: _error_frame(frame, name) for name, frame in full_frames.items()
    }
    shared_error_frames = {
        name: _error_frame(frame, name) for name, frame in shared_frames.items()
    }
    diagnostic_frames = {
        "aqi_category_performance.csv": pd.concat(
            [
                _group_metrics(
                    full_error_frames,
                    group_column="aqi_category",
                    include_empty_categories=True,
                ).assign(cohort="full_valid_target_or_model_eligible"),
                _group_metrics(
                    shared_error_frames,
                    group_column="aqi_category",
                    include_empty_categories=True,
                ).assign(cohort="shared_all_three_models"),
            ],
            ignore_index=True,
        ),
        "station_performance.csv": pd.concat(
            [
                _group_metrics(full_error_frames, group_column="station_id").assign(
                    cohort="full_valid_target_or_model_eligible"
                ),
                _group_metrics(shared_error_frames, group_column="station_id").assign(
                    cohort="shared_all_three_models"
                ),
            ],
            ignore_index=True,
        ),
        "monthly_performance.csv": pd.concat(
            [
                _group_metrics(full_error_frames, group_column="target_month").assign(
                    cohort="full_valid_target_or_model_eligible"
                ),
                _group_metrics(shared_error_frames, group_column="target_month").assign(
                    cohort="shared_all_three_models"
                ),
            ],
            ignore_index=True,
        ),
        "paired_random_forest_errors.csv": paired_errors,
        "paired_improvement_by_station.csv": station_pair_comparison,
        "paired_improvement_by_target_month.csv": month_pair_comparison,
    }
    diagnostics_directory = Path(diagnostics_directory)
    diagnostic_paths: dict[str, str] = {}
    for filename, frame in diagnostic_frames.items():
        path = diagnostics_directory / filename
        _write_atomically(
            path,
            lambda temporary_path, output=frame: output.to_csv(
                temporary_path,
                index=False,
                float_format="%.8f",
            ),
        )
        diagnostic_paths[filename] = str(path)

    severe_full_count = int(
        baseline_predictions[ACTUAL_COLUMN].map(classify_aqi).eq("Severe").sum()
    )
    severe_shared_count = int(
        shared_frames["baseline_random_forest"][ACTUAL_COLUMN]
        .map(classify_aqi)
        .eq("Severe")
        .sum()
    )

    def severe_metrics(
        source_frames: dict[str, pd.DataFrame], severe_count: int
    ) -> dict[str, dict[str, object]]:
        result: dict[str, dict[str, object]] = {}
        for name, frame in source_frames.items():
            severe = frame.loc[frame[ACTUAL_COLUMN].map(classify_aqi).eq("Severe")]
            summary = _summary(severe, total_target_rows=severe_count)
            _add_prediction_bias(summary, severe)
            result[name] = summary
        return result

    mean_absolute_error_change = paired_summary[
        "mean_absolute_error_change_experimental_minus_baseline"
    ]
    report: dict[str, object] = {
        "evaluation_type": "Frozen-model forward chronological evaluation.",
        "evaluation_period": {
            "partition": "forward_evaluation",
            "date_semantics": (
                "Prediction-file date is forecast-origin date D. The actual "
                "aqi_next_day target is matched to exact calendar date D+1."
            ),
            "origin_date_range": {
                "start": forward["date"].min().date().isoformat(),
                "end": forward["date"].max().date().isoformat(),
            },
            "target_date_range": {
                "start": (
                    forward["date"].min() + pd.Timedelta(days=1)
                ).date().isoformat(),
                "end": (
                    forward["date"].max() + pd.Timedelta(days=1)
                ).date().isoformat(),
            },
            "matches_existing_partition_report": audit_validation[
                "forward_evaluation"
            ]["matches_model_data_audit"],
            "partition_report_check": audit_validation,
        },
        "training": {
            "period": "2018–2023 only",
            "baseline_valid_target_rows": len(training),
            "experimental_valid_target_rows": len(experimental_training),
            "training_date_range": audit_validation["training"]["date_range"],
            "predictor_count_baseline": len(baseline_features),
            "predictor_count_experimental": len(experimental_features),
            "baseline_predictors": baseline_features,
            "experimental_predictors_added": list(EXPERIMENTAL_FEATURE_NAMES),
            "experimental_predictor_count_including_baseline": len(
                experimental_features
            ),
            "random_forest_hyperparameters": MODEL_PARAMETERS,
            "median_imputer_fit_scope": (
                "Training partition only; independently fitted inside each "
                "Random Forest pipeline."
            ),
            "validation_2024_used_for_training": False,
            "test_2025_used_for_training": False,
            "forward_2026_used_for_training_or_tuning": False,
        },
        "forward_cohort": {
            "valid_target_rows": full_target_count,
            "unique_stations": int(forward["station_id"].nunique()),
            "target_date_last_valid_day": (
                forward["date"].max() + pd.Timedelta(days=1)
            ).date().isoformat(),
            "row_count_and_date_range_match_audit": True,
        },
        "full_valid_target_cohort": {
            "definition": (
                "All forward-partition rows with valid aqi_next_day targets. "
                "Persistence is scored only where current-day AQI is available."
            ),
            "models": full_metrics,
            "persistence_eligible_rows": persistence_summary[
                "rows_eligible_for_persistence_evaluation"
            ],
            "persistence_rows_excluded_for_missing_current_aqi": (
                persistence_summary[
                    "rows_excluded_because_current_day_aqi_is_missing"
                ]
            ),
        },
        "shared_all_three_models_cohort": {
            "definition": (
                "Exact station/date keys where all three models have a finite "
                "prediction and the same valid actual target."
            ),
            "evaluated_rows": shared_count,
            "excluded_from_shared_cohort": full_target_count - shared_count,
            "coverage_percent_of_full_valid_target_cohort": (
                float(shared_count / full_target_count * 100)
                if full_target_count
                else 0.0
            ),
            "station_date_and_actual_values_verified": True,
            "models": shared_metrics,
        },
        "paired_random_forest_absolute_error_comparison": paired_summary,
        "paired_improvement_consistency": {
            "by_station": _consistency_summary(
                station_pair_comparison, "station"
            ),
            "by_target_month": _consistency_summary(
                month_pair_comparison, "target month"
            ),
            "overall_mean_absolute_error_change_experimental_minus_baseline": (
                mean_absolute_error_change
            ),
        },
        "severe_events": {
            "category_definition": (
                "CPCB Severe continuous AQI interval: >400 and <=500; exact 400 "
                "belongs to Very Poor."
            ),
            "full_valid_target_severe_observations": severe_full_count,
            "shared_cohort_severe_observations": severe_shared_count,
            "full_cohort_model_metrics": severe_metrics(
                full_frames, severe_full_count
            ),
            "shared_cohort_model_metrics": severe_metrics(
                shared_frames, severe_shared_count
            ),
        },
        "diagnostic_csvs": diagnostic_paths,
        "limitations": [
            "2026 is treated as a forward chronological evaluation; results are not used to tune models, features, or hyperparameters.",
            "Model training ends in 2023; validation 2024 and test 2025 are not used to fit either model.",
            "Persistence predictions are unavailable where current-day AQI is missing; missing predictions are not imputed or scored as zero.",
            "Group comparisons are descriptive and do not establish causal feature effects.",
        ],
    }
    predictions_path = Path(predictions_path)
    _write_atomically(
        predictions_path,
        lambda temporary_path: experimental_predictions.loc[
            :, list(PREDICTION_COLUMNS)
        ].to_parquet(temporary_path, index=False, engine="pyarrow"),
    )
    report = _safe_json(report)
    _write_json(report, Path(report_path))
    LOGGER.info(
        "Wrote %d forward predictions and evaluation report to %s.",
        len(experimental_predictions),
        report_path,
    )
    return report


def main() -> None:
    """Run the frozen 2026 forward evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-dataset",
        type=Path,
        default=DEFAULT_BASELINE_DATASET,
    )
    parser.add_argument(
        "--experimental-dataset",
        type=Path,
        default=DEFAULT_EXPERIMENTAL_DATASET,
    )
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument(
        "--predictions",
        type=Path,
        default=DEFAULT_PREDICTIONS,
    )
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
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
        predictions_path=args.predictions,
        report_path=args.report,
        diagnostics_directory=args.diagnostics_directory,
    )


if __name__ == "__main__":
    main()
