"""Evaluate experimental-feature Random Forest performance on 2025 data."""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from src.features.build_features import get_feature_names
from src.features.experimental_features import (
    DEFAULT_OUTPUT as DEFAULT_EXPERIMENTAL_DATASET,
    EXPERIMENTAL_FEATURE_NAMES,
)
from src.evaluation.error_analysis import classify_aqi
from src.models.baseline import (
    DEFAULT_TEST_PREDICTIONS as DEFAULT_PERSISTENCE_PREDICTIONS,
)
from src.models.linear_regression import (
    calculate_metrics,
    predict_partition,
)
from src.models.prepare_data import (
    DEFAULT_DATASET,
    PARTITION_PERIODS,
    partition_dataset,
)
from src.models.random_forest import (
    DEFAULT_TEST_PREDICTIONS as DEFAULT_BASELINE_RF_PREDICTIONS,
    MODEL_PARAMETERS,
    train_random_forest,
)


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PREDICTIONS = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "experimental_random_forest_test_predictions.parquet"
)
DEFAULT_REPORT = (
    PROJECT_ROOT / "reports" / "experimental_random_forest_2025_evaluation.json"
)
DEFAULT_DIAGNOSTICS = (
    PROJECT_ROOT / "reports" / "diagnostics" / "experimental_random_forest_2025"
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
MODEL_NAMES = (
    "baseline_random_forest",
    "experimental_random_forest",
    "persistence",
)
KEY_COLUMNS = ("station_id", "date")
CATEGORY_ORDER = (
    "Good",
    "Satisfactory",
    "Moderate",
    "Poor",
    "Very Poor",
    "Severe",
    "Outside CPCB range",
)


def _validate_dataset(dataset: pd.DataFrame, *, experimental: bool) -> pd.DataFrame:
    required_features = [
        *get_feature_names(),
        *(EXPERIMENTAL_FEATURE_NAMES if experimental else ()),
    ]
    required = {*KEY_COLUMNS, TARGET_COLUMN, CURRENT_AQI_COLUMN, *required_features}
    missing = sorted(required - set(dataset.columns))
    if missing:
        raise ValueError(f"Forecasting dataset is missing columns: {missing}")
    frame = dataset.copy()
    frame["station_id"] = frame["station_id"].astype("string")
    if frame["station_id"].isna().any():
        raise ValueError("Forecasting dataset contains a missing station_id.")
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    if frame["date"].isna().any():
        raise ValueError("Forecasting dataset contains an invalid date.")
    if frame.duplicated(list(KEY_COLUMNS)).any():
        raise ValueError("Forecasting dataset contains duplicate station/date rows.")
    for column in (TARGET_COLUMN, CURRENT_AQI_COLUMN, *required_features):
        if not pd.api.types.is_numeric_dtype(frame[column]):
            frame[column] = pd.to_numeric(frame[column], errors="raise")
    return frame


def _assert_same_keys(
    left: pd.DataFrame, right: pd.DataFrame, *, description: str
) -> None:
    left_keys = (
        left.loc[:, list(KEY_COLUMNS)]
        .sort_values(list(KEY_COLUMNS), kind="stable")
        .reset_index(drop=True)
    )
    right_keys = (
        right.loc[:, list(KEY_COLUMNS)]
        .sort_values(list(KEY_COLUMNS), kind="stable")
        .reset_index(drop=True)
    )
    try:
        pd.testing.assert_frame_equal(
            left_keys, right_keys, check_dtype=False, check_exact=True
        )
    except AssertionError as error:
        raise ValueError(f"{description} has mismatching station/date keys.") from error


def _assert_same_values(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    column: str,
    description: str,
) -> None:
    keys = list(KEY_COLUMNS)
    merged = left[[*keys, column]].merge(
        right[[*keys, column]],
        on=keys,
        how="outer",
        suffixes=("_left", "_right"),
        validate="one_to_one",
        indicator=True,
    )
    if not merged["_merge"].eq("both").all() or not np.allclose(
        merged[f"{column}_left"].to_numpy(dtype="float64"),
        merged[f"{column}_right"].to_numpy(dtype="float64"),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    ):
        raise ValueError(f"{description} differs across station/date keys.")


def _normalise_saved_predictions(
    predictions: pd.DataFrame,
    *,
    model_name: str,
) -> pd.DataFrame:
    if model_name == "persistence":
        required = {
            *KEY_COLUMNS,
            TARGET_COLUMN,
            CURRENT_AQI_COLUMN,
            "prediction",
        }
        missing = sorted(required - set(predictions.columns))
        if missing:
            raise ValueError(
                f"Persistence predictions are missing columns: {missing}"
            )
        frame = predictions.rename(
            columns={
                TARGET_COLUMN: ACTUAL_COLUMN,
                "prediction": PREDICTION_COLUMN,
            }
        ).copy()
    else:
        required = {
            *KEY_COLUMNS,
            ACTUAL_COLUMN,
            PREDICTION_COLUMN,
            CURRENT_AQI_COLUMN,
        }
        missing = sorted(required - set(predictions.columns))
        if missing:
            raise ValueError(
                f"{model_name} predictions are missing columns: {missing}"
            )
        frame = predictions.copy()
    frame["station_id"] = frame["station_id"].astype("string")
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    for column in (ACTUAL_COLUMN, PREDICTION_COLUMN, CURRENT_AQI_COLUMN):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame.duplicated(list(KEY_COLUMNS)).any():
        raise ValueError(f"{model_name} predictions contain duplicate keys.")
    return frame.loc[:, list(PREDICTION_COLUMNS)].reset_index(drop=True)


def _summary(
    predictions: pd.DataFrame,
    *,
    total_target_rows: int,
) -> dict[str, object]:
    finite = np.isfinite(
        predictions[[ACTUAL_COLUMN, PREDICTION_COLUMN]].to_numpy(dtype="float64")
    ).all(axis=1)
    valid = predictions.loc[finite]
    evaluated = len(valid)
    metrics = calculate_metrics(
        valid[ACTUAL_COLUMN],
        valid[PREDICTION_COLUMN],
    )
    return {
        "valid_target_rows": int(total_target_rows),
        "prediction_rows": len(predictions),
        "evaluated_rows": evaluated,
        "missing_or_invalid_prediction_rows": int(total_target_rows - evaluated),
        "evaluation_coverage_percent": (
            float(evaluated / total_target_rows * 100) if total_target_rows else 0.0
        ),
        "metrics": metrics,
    }


def _error_frame(predictions: pd.DataFrame, model_name: str) -> pd.DataFrame:
    frame = predictions.copy()
    frame["model"] = model_name
    frame["prediction_error"] = (
        frame[PREDICTION_COLUMN] - frame[ACTUAL_COLUMN]
    )
    frame["absolute_error"] = frame["prediction_error"].abs()
    frame["aqi_category"] = frame[ACTUAL_COLUMN].map(classify_aqi)
    target_dates = pd.to_datetime(frame["date"]) + pd.Timedelta(days=1)
    frame["target_date"] = target_dates
    frame["target_month"] = target_dates.dt.month
    return frame


def _group_metrics(
    error_frames: dict[str, pd.DataFrame],
    *,
    group_column: str,
    include_empty_categories: bool = False,
) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for model_name, frame in error_frames.items():
        valid = frame.loc[
            np.isfinite(frame["actual_aqi"])
            & np.isfinite(frame["predicted_aqi"])
            & frame[group_column].notna()
        ]
        if include_empty_categories:
            groups: Sequence[object] = CATEGORY_ORDER
            grouped = {key: part for key, part in valid.groupby(group_column)}
            iterable = (
                (key, grouped.get(key, valid.iloc[0:0])) for key in groups
            )
        else:
            iterable = valid.groupby(group_column, sort=True)
        for group_value, group in iterable:
            metrics = calculate_metrics(
                group[ACTUAL_COLUMN],
                group[PREDICTION_COLUMN],
            )
            records.append(
                {
                    "model": model_name,
                    group_column: group_value,
                    "observations": len(group),
                    "mae": metrics["mae"],
                    "rmse": metrics["rmse"],
                    "r2": metrics["r2"],
                    "mean_prediction_error": (
                        float(group["prediction_error"].mean())
                        if len(group)
                        else None
                    ),
                }
            )
    return pd.DataFrame(records)


def _paired_absolute_error_analysis(
    baseline: pd.DataFrame,
    experimental: pd.DataFrame,
) -> tuple[dict[str, object], pd.DataFrame]:
    _assert_same_keys(
        baseline,
        experimental,
        description="Baseline and experimental Random Forest shared cohort",
    )
    _assert_same_values(
        baseline,
        experimental,
        column=ACTUAL_COLUMN,
        description="Baseline and experimental actual AQI",
    )
    paired = baseline[
        [*KEY_COLUMNS, ACTUAL_COLUMN, PREDICTION_COLUMN]
    ].merge(
        experimental[[*KEY_COLUMNS, PREDICTION_COLUMN]],
        on=list(KEY_COLUMNS),
        how="inner",
        validate="one_to_one",
        suffixes=("_baseline", "_experimental"),
    )
    paired["baseline_absolute_error"] = (
        paired["predicted_aqi_baseline"] - paired[ACTUAL_COLUMN]
    ).abs()
    paired["experimental_absolute_error"] = (
        paired["predicted_aqi_experimental"] - paired[ACTUAL_COLUMN]
    ).abs()
    paired["absolute_error_difference_experimental_minus_baseline"] = (
        paired["experimental_absolute_error"] - paired["baseline_absolute_error"]
    )
    differences = paired[
        "absolute_error_difference_experimental_minus_baseline"
    ].to_numpy(dtype="float64")
    improves = differences < -1e-12
    worsens = differences > 1e-12
    ties = ~(improves | worsens)
    result = {
        "paired_observations": len(paired),
        "experimental_improves": int(improves.sum()),
        "experimental_worsens": int(worsens.sum()),
        "ties_within_1e-12_aqi_points": int(ties.sum()),
        "mean_absolute_error_change_experimental_minus_baseline": (
            float(differences.mean()) if differences.size else None
        ),
        "median_absolute_error_change_experimental_minus_baseline": (
            float(np.median(differences)) if differences.size else None
        ),
        "absolute_error_change_convention": (
            "Negative means the experimental model has lower absolute error."
        ),
    }
    return result, paired


def _raw_partition_count(dataset: pd.DataFrame) -> int:
    dates = dataset["date"]
    timezone = dates.dt.tz
    start, end = PARTITION_PERIODS["testing"]
    start_bound = pd.Timestamp(start, tz=timezone)
    end_bound = pd.Timestamp(end, tz=timezone)
    return int((dates.ge(start_bound) & dates.lt(end_bound)).sum())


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


def run_evaluation(
    *,
    baseline_dataset_path: Path = DEFAULT_DATASET,
    experimental_dataset_path: Path = DEFAULT_EXPERIMENTAL_DATASET,
    baseline_predictions_path: Path = DEFAULT_BASELINE_RF_PREDICTIONS,
    persistence_predictions_path: Path = DEFAULT_PERSISTENCE_PREDICTIONS,
    experimental_predictions_path: Path = DEFAULT_PREDICTIONS,
    report_path: Path = DEFAULT_REPORT,
    diagnostics_directory: Path = DEFAULT_DIAGNOSTICS,
) -> dict[str, object]:
    """Train matching baseline/experimental forests and evaluate on 2025 only."""
    baseline_dataset_path = Path(baseline_dataset_path)
    experimental_dataset_path = Path(experimental_dataset_path)
    for path in (baseline_dataset_path, experimental_dataset_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required feature dataset not found: {path}")

    baseline_dataset = _validate_dataset(
        pd.read_parquet(baseline_dataset_path, engine="pyarrow"),
        experimental=False,
    )
    experimental_dataset = _validate_dataset(
        pd.read_parquet(experimental_dataset_path, engine="pyarrow"),
        experimental=True,
    )
    baseline_partitions, _ = partition_dataset(baseline_dataset)
    experimental_partitions, _ = partition_dataset(experimental_dataset)
    for partition_name in ("training", "testing"):
        _assert_same_keys(
            baseline_partitions[partition_name],
            experimental_partitions[partition_name],
            description=f"Baseline/experimental {partition_name} partition",
        )
        left = baseline_partitions[partition_name].rename(
            columns={TARGET_COLUMN: ACTUAL_COLUMN}
        )
        right = experimental_partitions[partition_name].rename(
            columns={TARGET_COLUMN: ACTUAL_COLUMN}
        )
        _assert_same_values(
            left,
            right,
            column=ACTUAL_COLUMN,
            description=f"Baseline/experimental {partition_name} targets",
        )

    baseline_predictors = list(get_feature_names())
    experimental_predictors = [
        *baseline_predictors,
        *EXPERIMENTAL_FEATURE_NAMES,
    ]
    baseline_model = train_random_forest(
        baseline_partitions["training"], baseline_predictors
    )
    experimental_model = train_random_forest(
        experimental_partitions["training"], experimental_predictors
    )
    baseline_full = predict_partition(
        baseline_model, baseline_partitions["testing"], baseline_predictors
    )
    experimental_full = predict_partition(
        experimental_model,
        experimental_partitions["testing"],
        experimental_predictors,
    )
    baseline_full = _normalise_saved_predictions(
        baseline_full, model_name="baseline_random_forest"
    )
    experimental_full = _normalise_saved_predictions(
        experimental_full, model_name="experimental_random_forest"
    )

    saved_baseline = _normalise_saved_predictions(
        pd.read_parquet(baseline_predictions_path, engine="pyarrow"),
        model_name="baseline_random_forest",
    )
    persistence = _normalise_saved_predictions(
        pd.read_parquet(persistence_predictions_path, engine="pyarrow"),
        model_name="persistence",
    )
    # Existing RF predictions were saved only where current-day AQI is present.
    # Reproduction verifies those predictions before reporting the full target cohort.
    baseline_shared = baseline_full.loc[
        baseline_full[CURRENT_AQI_COLUMN].notna()
    ].reset_index(drop=True)
    _assert_same_keys(
        saved_baseline,
        baseline_shared,
        description="Saved and reproduced baseline Random Forest predictions",
    )
    for column in (ACTUAL_COLUMN, PREDICTION_COLUMN, CURRENT_AQI_COLUMN):
        _assert_same_values(
            saved_baseline,
            baseline_shared,
            column=column,
            description=f"Saved and reproduced baseline Random Forest {column}",
        )
    _assert_same_keys(
        saved_baseline,
        persistence,
        description="Existing baseline Random Forest and persistence predictions",
    )
    _assert_same_values(
        saved_baseline,
        persistence,
        column=ACTUAL_COLUMN,
        description="Existing Random Forest and persistence actual AQI",
    )
    _assert_same_values(
        saved_baseline,
        persistence,
        column=CURRENT_AQI_COLUMN,
        description="Existing Random Forest and persistence current-day AQI",
    )
    _assert_same_keys(
        baseline_full,
        experimental_full,
        description="Baseline and experimental full-target predictions",
    )
    _assert_same_values(
        baseline_full,
        experimental_full,
        column=ACTUAL_COLUMN,
        description="Baseline and experimental full-target actual AQI",
    )

    total_target_rows = len(baseline_partitions["testing"])
    full_predictions = {
        "baseline_random_forest": baseline_full,
        "experimental_random_forest": experimental_full,
        "persistence": persistence,
    }
    full_metrics = {
        name: _summary(frame, total_target_rows=total_target_rows)
        for name, frame in full_predictions.items()
    }
    common_keys = baseline_full.loc[
        baseline_full[CURRENT_AQI_COLUMN].notna(), list(KEY_COLUMNS)
    ]
    shared = {
        name: frame.merge(
            common_keys,
            on=list(KEY_COLUMNS),
            how="inner",
            validate="one_to_one",
        )
        for name, frame in full_predictions.items()
    }
    for name in MODEL_NAMES:
        _assert_same_keys(
            shared["baseline_random_forest"],
            shared[name],
            description=f"Shared cohort: baseline Random Forest vs {name}",
        )
        _assert_same_values(
            shared["baseline_random_forest"],
            shared[name],
            column=ACTUAL_COLUMN,
            description=f"Shared cohort actual AQI: baseline Random Forest vs {name}",
        )
    shared_metrics = {
        name: _summary(
            frame,
            total_target_rows=len(shared["baseline_random_forest"]),
        )
        for name, frame in shared.items()
    }
    paired_summary, paired_frame = _paired_absolute_error_analysis(
        shared["baseline_random_forest"],
        shared["experimental_random_forest"],
    )

    full_error_frames = {
        name: _error_frame(frame, name) for name, frame in full_predictions.items()
    }
    shared_error_frames = {
        name: _error_frame(frame, name) for name, frame in shared.items()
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
        "paired_random_forest_absolute_errors.csv": paired_frame,
    }
    diagnostics_directory = Path(diagnostics_directory)
    diagnostic_paths: dict[str, str] = {}
    for filename, frame in diagnostic_frames.items():
        path = diagnostics_directory / filename
        _write_atomically(
            path,
            lambda temporary_path, output=frame: output.to_csv(
                temporary_path, index=False, float_format="%.8f"
            ),
        )
        diagnostic_paths[filename] = str(path)

    severe_full = {
        name: _summary(
            frame.loc[frame[ACTUAL_COLUMN].map(classify_aqi).eq("Severe")],
            total_target_rows=int(
                baseline_full[ACTUAL_COLUMN].map(classify_aqi).eq("Severe").sum()
            ),
        )
        for name, frame in full_predictions.items()
    }
    severe_shared_rows = int(
        shared["baseline_random_forest"][ACTUAL_COLUMN]
        .map(classify_aqi)
        .eq("Severe")
        .sum()
    )
    severe_shared = {
        name: _summary(
            frame.loc[frame[ACTUAL_COLUMN].map(classify_aqi).eq("Severe")],
            total_target_rows=severe_shared_rows,
        )
        for name, frame in shared.items()
    }

    station_table = diagnostic_frames["station_performance.csv"]
    shared_station_table = station_table.loc[
        station_table["cohort"].eq("shared_all_three_models")
        & station_table["observations"].gt(0)
    ]
    station_performance = {
        name: {
            "highest_mae_station": (
                shared_station_table.loc[
                    shared_station_table["model"].eq(name)
                ]
                .sort_values(["mae", "station_id"], ascending=[False, True])
                .head(1)
                .to_dict("records")
            ),
            "lowest_mae_station": (
                shared_station_table.loc[
                    shared_station_table["model"].eq(name)
                ]
                .sort_values(["mae", "station_id"], ascending=[True, True])
                .head(1)
                .to_dict("records")
            ),
        }
        for name in MODEL_NAMES
    }
    monthly_table = diagnostic_frames["monthly_performance.csv"]
    shared_monthly = monthly_table.loc[
        monthly_table["cohort"].eq("shared_all_three_models")
    ]
    high_error_months = (
        shared_monthly.groupby("target_month", as_index=False)["mae"]
        .mean()
        .sort_values(["mae", "target_month"], ascending=[False, True])
        .head(3)["target_month"]
        .astype(int)
        .tolist()
    )

    report: dict[str, object] = {
        "evaluation": "2025 chronological test partition; origin dates 2025-01-01 through 2025-12-31.",
        "test_partition_status": (
            "2025 is not an untouched holdout. It was examined in prior project "
            "analyses; this run evaluates the experimental feature set on 2025 "
            "without tuning or feature selection from its results."
        ),
        "future_data_usage": {
            "2026_used": False,
            "hyperparameters_tuned_on_2025": False,
            "feature_selection_on_2025": False,
        },
        "training": {
            "partition": "2018–2023",
            "baseline_training_rows": len(baseline_partitions["training"]),
            "experimental_training_rows": len(
                experimental_partitions["training"]
            ),
            "baseline_predictors": baseline_predictors,
            "experimental_predictors": experimental_predictors,
            "experimental_predictors_added": list(EXPERIMENTAL_FEATURE_NAMES),
            "random_forest_parameters": MODEL_PARAMETERS,
            "preprocessing_fit_scope": "Training partition only; median imputer fit separately within each model pipeline.",
        },
        "test_cohort": {
            "total_rows_in_2025_date_range": _raw_partition_count(baseline_dataset),
            "valid_target_rows": total_target_rows,
            "unique_stations": int(
                baseline_partitions["testing"]["station_id"].nunique()
            ),
            "date_range": {
                "start": baseline_partitions["testing"]["date"]
                .min()
                .date()
                .isoformat(),
                "end": baseline_partitions["testing"]["date"]
                .max()
                .date()
                .isoformat(),
            },
        },
        "full_valid_target_cohort": {
            "cohort_definition": "All 2025 station/date rows with valid aqi_next_day targets.",
            "models": full_metrics,
            "persistence_note": (
                "Persistence is defined only when aqi_current_day is present. "
                "Its full-cohort metrics therefore use eligible rows and report "
                "the remaining rows as missing predictions; it is not falsely "
                "treated as having full coverage."
            ),
        },
        "shared_all_three_models_cohort": {
            "cohort_definition": "Station/date rows with valid targets and predictions from baseline RF, experimental RF, and persistence.",
            "evaluated_rows": len(shared["baseline_random_forest"]),
            "coverage_percent_of_valid_target_cohort": (
                float(len(shared["baseline_random_forest"]) / total_target_rows * 100)
                if total_target_rows
                else 0.0
            ),
            "keys_and_actual_values_verified": True,
            "models": shared_metrics,
        },
        "paired_absolute_error_comparison": paired_summary,
        "severe_events": {
            "category_definition": "CPCB Severe: AQI > 400 and <= 500; exact 400 belongs to Very Poor.",
            "full_valid_target_cohort_severe_count": int(
                baseline_full[ACTUAL_COLUMN].map(classify_aqi).eq("Severe").sum()
            ),
            "shared_cohort_severe_count": severe_shared_rows,
            "full_cohort_model_metrics": severe_full,
            "shared_cohort_model_metrics": severe_shared,
        },
        "station_findings_on_shared_cohort": station_performance,
        "months_with_highest_average_mae_on_shared_cohort": high_error_months,
        "diagnostic_csvs": diagnostic_paths,
        "prediction_output": str(experimental_predictions_path),
        "limitations": [
            "2025 was previously examined in project analyses and is not an untouched holdout.",
            "Persistence cannot produce a prediction when current-day AQI is missing.",
            "Station and monthly differences are descriptive and do not establish causes.",
            "AQI category boundaries use the existing CPCB continuous-value classifier.",
        ],
    }
    experimental_predictions_path = Path(experimental_predictions_path)
    _write_atomically(
        experimental_predictions_path,
        lambda temporary_path: experimental_full.loc[
            :, list(PREDICTION_COLUMNS)
        ].to_parquet(temporary_path, index=False, engine="pyarrow"),
    )
    report = _json_safe(report)
    _write_json(report, Path(report_path))
    LOGGER.info(
        "Wrote experimental RF test predictions (%d rows) and report to %s.",
        len(experimental_full),
        report_path,
    )
    return report


def main() -> None:
    """Run the experimental Random Forest 2025 evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument(
        "--experimental-dataset",
        type=Path,
        default=DEFAULT_EXPERIMENTAL_DATASET,
    )
    parser.add_argument(
        "--baseline-predictions",
        type=Path,
        default=DEFAULT_BASELINE_RF_PREDICTIONS,
    )
    parser.add_argument(
        "--persistence-predictions",
        type=Path,
        default=DEFAULT_PERSISTENCE_PREDICTIONS,
    )
    parser.add_argument(
        "--experimental-predictions",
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
        baseline_predictions_path=args.baseline_predictions,
        persistence_predictions_path=args.persistence_predictions,
        experimental_predictions_path=args.experimental_predictions,
        report_path=args.report,
        diagnostics_directory=args.diagnostics_directory,
    )


if __name__ == "__main__":
    main()
