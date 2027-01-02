"""Compare saved AQI forecast predictions and generate diagnostic reports."""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import math
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Mapping

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.models.baseline import (
    DEFAULT_TEST_PREDICTIONS as BASELINE_TEST,
    DEFAULT_VALIDATION_PREDICTIONS as BASELINE_VALIDATION,
)
from src.models.linear_regression import (
    DEFAULT_TEST_PREDICTIONS as LINEAR_TEST,
    DEFAULT_VALIDATION_PREDICTIONS as LINEAR_VALIDATION,
    calculate_metrics,
)
from src.models.random_forest import (
    DEFAULT_TEST_PREDICTIONS as RANDOM_FOREST_TEST,
    DEFAULT_VALIDATION_PREDICTIONS as RANDOM_FOREST_VALIDATION,
)
from src.models.xgboost_model import (
    DEFAULT_TEST_PREDICTIONS as XGBOOST_TEST,
    DEFAULT_VALIDATION_PREDICTIONS as XGBOOST_VALIDATION,
)


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "model_error_analysis.json"
DEFAULT_DIAGNOSTICS = PROJECT_ROOT / "reports" / "diagnostics"
DEFAULT_FIGURES = PROJECT_ROOT / "reports" / "figures"
MODEL_NAMES = ("persistence", "linear_regression", "random_forest", "xgboost")
PARTITIONS = ("validation", "test")
MIN_CATEGORY_OBSERVATIONS = 30
CATEGORY_ORDER = (
    "Good",
    "Satisfactory",
    "Moderate",
    "Poor",
    "Very Poor",
    "Severe",
    "Outside CPCB range",
)
CATEGORY_BOUNDS = (
    ("Good", 0.0, 50.0),
    ("Satisfactory", 50.0, 100.0),
    ("Moderate", 100.0, 200.0),
    ("Poor", 200.0, 300.0),
    ("Very Poor", 300.0, 400.0),
    ("Severe", 400.0, 500.0),
)
PREDICTION_PATHS = {
    "persistence": {"validation": BASELINE_VALIDATION, "test": BASELINE_TEST},
    "linear_regression": {
        "validation": LINEAR_VALIDATION,
        "test": LINEAR_TEST,
    },
    "random_forest": {
        "validation": RANDOM_FOREST_VALIDATION,
        "test": RANDOM_FOREST_TEST,
    },
    "xgboost": {"validation": XGBOOST_VALIDATION, "test": XGBOOST_TEST},
}
PREDICTION_COLUMNS = {
    "persistence": ("aqi_next_day", "prediction"),
    "linear_regression": ("actual_aqi", "predicted_aqi"),
    "random_forest": ("actual_aqi", "predicted_aqi"),
    "xgboost": ("actual_aqi", "predicted_aqi"),
}
NORMALIZED_COLUMNS = (
    "model",
    "partition",
    "station_id",
    "date",
    "actual_aqi",
    "predicted_aqi",
    "prediction_error",
    "absolute_error",
    "aqi_category",
    "target_month",
    "valid_for_metrics",
)


def classify_aqi(value: object) -> str | None:
    """Assign a finite AQI value to a CPCB category using the stated breakpoints."""
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric_value):
        return None
    if numeric_value < 0 or numeric_value > 500:
        return "Outside CPCB range"
    for category, lower_exclusive, upper_inclusive in CATEGORY_BOUNDS:
        if lower_exclusive < numeric_value <= upper_inclusive:
            return category
    if numeric_value == 0:
        return "Good"
    return None


def calculate_error_metrics(
    actual: list[float] | np.ndarray,
    predicted: list[float] | np.ndarray,
) -> dict[str, float | None]:
    """Calculate forecast error metrics; reject invalid pairs instead of dropping them."""
    actual_values = np.asarray(actual, dtype="float64").reshape(-1)
    predicted_values = np.asarray(predicted, dtype="float64").reshape(-1)
    if actual_values.size != predicted_values.size:
        raise ValueError("Actual and predicted values must have the same length.")
    if not actual_values.size:
        return {
            "mae": None,
            "rmse": None,
            "r2": None,
            "mean_prediction_error": None,
            "median_absolute_error": None,
            "p90_absolute_error": None,
            "p95_absolute_error": None,
            "maximum_absolute_error": None,
        }
    if not np.isfinite(actual_values).all() or not np.isfinite(predicted_values).all():
        raise ValueError("Error metrics require finite actual and predicted values.")

    errors = predicted_values - actual_values
    absolute_errors = np.abs(errors)
    metrics = calculate_metrics(actual_values, predicted_values)
    return {
        "mae": metrics["mae"],
        "rmse": metrics["rmse"],
        "r2": metrics["r2"],
        "mean_prediction_error": float(errors.mean()),
        "median_absolute_error": float(np.median(absolute_errors)),
        "p90_absolute_error": float(np.quantile(absolute_errors, 0.90)),
        "p95_absolute_error": float(np.quantile(absolute_errors, 0.95)),
        "maximum_absolute_error": float(absolute_errors.max()),
    }


def _parse_ist_dates(values: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(values, errors="coerce")
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        return parsed.dt.tz_convert("Asia/Kolkata")
    if pd.api.types.is_datetime64_dtype(parsed.dtype):
        return parsed.dt.tz_localize("Asia/Kolkata")

    def convert(value: object) -> pd.Timestamp | pd.NaT:
        if pd.isna(value):
            return pd.NaT
        timestamp = pd.Timestamp(value)
        if timestamp.tzinfo is None:
            return timestamp.tz_localize("Asia/Kolkata")
        return timestamp.tz_convert("Asia/Kolkata")

    return parsed.map(convert)


def normalize_prediction_frame(
    model: str, partition: str, predictions: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Normalize model-specific prediction schemas and count invalid input rows."""
    if model not in PREDICTION_COLUMNS:
        raise ValueError(f"Unknown model: {model}")
    actual_column, prediction_column = PREDICTION_COLUMNS[model]
    required = {"station_id", "date", actual_column, prediction_column}
    missing_columns = sorted(required - set(predictions.columns))
    if missing_columns:
        raise ValueError(f"{model} predictions are missing columns: {missing_columns}")

    actual_original = predictions[actual_column]
    prediction_original = predictions[prediction_column]
    actual = pd.to_numeric(actual_original, errors="coerce")
    predicted = pd.to_numeric(prediction_original, errors="coerce")
    dates = _parse_ist_dates(predictions["date"])
    station_ids = predictions["station_id"].astype("string")
    actual_values = actual.to_numpy(dtype="float64", na_value=np.nan)
    predicted_values = predicted.to_numpy(dtype="float64", na_value=np.nan)
    actual_finite = np.isfinite(actual_values)
    prediction_finite = np.isfinite(predicted_values)
    date_valid = dates.notna().to_numpy()
    station_valid = station_ids.notna().to_numpy()
    valid = actual_finite & prediction_finite & date_valid & station_valid

    invalid_counts = {
        "missing_station_id": int((~station_valid).sum()),
        "invalid_date": int((~date_valid).sum()),
        "missing_or_non_numeric_actual": int(
            (actual.isna() & actual_original.notna()).sum()
            + actual_original.isna().sum()
        ),
        "non_finite_actual": int((~actual_finite & actual.notna().to_numpy()).sum()),
        "missing_or_non_numeric_prediction": int(
            (predicted.isna() & prediction_original.notna()).sum()
            + prediction_original.isna().sum()
        ),
        "non_finite_prediction": int(
            (~prediction_finite & predicted.notna().to_numpy()).sum()
        ),
    }
    invalid_rows = int((~valid).sum())
    frame = pd.DataFrame(
        {
            "model": model,
            "partition": partition,
            "station_id": station_ids,
            "date": dates,
            "actual_aqi": actual_values,
            "predicted_aqi": predicted_values,
            "prediction_error": predicted_values - actual_values,
            "absolute_error": np.abs(predicted_values - actual_values),
            "aqi_category": [classify_aqi(value) for value in actual_values],
            "target_month": (dates + pd.Timedelta(days=1)).dt.month,
            "valid_for_metrics": valid,
        },
        columns=NORMALIZED_COLUMNS,
    )
    return frame, {
        "input_rows": len(predictions),
        "valid_rows": int(valid.sum()),
        "invalid_rows_excluded_from_metrics": invalid_rows,
        "invalid_value_counts": invalid_counts,
    }


def _row_keys(frame: pd.DataFrame, mask: pd.Series | np.ndarray) -> list[tuple[str, str]]:
    selected = frame.loc[np.asarray(mask, dtype=bool), ["station_id", "date"]]
    return [
        (str(station_id), pd.Timestamp(date).isoformat())
        for station_id, date in selected.itertuples(index=False, name=None)
    ]


def _actual_values_by_key(
    frame: pd.DataFrame, mask: pd.Series | np.ndarray
) -> dict[tuple[str, str], list[float | None]]:
    selected = frame.loc[
        np.asarray(mask, dtype=bool), ["station_id", "date", "actual_aqi"]
    ]
    values: dict[tuple[str, str], list[float | None]] = defaultdict(list)
    for station_id, date, actual in selected.itertuples(index=False, name=None):
        key = (str(station_id), pd.Timestamp(date).isoformat())
        values[key].append(float(actual) if np.isfinite(actual) else None)
    return dict(values)


def validate_identical_cohorts(
    model_frames: Mapping[str, pd.DataFrame],
) -> dict[str, object]:
    """Check station/date multiplicity and actual AQI against persistence."""
    missing_models = sorted(set(MODEL_NAMES) - set(model_frames))
    if missing_models:
        raise ValueError(f"Prediction cohort is missing models: {missing_models}")
    reference = model_frames["persistence"]
    reference_key_valid = reference["station_id"].notna() & reference["date"].notna()
    reference_counts = Counter(_row_keys(reference, reference_key_valid))
    reference_actuals = _actual_values_by_key(reference, reference_key_valid)
    details: dict[str, object] = {}
    all_identical = True

    for model in MODEL_NAMES:
        frame = model_frames[model]
        key_valid = frame["station_id"].notna() & frame["date"].notna()
        key_counts = Counter(_row_keys(frame, key_valid))
        actuals = _actual_values_by_key(frame, key_valid)
        missing_keys = list((reference_counts - key_counts).elements())
        extra_keys = list((key_counts - reference_counts).elements())
        actual_mismatches: list[tuple[str, str]] = []
        for key in set(reference_actuals) & set(actuals):
            reference_values = reference_actuals[key]
            model_values = actuals[key]
            if len(reference_values) != len(model_values):
                continue
            for reference_value, model_value in zip(reference_values, model_values):
                if reference_value is None or model_value is None:
                    if reference_value != model_value:
                        actual_mismatches.append(key)
                elif not np.isclose(
                    reference_value, model_value, rtol=1e-12, atol=1e-12
                ):
                    actual_mismatches.append(key)
                    break

        duplicates = int(key_valid.sum() - len(key_counts))
        raw_identical = (
            not missing_keys
            and not extra_keys
            and not actual_mismatches
            and duplicates == 0
        )
        valid_keys = Counter(
            _row_keys(frame, frame["valid_for_metrics"])
        )
        reference_valid_keys = Counter(
            _row_keys(reference, reference["valid_for_metrics"])
        )
        valid_cohort_identical = valid_keys == reference_valid_keys
        model_identical = raw_identical and valid_cohort_identical
        if not model_identical:
            all_identical = False
        details[model] = {
            "input_rows": len(frame),
            "valid_metric_rows": int(frame["valid_for_metrics"].sum()),
            "duplicate_station_date_rows": duplicates,
            "missing_rows_vs_persistence": len(missing_keys),
            "extra_rows_vs_persistence": len(extra_keys),
            "actual_value_mismatches": len(actual_mismatches),
            "identical_raw_cohort": raw_identical,
            "identical_valid_evaluation_cohort": valid_cohort_identical,
            "mismatch_samples": {
                "missing_keys": [list(key) for key in sorted(set(missing_keys))[:10]],
                "extra_keys": [list(key) for key in sorted(set(extra_keys))[:10]],
                "actual_value_mismatches": [
                    list(key) for key in sorted(set(actual_mismatches))[:10]
                ],
            },
        }
    return {
        "reference_model": "persistence",
        "identical_across_all_models": all_identical,
        "comparative_metrics_available": all_identical,
        "models": details,
    }


def _valid_rows(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[frame["valid_for_metrics"]].copy()


def _performance_values(frame: pd.DataFrame) -> dict[str, object]:
    metrics = calculate_error_metrics(
        frame["actual_aqi"].to_numpy(), frame["predicted_aqi"].to_numpy()
    )
    return {"observation_count": len(frame), **metrics}


def category_performance_table(
    normalized_frames: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for partition in PARTITIONS:
        for model in MODEL_NAMES:
            valid = _valid_rows(normalized_frames[partition][model])
            for category in CATEGORY_ORDER:
                group = valid.loc[valid["aqi_category"] == category]
                records.append(
                    {
                        "partition": partition,
                        "model": model,
                        "aqi_category": category,
                        **_performance_values(group),
                        "insufficient_observations": (
                            len(group) < MIN_CATEGORY_OBSERVATIONS
                        ),
                        "minimum_observations_threshold": MIN_CATEGORY_OBSERVATIONS,
                    }
                )
    return pd.DataFrame(records)


def station_performance_table(
    normalized_frames: Mapping[str, pd.DataFrame],
    *,
    comparative_analysis_available: bool,
) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for partition in PARTITIONS:
        for model in MODEL_NAMES:
            valid = _valid_rows(normalized_frames[partition][model])
            for station_id, group in valid.groupby("station_id", sort=True):
                records.append(
                    {
                        "partition": partition,
                        "model": model,
                        "station_id": str(station_id),
                        **_performance_values(group),
                    }
                )
    table = pd.DataFrame(records)
    if table.empty:
        table = pd.DataFrame(
            columns=[
                "partition",
                "model",
                "station_id",
                "observation_count",
                "mae",
                "rmse",
                "r2",
                "mean_prediction_error",
                "median_absolute_error",
                "p90_absolute_error",
                "p95_absolute_error",
                "maximum_absolute_error",
            ]
        )
        table["model_rank_within_station"] = pd.Series(dtype="float64")
        table["rank_spread"] = pd.Series(dtype="float64")
        table["ranking_disagreement"] = pd.Series(dtype="bool")
        table["ranking_comparison_available"] = pd.Series(dtype="bool")
        return table

    station_group = table.groupby(["partition", "station_id"], sort=False)
    table["model_rank_within_station"] = station_group["mae"].rank(
        method="min", ascending=True
    )
    table["rank_spread"] = station_group["model_rank_within_station"].transform(
        lambda ranks: ranks.max() - ranks.min()
    )
    table["ranking_disagreement"] = table["rank_spread"] >= 2
    table["ranking_comparison_available"] = comparative_analysis_available
    return table


def monthly_performance_table(
    normalized_frames: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for partition in PARTITIONS:
        for model in MODEL_NAMES:
            valid = _valid_rows(normalized_frames[partition][model])
            for target_month in range(1, 13):
                group = valid.loc[valid["target_month"] == target_month]
                records.append(
                    {
                        "partition": partition,
                        "model": model,
                        "target_month": target_month,
                        **_performance_values(group),
                    }
                )
    return pd.DataFrame(records).sort_values(
        ["partition", "model", "target_month"], kind="stable"
    ).reset_index(drop=True)


def largest_error_table(
    normalized_frames: Mapping[str, pd.DataFrame], *, limit: int = 20
) -> pd.DataFrame:
    records: list[pd.DataFrame] = []
    for partition in PARTITIONS:
        for model in MODEL_NAMES:
            valid = _valid_rows(normalized_frames[partition][model])
            selected = valid.sort_values(
                ["absolute_error", "station_id", "date"],
                ascending=[False, True, True],
                kind="stable",
            ).head(limit)
            records.append(
                selected.loc[
                    :,
                    [
                        "partition",
                        "model",
                        "station_id",
                        "date",
                        "actual_aqi",
                        "predicted_aqi",
                        "prediction_error",
                        "absolute_error",
                    ],
                ]
            )
    if not records:
        return pd.DataFrame(
            columns=[
                "partition",
                "model",
                "station_id",
                "date",
                "actual_aqi",
                "predicted_aqi",
                "prediction_error",
                "absolute_error",
            ]
        )
    return pd.concat(records, ignore_index=True)


def _safe_value(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _safe_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_value(item) for item in value]
    if isinstance(value, np.generic):
        return _safe_value(value.item())
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _metric_records(frame: pd.DataFrame) -> list[dict[str, object]]:
    return _safe_value(frame.to_dict(orient="records"))


def _overall_results(
    normalized_frames: Mapping[str, pd.DataFrame],
    invalid_rows: Mapping[str, Mapping[str, dict[str, object]]],
) -> dict[str, object]:
    results: dict[str, object] = {}
    for partition in PARTITIONS:
        results[partition] = {}
        for model in MODEL_NAMES:
            valid = _valid_rows(normalized_frames[partition][model])
            results[partition][model] = {
                "input_rows": invalid_rows[partition][model]["input_rows"],
                "invalid_rows_excluded_from_metrics": invalid_rows[partition][model][
                    "invalid_rows_excluded_from_metrics"
                ],
                **_performance_values(valid),
            }
    return results


def _cohort_error_findings(
    overall: Mapping[str, object],
    normalized_frames: Mapping[str, pd.DataFrame],
) -> dict[str, object]:
    findings: dict[str, object] = {}
    for partition in PARTITIONS:
        findings[partition] = {"by_model": {}, "high_pollution_bias": {}}
        for model in MODEL_NAMES:
            metrics = overall[partition][model]
            mean_error = metrics["mean_prediction_error"]
            findings[partition]["by_model"][model] = {
                "mean_prediction_error": mean_error,
                "bias": (
                    "overpredicting"
                    if mean_error is not None and mean_error > 0
                    else "underpredicting"
                    if mean_error is not None and mean_error < 0
                    else "approximately unbiased"
                    if mean_error is not None
                    else "unavailable"
                ),
            }
            high_pollution = _valid_rows(normalized_frames[partition][model])
            high_pollution = high_pollution.loc[
                high_pollution["aqi_category"].isin(["Poor", "Very Poor", "Severe"])
            ]
            high_metrics = _performance_values(high_pollution)
            high_mean_error = high_metrics["mean_prediction_error"]
            findings[partition]["high_pollution_bias"][model] = {
                "actual_aqi_categories": ["Poor", "Very Poor", "Severe"],
                **high_metrics,
                "underpredicts_high_pollution": (
                    high_mean_error < 0
                    if high_metrics["observation_count"] >= MIN_CATEGORY_OBSERVATIONS
                    else None
                ),
                "insufficient_observations": (
                    high_metrics["observation_count"] < MIN_CATEGORY_OBSERVATIONS
                ),
            }
    return findings


def _station_findings(
    station_table: pd.DataFrame, cohort_matches: Mapping[str, object]
) -> dict[str, object]:
    findings: dict[str, object] = {}
    for partition in PARTITIONS:
        findings[partition] = {
            "extremes_by_model": {},
            "rank_disagreements_available": bool(
                cohort_matches["comparative_metrics_available"]
            ),
            "rank_disagreement_definition": (
                "Descriptive flag when a station's model MAE ranks span at least "
                "two positions; this is not a statistical significance test."
            ),
            "stations_with_model_rank_disagreement": [],
        }
        partition_table = station_table.loc[
            station_table["partition"] == partition
        ]
        for model in MODEL_NAMES:
            model_table = partition_table.loc[
                partition_table["model"] == model
            ].sort_values(["mae", "station_id"], kind="stable")
            findings[partition]["extremes_by_model"][model] = {
                "highest_error_stations": _metric_records(model_table.tail(5).sort_values("mae", ascending=False)),
                "lowest_error_stations": _metric_records(model_table.head(5)),
            }
        if findings[partition]["rank_disagreements_available"]:
            disagreements = partition_table.loc[
                partition_table["ranking_disagreement"]
            ]
            station_records = []
            for station_id, group in disagreements.groupby("station_id", sort=True):
                station_records.append(
                    {
                        "station_id": str(station_id),
                        "rank_spread": int(group["rank_spread"].max()),
                        "model_ranks": {
                            row["model"]: int(row["model_rank_within_station"])
                            for _, row in group.iterrows()
                        },
                    }
                )
            findings[partition]["stations_with_model_rank_disagreement"] = (
                station_records
            )
    return findings


def _monthly_findings(monthly_table: pd.DataFrame) -> dict[str, object]:
    findings: dict[str, object] = {
        "target_month_definition": "Forecast date plus one calendar day; use target AQI month.",
        "higher_error_definition": (
            "Monthly MAE above that model/partition's median non-empty monthly MAE."
        ),
        "by_model": {},
    }
    for model in MODEL_NAMES:
        above_by_partition: dict[str, set[int]] = {}
        medians: dict[str, float | None] = {}
        for partition in PARTITIONS:
            subset = monthly_table.loc[
                (monthly_table["model"] == model)
                & (monthly_table["partition"] == partition)
                & (monthly_table["observation_count"] > 0)
            ]
            median = float(subset["mae"].median()) if not subset.empty else None
            medians[partition] = median
            above_by_partition[partition] = (
                set(
                    subset.loc[subset["mae"] > median, "target_month"].astype(int)
                )
                if median is not None
                else set()
            )
        consistently_high = sorted(
            above_by_partition["validation"] & above_by_partition["test"]
        )
        findings["by_model"][model] = {
            "monthly_mae_median": medians,
            "months_above_median": {
                partition: sorted(months)
                for partition, months in above_by_partition.items()
            },
            "consistently_higher_error_target_months": consistently_high,
        }
    return findings


def _large_error_overlap(large_errors: pd.DataFrame) -> dict[str, object]:
    report: dict[str, object] = {}
    for partition in PARTITIONS:
        sets: dict[str, set[tuple[str, str]]] = {}
        for model in MODEL_NAMES:
            subset = large_errors.loc[
                (large_errors["partition"] == partition)
                & (large_errors["model"] == model)
            ]
            sets[model] = {
                (str(row.station_id), pd.Timestamp(row.date).isoformat())
                for row in subset.itertuples()
            }
        pairwise: dict[str, object] = {}
        for left, right in itertools.combinations(MODEL_NAMES, 2):
            overlap = sets[left] & sets[right]
            union = sets[left] | sets[right]
            pairwise[f"{left}_and_{right}"] = {
                "shared_top_error_observations": len(overlap),
                "jaccard_overlap": float(len(overlap) / len(union)) if union else 0.0,
            }
        common_to_all = set.intersection(*(sets[model] for model in MODEL_NAMES))
        report[partition] = {
            "top_n_per_model": 20,
            "pairwise_overlap": pairwise,
            "shared_by_all_models": [
                {"station_id": station, "date": date}
                for station, date in sorted(common_to_all)
            ],
        }
    return report


def _plot_category_mae(table: pd.DataFrame, output_dir: Path) -> Path:
    path = output_dir / "mae_by_aqi_category.png"
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    categories = [category for category in CATEGORY_ORDER if category != "Outside CPCB range"]
    positions = np.arange(len(categories))
    width = 0.2
    for axis, partition in zip(axes, PARTITIONS):
        subset = table.loc[table["partition"] == partition]
        for index, model in enumerate(MODEL_NAMES):
            model_values = (
                subset.loc[subset["model"] == model]
                .set_index("aqi_category")["mae"]
                .reindex(categories)
                .to_numpy(dtype="float64", na_value=np.nan)
            )
            axis.bar(
                positions + (index - 1.5) * width,
                model_values,
                width,
                label=model.replace("_", " "),
            )
        axis.set_title(partition.title())
        axis.set_xticks(positions, categories, rotation=30, ha="right")
        axis.set_xlabel("Actual next-day AQI category")
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("MAE (AQI points)")
    axes[1].legend()
    fig.suptitle("Forecast MAE by actual AQI category")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _plot_month_mae(table: pd.DataFrame, output_dir: Path) -> Path:
    path = output_dir / "mae_by_target_month.png"
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
    for axis, partition in zip(axes, PARTITIONS):
        subset = table.loc[table["partition"] == partition]
        for model in MODEL_NAMES:
            model_rows = subset.loc[subset["model"] == model].sort_values(
                "target_month"
            )
            axis.plot(
                model_rows["target_month"],
                pd.to_numeric(model_rows["mae"], errors="coerce").to_numpy(
                    dtype="float64", na_value=np.nan
                ),
                marker="o",
                label=model.replace("_", " "),
            )
        axis.set_title(partition.title())
        axis.set_xticks(range(1, 13))
        axis.set_xlabel("Target month")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("MAE (AQI points)")
    axes[1].legend()
    fig.suptitle("Forecast MAE by target month")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _plot_station_mae(table: pd.DataFrame, output_dir: Path) -> Path:
    path = output_dir / "station_mae_comparison.png"
    fig, axes = plt.subplots(2, 1, figsize=(18, 11), sharey=True)
    for axis, partition in zip(axes, PARTITIONS):
        subset = table.loc[table["partition"] == partition]
        station_order = sorted(subset["station_id"].dropna().unique())
        positions = np.arange(len(station_order))
        width = 0.2
        for index, model in enumerate(MODEL_NAMES):
            values = (
                subset.loc[subset["model"] == model]
                .set_index("station_id")["mae"]
                .reindex(station_order)
                .to_numpy(dtype="float64", na_value=np.nan)
            )
            axis.bar(
                positions + (index - 1.5) * width,
                values,
                width,
                label=model.replace("_", " "),
            )
        axis.set_title(partition.title())
        axis.set_xticks(positions, station_order, rotation=60, ha="right")
        axis.set_ylabel("MAE (AQI points)")
        axis.grid(axis="y", alpha=0.25)
    axes[1].set_xlabel("Station ID")
    axes[0].legend(ncol=4)
    fig.suptitle("Station-level MAE by model")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _plot_actual_predicted(
    normalized_frames: Mapping[str, Mapping[str, pd.DataFrame]],
    output_dir: Path,
) -> Path:
    path = output_dir / "actual_vs_predicted_aqi.png"
    fig, axes = plt.subplots(2, 4, figsize=(18, 9), sharex=True, sharey=True)
    for row_index, partition in enumerate(PARTITIONS):
        for column_index, model in enumerate(MODEL_NAMES):
            axis = axes[row_index, column_index]
            valid = _valid_rows(normalized_frames[partition][model])
            if not valid.empty:
                axis.scatter(
                    valid["actual_aqi"],
                    valid["predicted_aqi"],
                    s=5,
                    alpha=0.25,
                    rasterized=True,
                )
                low = float(
                    min(valid["actual_aqi"].min(), valid["predicted_aqi"].min())
                )
                high = float(
                    max(valid["actual_aqi"].max(), valid["predicted_aqi"].max())
                )
                axis.plot([low, high], [low, high], color="black", linestyle="--")
            axis.set_title(f"{partition.title()} — {model.replace('_', ' ')}")
            axis.set_xlabel("Actual AQI")
            axis.grid(alpha=0.2)
    axes[0, 0].set_ylabel("Predicted AQI")
    axes[1, 0].set_ylabel("Predicted AQI")
    fig.suptitle("Actual versus predicted next-day AQI")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _plot_residual_distribution(
    normalized_frames: Mapping[str, Mapping[str, pd.DataFrame]],
    output_dir: Path,
) -> Path:
    path = output_dir / "residual_distribution.png"
    fig, axes = plt.subplots(2, 4, figsize=(18, 9), sharex=True, sharey=True)
    for row_index, partition in enumerate(PARTITIONS):
        for column_index, model in enumerate(MODEL_NAMES):
            axis = axes[row_index, column_index]
            valid = _valid_rows(normalized_frames[partition][model])
            if not valid.empty:
                axis.hist(valid["prediction_error"], bins=45, color="steelblue", alpha=0.8)
                axis.axvline(0, color="black", linestyle="--", linewidth=1)
            axis.set_title(f"{partition.title()} — {model.replace('_', ' ')}")
            axis.set_xlabel("Prediction error (AQI points)")
            axis.grid(axis="y", alpha=0.2)
    axes[0, 0].set_ylabel("Observation count")
    axes[1, 0].set_ylabel("Observation count")
    fig.suptitle("Prediction error distributions (prediction − actual)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _write_csv(table: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, float_format="%.6f", na_rep="")


def _write_report(report: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
        json.dump(_safe_value(report), temporary, indent=2, allow_nan=False)
        temporary.write("\n")
    try:
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def analyze_prediction_frames(
    predictions_by_partition: Mapping[str, Mapping[str, pd.DataFrame]],
    *,
    report_path: Path = DEFAULT_REPORT,
    diagnostics_dir: Path = DEFAULT_DIAGNOSTICS,
    figures_dir: Path = DEFAULT_FIGURES,
) -> dict[str, object]:
    """Analyze saved predictions, write diagnostics, and report cohort mismatches."""
    missing_partitions = sorted(set(PARTITIONS) - set(predictions_by_partition))
    if missing_partitions:
        raise ValueError(f"Prediction inputs are missing partitions: {missing_partitions}")

    normalized_frames: dict[str, dict[str, pd.DataFrame]] = {}
    input_summaries: dict[str, dict[str, dict[str, object]]] = {}
    cohort_validation: dict[str, object] = {}
    for partition in PARTITIONS:
        model_inputs = predictions_by_partition[partition]
        missing_models = sorted(set(MODEL_NAMES) - set(model_inputs))
        if missing_models:
            raise ValueError(
                f"{partition} prediction inputs are missing models: {missing_models}"
            )
        normalized_frames[partition] = {}
        input_summaries[partition] = {}
        for model in MODEL_NAMES:
            normalized, summary = normalize_prediction_frame(
                model, partition, model_inputs[model]
            )
            normalized_frames[partition][model] = normalized
            input_summaries[partition][model] = summary
        cohort_validation[partition] = validate_identical_cohorts(
            normalized_frames[partition]
        )

    category_table = category_performance_table(normalized_frames)
    cohort_matches_all = all(
        cohort_validation[partition]["comparative_metrics_available"]
        for partition in PARTITIONS
    )
    station_table = station_performance_table(
        normalized_frames, comparative_analysis_available=cohort_matches_all
    )
    monthly_table = monthly_performance_table(normalized_frames)
    large_errors = largest_error_table(normalized_frames)
    overall = _overall_results(normalized_frames, input_summaries)
    bias = _cohort_error_findings(overall, normalized_frames)
    stations = _station_findings(station_table, cohort_validation["validation"])
    stations["test"] = _station_findings(
        station_table, cohort_validation["test"]
    )["test"]
    monthly = _monthly_findings(monthly_table)
    large_error_overlap = _large_error_overlap(large_errors)

    diagnostics_dir = Path(diagnostics_dir)
    csv_paths = {
        "aqi_category_performance": diagnostics_dir / "aqi_category_performance.csv",
        "station_performance": diagnostics_dir / "station_performance.csv",
        "monthly_performance": diagnostics_dir / "monthly_performance.csv",
        "largest_prediction_errors": diagnostics_dir / "largest_prediction_errors.csv",
    }
    _write_csv(category_table, csv_paths["aqi_category_performance"])
    _write_csv(station_table, csv_paths["station_performance"])
    _write_csv(monthly_table, csv_paths["monthly_performance"])
    _write_csv(large_errors, csv_paths["largest_prediction_errors"])

    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    figures = [
        _plot_category_mae(category_table, figures_dir),
        _plot_month_mae(monthly_table, figures_dir),
        _plot_station_mae(station_table, figures_dir),
        _plot_actual_predicted(normalized_frames, figures_dir),
        _plot_residual_distribution(normalized_frames, figures_dir),
    ]

    insufficient_categories = {
        partition: {
            model: category_table.loc[
                (category_table["partition"] == partition)
                & (category_table["model"] == model)
                & category_table["insufficient_observations"],
                "aqi_category",
            ].tolist()
            for model in MODEL_NAMES
        }
        for partition in PARTITIONS
    }
    report: dict[str, object] = {
        "analysis": "Comparative prediction error analysis",
        "partitions_analyzed": list(PARTITIONS),
        "models": list(MODEL_NAMES),
        "prediction_error_convention": "predicted_aqi - actual_aqi",
        "positive_error_interpretation": "overprediction",
        "negative_error_interpretation": "underprediction",
        "cohort_validation": cohort_validation,
        "comparative_metrics_available": cohort_matches_all,
        "input_row_summaries": input_summaries,
        "overall_performance": overall,
        "aqi_category_analysis": {
            "breakpoints": [
                {"category": category, "range": label}
                for category, label in zip(
                    CATEGORY_ORDER,
                    [
                        "0–50",
                        "51–100",
                        "101–200",
                        "201–300",
                        "301–400",
                        "401–500",
                        "outside 0–500",
                    ],
                )
            ],
            "grouping": "Actual next-day AQI category; not predicted category.",
            "insufficient_observation_threshold": MIN_CATEGORY_OBSERVATIONS,
            "insufficient_categories_by_partition_and_model": insufficient_categories,
            "high_pollution_categories": ["Poor", "Very Poor", "Severe"],
        },
        "prediction_bias": bias,
        "station_analysis": stations,
        "monthly_analysis": monthly,
        "large_error_analysis": large_error_overlap,
        "csv_outputs": {name: str(path) for name, path in csv_paths.items()},
        "figure_outputs": [str(path) for path in figures],
        "limitations": [
            "Station rank disagreement is descriptive; no statistical significance test or causal interpretation is made.",
            "Categories with fewer than 30 observations are flagged as insufficient for stable category-level interpretation.",
            "Metrics exclude invalid rows only when explicitly counted in input_row_summaries; mismatched cohorts disable cross-model comparisons rather than dropping observations.",
            "The 2026 forward partition is not loaded or analyzed.",
        ],
    }
    _write_report(report, Path(report_path))
    if not cohort_matches_all:
        LOGGER.warning(
            "Prediction cohorts differ. Per-model diagnostics were written; "
            "cross-model comparative metrics are marked unavailable."
        )
    return report


def run_error_analysis(
    *,
    prediction_paths: Mapping[str, Mapping[str, Path]] = PREDICTION_PATHS,
    report_path: Path = DEFAULT_REPORT,
    diagnostics_dir: Path = DEFAULT_DIAGNOSTICS,
    figures_dir: Path = DEFAULT_FIGURES,
) -> dict[str, object]:
    """Load existing validation/test prediction files and generate diagnostics."""
    predictions: dict[str, dict[str, pd.DataFrame]] = {
        partition: {} for partition in PARTITIONS
    }
    for model in MODEL_NAMES:
        for partition in PARTITIONS:
            path = Path(prediction_paths[model][partition])
            if not path.is_file():
                raise FileNotFoundError(f"{model} {partition} predictions not found: {path}")
            predictions[partition][model] = pd.read_parquet(path, engine="pyarrow")
    return analyze_prediction_frames(
        predictions,
        report_path=report_path,
        diagnostics_dir=diagnostics_dir,
        figures_dir=figures_dir,
    )


def main() -> None:
    """Run comparative error analysis on the saved validation and test predictions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--diagnostics-dir", type=Path, default=DEFAULT_DIAGNOSTICS)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run_error_analysis(
        report_path=args.report,
        diagnostics_dir=args.diagnostics_dir,
        figures_dir=args.figures_dir,
    )


if __name__ == "__main__":
    main()
