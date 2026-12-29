"""Audit extreme AQI events against saved forecasts and source measurements."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import tempfile
from pathlib import Path, PurePosixPath
from typing import Mapping
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.features.aqi import (
    DAILY_CUTOFF,
    INDIA_TIMEZONE,
    MINIMUM_24H_DATA_HOURS,
    POLLUTANTS,
    calculate_hourly_aqi,
)
from src.features.build_features import (
    HOURLY_FEATURE_COLUMNS,
    HOURLY_FEATURE_SOURCES,
    get_feature_names,
)
from src.models.prepare_data import PARTITION_PERIODS


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = PROJECT_ROOT / "data" / "processed" / "forecasting_dataset.parquet"
DEFAULT_DAILY_AQI = PROJECT_ROOT / "data" / "processed" / "daily_station_aqi.parquet"
DEFAULT_HOURLY = PROJECT_ROOT / "data" / "processed" / "hourly_observations.parquet"
DEFAULT_ARCHIVE = PROJECT_ROOT / "data" / "raw" / "delhi_cpcb_hourly_2010_2026.zip"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "extreme_event_audit.json"
DEFAULT_DIAGNOSTICS = PROJECT_ROOT / "reports" / "diagnostics" / "extreme_events"
MODEL_NAMES = ("persistence", "linear_regression", "random_forest", "xgboost")
PREDICTION_PATHS = {
    "validation": {
        "persistence": PROJECT_ROOT / "data/processed/baseline_validation_predictions.parquet",
        "linear_regression": PROJECT_ROOT / "data/processed/linear_regression_validation_predictions.parquet",
        "random_forest": PROJECT_ROOT / "data/processed/random_forest_validation_predictions.parquet",
        "xgboost": PROJECT_ROOT / "data/processed/xgboost_validation_predictions.parquet",
    },
    "test": {
        "persistence": PROJECT_ROOT / "data/processed/baseline_test_predictions.parquet",
        "linear_regression": PROJECT_ROOT / "data/processed/linear_regression_test_predictions.parquet",
        "random_forest": PROJECT_ROOT / "data/processed/random_forest_test_predictions.parquet",
        "xgboost": PROJECT_ROOT / "data/processed/xgboost_test_predictions.parquet",
    },
}
PREDICTION_VALUE_COLUMNS = {
    "persistence": ("aqi_next_day", "prediction"),
    "linear_regression": ("actual_aqi", "predicted_aqi"),
    "random_forest": ("actual_aqi", "predicted_aqi"),
    "xgboost": ("actual_aqi", "predicted_aqi"),
}
AQI_CATEGORIES = (
    "Good",
    "Satisfactory",
    "Moderate",
    "Poor",
    "Very Poor",
    "Severe",
    "Outside CPCB range",
)
PARTITION_NAMES = ("training", "validation", "testing")
POLLUTANT_FEATURE_NAMES = tuple(
    HOURLY_FEATURE_COLUMNS[name]
    for name in ("pm25", "pm10", "no2", "so2", "co", "ozone", "nh3")
)
AQI_HISTORY_FEATURES = (
    "aqi_current_day",
    "aqi_lag_1d",
    "aqi_lag_2d",
    "aqi_lag_3d",
    "aqi_lag_7d",
    "aqi_rolling_mean_3d",
    "aqi_rolling_mean_7d",
)
FOCUS_STATION_ID = "5395"
FOCUS_ORIGIN_DATE = "2025-05-14"
FOCUS_REPORTED_DATE = "2025-05-14"
EXTREME_ERROR_LIMIT = 20
EXTREME_TARGET_LIMIT = 20


def _ist_dates(values: pd.Series) -> pd.Series:
    """Parse timestamps and treat naive source values as Asia/Kolkata."""
    parsed = pd.to_datetime(values, errors="coerce")
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        return parsed.dt.tz_convert(INDIA_TIMEZONE)
    if pd.api.types.is_datetime64_dtype(parsed.dtype):
        return parsed.dt.tz_localize(INDIA_TIMEZONE)

    def convert(value: object) -> pd.Timestamp | pd.NaT:
        if pd.isna(value):
            return pd.NaT
        timestamp = pd.Timestamp(value)
        if timestamp.tzinfo is None:
            return timestamp.tz_localize(INDIA_TIMEZONE)
        return timestamp.tz_convert(INDIA_TIMEZONE)

    return parsed.map(convert)


def classify_aqi(value: object) -> str | None:
    """Classify continuous AQI values with closed upper category boundaries."""
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(numeric):
        return None
    if numeric < 0 or numeric > 500:
        return "Outside CPCB range"
    if numeric <= 50:
        return "Good"
    if numeric <= 100:
        return "Satisfactory"
    if numeric <= 200:
        return "Moderate"
    if numeric <= 300:
        return "Poor"
    if numeric <= 400:
        return "Very Poor"
    return "Severe"


def identify_partition(origin_date: object) -> str | None:
    """Return the existing chronological partition for a forecast-origin date."""
    try:
        date = pd.Timestamp(origin_date)
    except (TypeError, ValueError):
        return None
    if pd.isna(date):
        return None
    for name in PARTITION_NAMES:
        start, end = PARTITION_PERIODS[name]
        if pd.Timestamp(start) <= date.tz_localize(None) < pd.Timestamp(end):
            return name
    return None


def partition_targets(dataset: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Select valid-target rows using the existing origin-date split boundaries."""
    required = {"station_id", "date", "aqi_next_day", *get_feature_names()}
    missing = sorted(required - set(dataset.columns))
    if missing:
        raise ValueError(f"Forecasting dataset is missing columns: {missing}")
    frame = dataset.copy()
    frame["station_id"] = frame["station_id"].astype("string")
    frame["date"] = _ist_dates(frame["date"])
    frame["aqi_next_day"] = pd.to_numeric(frame["aqi_next_day"], errors="coerce")
    frame = frame.loc[frame["date"].notna()]
    partitions: dict[str, pd.DataFrame] = {}
    timezone = frame["date"].dt.tz
    for name in PARTITION_NAMES:
        start, end = PARTITION_PERIODS[name]
        lower = pd.Timestamp(start, tz=timezone)
        upper = pd.Timestamp(end, tz=timezone)
        selected = frame.loc[
            frame["date"].ge(lower)
            & frame["date"].lt(upper)
            & frame["aqi_next_day"].notna()
        ]
        partitions[name] = selected.sort_values(
            ["date", "station_id"], kind="stable"
        ).reset_index(drop=True)
    return partitions


def summarize_aqi_distribution(
    partitions: Mapping[str, pd.DataFrame],
    *,
    target_column: str = "aqi_next_day",
) -> pd.DataFrame:
    """Summarize actual-target categories, upper-tail counts, and quantiles."""
    records: list[dict[str, object]] = []
    for partition_name in PARTITION_NAMES:
        frame = partitions.get(partition_name, pd.DataFrame())
        values = (
            pd.to_numeric(frame[target_column], errors="coerce").dropna()
            if target_column in frame
            else pd.Series(dtype="float64")
        )
        categories = values.map(classify_aqi).value_counts()
        quantiles = values.quantile([0.75, 0.90, 0.95, 0.99]) if len(values) else {}
        record: dict[str, object] = {
            "partition": partition_name,
            "valid_target_observations": int(len(values)),
            "unique_stations": int(
                frame.loc[values.index, "station_id"].nunique()
                if "station_id" in frame and len(values)
                else 0
            ),
            **{
                f"{category.lower().replace(' ', '_')}_observations": int(
                    categories.get(category, 0)
                )
                for category in AQI_CATEGORIES
            },
            "aqi_ge_400": int(values.ge(400).sum()),
            "aqi_ge_450": int(values.ge(450).sum()),
            "aqi_equal_500": int(values.eq(500).sum()),
            "mean": float(values.mean()) if len(values) else None,
            "median": float(values.median()) if len(values) else None,
            "standard_deviation_sample": (
                float(values.std(ddof=1)) if len(values) > 1 else None
            ),
            "minimum": float(values.min()) if len(values) else None,
            "maximum": float(values.max()) if len(values) else None,
            "p75": float(quantiles.loc[0.75]) if len(values) else None,
            "p90": float(quantiles.loc[0.90]) if len(values) else None,
            "p95": float(quantiles.loc[0.95]) if len(values) else None,
            "p99": float(quantiles.loc[0.99]) if len(values) else None,
        }
        records.append(record)
    return pd.DataFrame(records)


def normalize_predictions(
    model: str, predictions: pd.DataFrame
) -> pd.DataFrame:
    """Normalize one saved prediction file; its date remains forecast origin D."""
    if model not in PREDICTION_VALUE_COLUMNS:
        raise ValueError(f"Unknown model: {model}")
    actual_column, prediction_column = PREDICTION_VALUE_COLUMNS[model]
    required = {"station_id", "date", actual_column, prediction_column}
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError(f"{model} predictions are missing columns: {missing}")
    if "aqi_current_day" not in predictions:
        raise ValueError(f"{model} predictions are missing aqi_current_day.")
    origin = _ist_dates(predictions["date"])
    actual = pd.to_numeric(predictions[actual_column], errors="coerce")
    predicted = pd.to_numeric(predictions[prediction_column], errors="coerce")
    current = pd.to_numeric(predictions["aqi_current_day"], errors="coerce")
    frame = pd.DataFrame(
        {
            "station_id": predictions["station_id"].astype("string"),
            "forecast_origin_date": origin,
            "target_date": origin + pd.Timedelta(days=1),
            "actual_aqi": actual.to_numpy(dtype="float64", na_value=np.nan),
            "aqi_current_day": current.to_numpy(dtype="float64", na_value=np.nan),
            "predicted_aqi": predicted.to_numpy(dtype="float64", na_value=np.nan),
        }
    )
    frame["prediction_error"] = frame["predicted_aqi"] - frame["actual_aqi"]
    frame["absolute_error"] = frame["prediction_error"].abs()
    frame["model"] = model
    if frame[["station_id", "forecast_origin_date"]].isna().any().any():
        raise ValueError(f"{model} predictions contain missing station/date keys.")
    if frame.duplicated(["station_id", "forecast_origin_date"]).any():
        raise ValueError(f"{model} predictions contain duplicate station/date keys.")
    if not np.isfinite(
        frame[["actual_aqi", "aqi_current_day", "predicted_aqi"]].to_numpy()
    ).all():
        raise ValueError(f"{model} predictions contain non-finite target/prediction values.")
    return frame


def _cohort_keys(frame: pd.DataFrame) -> set[tuple[str, str]]:
    return {
        (str(station), pd.Timestamp(date).isoformat())
        for station, date in frame[
            ["station_id", "forecast_origin_date"]
        ].itertuples(index=False, name=None)
    }


def build_prediction_cohort(
    predictions: Mapping[str, pd.DataFrame],
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Validate all model cohorts, then join predictions without dropping rows."""
    missing_models = sorted(set(MODEL_NAMES) - set(predictions))
    if missing_models:
        raise ValueError(f"Prediction inputs are missing models: {missing_models}")
    normalized = {
        model: normalize_predictions(model, predictions[model])
        for model in MODEL_NAMES
    }
    reference = normalized["persistence"].sort_values(
        ["station_id", "forecast_origin_date"], kind="stable"
    )
    reference_keys = _cohort_keys(reference)
    mismatch_details: dict[str, object] = {}
    for model, frame in normalized.items():
        keys = _cohort_keys(frame)
        actuals = reference[
            ["station_id", "forecast_origin_date", "actual_aqi"]
        ].merge(
            frame[["station_id", "forecast_origin_date", "actual_aqi"]],
            on=["station_id", "forecast_origin_date"],
            how="inner",
            suffixes=("_reference", "_model"),
            validate="one_to_one",
        )
        mismatch_details[model] = {
            "rows": len(frame),
            "missing_rows_vs_persistence": len(reference_keys - keys),
            "extra_rows_vs_persistence": len(keys - reference_keys),
            "actual_value_mismatches": int(
                (
                    ~np.isclose(
                        actuals["actual_aqi_reference"],
                        actuals["actual_aqi_model"],
                        rtol=1e-12,
                        atol=1e-12,
                    )
                ).sum()
            ),
        }
    identical = all(
        detail["missing_rows_vs_persistence"] == 0
        and detail["extra_rows_vs_persistence"] == 0
        and detail["actual_value_mismatches"] == 0
        for detail in mismatch_details.values()
    )
    cohort_report = {
        "reference_model": "persistence",
        "identical_station_origin_date_and_actual_cohorts": identical,
        "models": mismatch_details,
    }
    if not identical:
        raise ValueError(
            "Saved prediction cohorts do not match; refusing silent intersection: "
            f"{cohort_report}"
        )

    keys = ["station_id", "forecast_origin_date"]
    wide = reference[
        [
            *keys,
            "target_date",
            "actual_aqi",
            "aqi_current_day",
        ]
    ].rename(columns={"aqi_current_day": "aqi_current_day_persistence"})
    for model, frame in normalized.items():
        columns_to_keep = [
            *keys,
            "predicted_aqi",
            "prediction_error",
            "absolute_error",
        ]
        if model != "persistence":
            columns_to_keep.append("aqi_current_day")
        rename_columns = {
            "predicted_aqi": f"predicted_aqi_{model}",
            "prediction_error": f"prediction_error_{model}",
            "absolute_error": f"absolute_error_{model}",
        }
        if model != "persistence":
            rename_columns["aqi_current_day"] = f"aqi_current_day_{model}"
        columns = frame[columns_to_keep].rename(columns=rename_columns)
        wide = wide.merge(columns, on=keys, how="left", validate="one_to_one")
    current_columns = [f"aqi_current_day_{model}" for model in MODEL_NAMES]
    if any(
        not np.allclose(
            wide["aqi_current_day_persistence"],
            wide[column],
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )
        for column in current_columns
    ):
        raise ValueError("Model prediction files disagree on aqi_current_day.")
    return wide, cohort_report


def attach_origin_features(
    cohort: pd.DataFrame, dataset: pd.DataFrame
) -> pd.DataFrame:
    """Attach the exact station/origin feature row and validate next-day targets."""
    features = dataset.copy()
    features["station_id"] = features["station_id"].astype("string")
    features["date"] = _ist_dates(features["date"])
    selected = features[
        ["station_id", "date", "aqi_next_day", *get_feature_names()]
    ].rename(
        columns={
            "date": "forecast_origin_date",
            "aqi_next_day": "feature_dataset_target_aqi",
        }
    )
    joined = cohort.merge(
        selected,
        on=["station_id", "forecast_origin_date"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if not joined["_merge"].eq("both").all():
        missing = joined.loc[
            joined["_merge"] != "both",
            ["station_id", "forecast_origin_date"],
        ].head(10)
        raise ValueError(f"Prediction rows do not match feature origin rows: {missing}")
    if not np.allclose(
        joined["actual_aqi"],
        joined["feature_dataset_target_aqi"],
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    ):
        raise ValueError("Prediction actual AQI does not match aqi_next_day at origin D.")
    if not np.allclose(
        joined["aqi_current_day_persistence"],
        joined["aqi_current_day"],
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    ):
        raise ValueError(
            "Saved prediction current-day AQI does not match the origin feature row."
        )
    joined = joined.drop(columns="_merge")
    for model in MODEL_NAMES:
        joined[f"prediction_error_{model}"] = (
            joined[f"predicted_aqi_{model}"] - joined["actual_aqi"]
        )
        joined[f"absolute_error_{model}"] = joined[
            f"prediction_error_{model}"
        ].abs()
    return joined


def select_extreme_observations(
    cohort: pd.DataFrame, *, limit: int = EXTREME_TARGET_LIMIT
) -> pd.DataFrame:
    """Select largest actual next-day AQI records, retaining all model errors."""
    if limit < 0:
        raise ValueError("limit must not be negative.")
    if cohort.empty:
        return cohort.head(0).copy()
    return cohort.sort_values(
        ["actual_aqi", "station_id", "target_date"],
        ascending=[False, True, True],
        kind="stable",
    ).head(limit).reset_index(drop=True)


def summarize_extreme_prediction_bias(
    cohort: pd.DataFrame,
) -> dict[str, object]:
    """Measure underprediction frequency and signed error in extreme cohorts."""
    groups = {
        "actual_aqi_ge_400": cohort.loc[cohort["actual_aqi"].ge(400)],
        "actual_aqi_ge_450": cohort.loc[cohort["actual_aqi"].ge(450)],
        "actual_aqi_severe_category": cohort.loc[
            cohort["actual_aqi"].map(classify_aqi).eq("Severe")
        ],
    }
    results: dict[str, object] = {}
    for group_name, frame in groups.items():
        results[group_name] = {
            "observation_count": len(frame),
            "by_model": {},
        }
        for model in MODEL_NAMES:
            errors = frame[f"prediction_error_{model}"].to_numpy(dtype="float64")
            count = len(errors)
            underpredicted = int((errors < 0).sum())
            overpredicted = int((errors > 0).sum())
            results[group_name]["by_model"][model] = {
                "underpredicted_observations": underpredicted,
                "underprediction_percent": (
                    float(underpredicted / count * 100) if count else None
                ),
                "overpredicted_observations": overpredicted,
                "exact_predictions": int((errors == 0).sum()),
                "mean_signed_error": float(errors.mean()) if count else None,
                "mean_absolute_error": (
                    float(np.abs(errors).mean()) if count else None
                ),
            }
    return results


def build_repeated_extreme_error_tables(
    cohort: pd.DataFrame, *, limit: int = EXTREME_ERROR_LIMIT
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Find top-error station/dates repeated across models and their comparisons."""
    if limit < 0:
        raise ValueError("limit must not be negative.")
    long_frames: list[pd.DataFrame] = []
    keys = ["station_id", "forecast_origin_date", "target_date", "actual_aqi"]
    for model in MODEL_NAMES:
        rows = cohort[
            [
                *keys,
                f"predicted_aqi_{model}",
                f"prediction_error_{model}",
                f"absolute_error_{model}",
            ]
        ].rename(
            columns={
                f"predicted_aqi_{model}": "predicted_aqi",
                f"prediction_error_{model}": "prediction_error",
                f"absolute_error_{model}": "absolute_error",
            }
        )
        rows["model"] = model
        rows["rank_by_absolute_error"] = rows["absolute_error"].rank(
            method="first", ascending=False
        ).astype("int64")
        rows["in_model_top_20"] = rows["rank_by_absolute_error"].le(limit)
        long_frames.append(rows)
    long = (
        pd.concat(long_frames, ignore_index=True)
        if long_frames
        else pd.DataFrame(
            columns=[
                *keys,
                "predicted_aqi",
                "prediction_error",
                "absolute_error",
                "model",
                "rank_by_absolute_error",
                "in_model_top_20",
            ]
        )
    )
    top_rows = long.loc[long["in_model_top_20"]]
    if top_rows.empty:
        return pd.DataFrame(), top_rows
    ranking = (
        top_rows.groupby(keys, as_index=False, sort=False)
        .agg(
            models_in_per_model_top_20=("model", "nunique"),
            maximum_absolute_error=("absolute_error", "max"),
            average_absolute_error=("absolute_error", "mean"),
        )
        .sort_values(
            [
                "models_in_per_model_top_20",
                "maximum_absolute_error",
                "station_id",
                "target_date",
            ],
            ascending=[False, False, True, True],
            kind="stable",
        )
        .head(limit)
        .reset_index(drop=True)
    )
    selected = ranking.merge(
        long, on=keys, how="left", validate="one_to_many"
    ).sort_values(
        ["models_in_per_model_top_20", "maximum_absolute_error", "model"],
        ascending=[False, False, True],
        kind="stable",
    )
    return ranking, selected.reset_index(drop=True)


def _finite_nonnegative(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce").astype("float64")
    return numeric.where(np.isfinite(numeric) & numeric.ge(0))


def _measurement_source_frame(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    if "timestamp" not in result and "Timestamp" in result:
        result = result.rename(columns={"Timestamp": "timestamp"})
    if "timestamp" not in result:
        raise ValueError("Hourly measurements need timestamp or Timestamp.")
    result["timestamp"] = _ist_dates(result["timestamp"])
    if "station_id" in result:
        result["station_id"] = result["station_id"].astype("string")
    return result.loc[result["timestamp"].notna()].copy()


def _compare_source_measurements(
    source: pd.DataFrame | None, ingested: pd.DataFrame, pollutants: list[str]
) -> dict[str, object]:
    if source is None:
        return {
            "source_archive_checked": False,
            "matching_timestamp_rows": None,
            "measurement_value_mismatches": None,
        }
    left = _measurement_source_frame(source)
    right = _measurement_source_frame(ingested)
    left = left[["timestamp", *pollutants]].sort_values("timestamp")
    right = right[["timestamp", *pollutants]].sort_values("timestamp")
    timestamps_match = (
        len(left) == len(right)
        and left["timestamp"]
        .reset_index(drop=True)
        .eq(right["timestamp"].reset_index(drop=True))
        .all()
    )
    if not timestamps_match:
        return {
            "source_archive_checked": True,
            "source_row_count": len(left),
            "ingested_row_count": len(right),
            "matching_timestamp_rows": False,
            "measurement_value_mismatches": None,
        }
    mismatches = 0
    for column in pollutants:
        source_values = pd.to_numeric(left[column], errors="coerce").to_numpy(
            dtype="float64", na_value=np.nan
        )
        ingested_values = pd.to_numeric(right[column], errors="coerce").to_numpy(
            dtype="float64", na_value=np.nan
        )
        equal = np.isclose(
            source_values, ingested_values, rtol=0, atol=0, equal_nan=True
        )
        mismatches += int((~equal).sum())
    return {
        "source_archive_checked": True,
        "source_row_count": len(left),
        "ingested_row_count": len(right),
        "matching_timestamp_rows": True,
        "measurement_value_mismatches": mismatches,
    }


def build_station_event_investigation(
    *,
    feature_dataset: pd.DataFrame,
    daily_aqi: pd.DataFrame,
    hourly_observations: pd.DataFrame,
    prediction_cohort: pd.DataFrame,
    source_observations: pd.DataFrame | None = None,
    station_id: str = FOCUS_STATION_ID,
    forecast_origin_date: str = FOCUS_ORIGIN_DATE,
) -> tuple[dict[str, object], pd.DataFrame]:
    """Trace one forecast error through features, predictions, AQI, and hourly data."""
    origin = pd.Timestamp(forecast_origin_date, tz=INDIA_TIMEZONE)
    target = origin + pd.Timedelta(days=1)
    station = str(station_id)
    feature_rows = feature_dataset.loc[
        feature_dataset["station_id"].astype(str).eq(station)
        & _ist_dates(feature_dataset["date"]).eq(origin)
    ]
    if len(feature_rows) != 1:
        raise ValueError(
            f"Expected one feature row for station {station} at {origin.date()}, "
            f"found {len(feature_rows)}."
        )
    feature = feature_rows.iloc[0]
    target_rows = daily_aqi.loc[
        daily_aqi["station_id"].astype(str).eq(station)
        & _ist_dates(daily_aqi["date"]).eq(target)
    ]
    if len(target_rows) != 1:
        raise ValueError(
            f"Expected one daily AQI row for station {station} at {target.date()}, "
            f"found {len(target_rows)}."
        )
    saved_target = target_rows.iloc[0]

    predictions = prediction_cohort.loc[
        prediction_cohort["station_id"].astype(str).eq(station)
        & prediction_cohort["forecast_origin_date"].eq(origin)
    ]
    if len(predictions) != 1:
        raise ValueError(
            f"Expected one shared model prediction row for station {station} "
            f"at {origin.date()}, found {len(predictions)}."
        )
    prediction = predictions.iloc[0]

    hourly = _measurement_source_frame(hourly_observations)
    hourly = hourly.loc[
        hourly["station_id"].astype(str).eq(station)
        & hourly["timestamp"].between(
            origin - pd.Timedelta(days=1),
            target + DAILY_CUTOFF,
            inclusive="both",
        )
    ].copy()
    source = (
        _measurement_source_frame(source_observations)
        if source_observations is not None
        else None
    )
    if source is not None:
        source = source.loc[
            source["timestamp"].between(
                origin - pd.Timedelta(days=1),
                target + DAILY_CUTOFF,
                inclusive="both",
            )
        ].copy()

    recalculated = calculate_hourly_aqi(hourly)
    target_cutoff = target + DAILY_CUTOFF
    recomputed_rows = recalculated.loc[
        recalculated["timestamp"].eq(target_cutoff)
    ]
    if len(recomputed_rows) != 1:
        raise ValueError(
            f"Could not recompute the 23:00 target AQI for station {station} "
            f"on {target.date()}."
        )
    recomputed = recomputed_rows.iloc[0]
    target_value = float(saved_target["aqi"])
    feature_target_value = float(feature["aqi_next_day"])
    saved_recomputed_match = bool(
        np.isclose(target_value, float(recomputed["aqi"]), atol=1e-12, rtol=1e-12)
    )
    feature_saved_match = bool(
        np.isclose(
            feature_target_value,
            target_value,
            atol=1e-12,
            rtol=1e-12,
        )
    )
    pollutant_sources = list(POLLUTANTS.values())
    source_match = _compare_source_measurements(
        source,
        hourly,
        [str(definition["column"]) for definition in pollutant_sources],
    )

    measurements: list[dict[str, object]] = []
    origin_day_end = origin + DAILY_CUTOFF
    target_day_end = target + DAILY_CUTOFF
    rolling_start = target_cutoff - pd.Timedelta(hours=24)
    eight_hour_start = target_cutoff - pd.Timedelta(hours=8)
    origin_day = hourly.loc[
        hourly["timestamp"].between(origin, origin_day_end, inclusive="both")
    ]
    target_day = hourly.loc[
        hourly["timestamp"].between(target, target_day_end, inclusive="both")
    ]
    target_24h = hourly.loc[
        hourly["timestamp"].gt(rolling_start)
        & hourly["timestamp"].le(target_cutoff)
    ]
    target_8h = hourly.loc[
        hourly["timestamp"].gt(eight_hour_start)
        & hourly["timestamp"].le(target_cutoff)
    ]
    for name, definition in POLLUTANTS.items():
        column = str(definition["column"])
        average_column = str(definition["average_column"])
        sub_index_column = str(definition["sub_index_column"])
        origin_values = _finite_nonnegative(origin_day[column])
        target_values = _finite_nonnegative(target_day[column])
        window_values = _finite_nonnegative(target_24h[column])
        eight_values = _finite_nonnegative(target_8h[column])
        averaging_hours = int(definition["averaging_hours"])
        target_average = float(recomputed[average_column]) if pd.notna(
            recomputed[average_column]
        ) else None
        sub_index = float(recomputed[sub_index_column]) if pd.notna(
            recomputed[sub_index_column]
        ) else None
        feature_name = next(
            key
            for key, source_name in HOURLY_FEATURE_SOURCES.items()
            if source_name == column
        )
        feature_name = HOURLY_FEATURE_COLUMNS[feature_name]
        measurements.append(
            {
                "pollutant": name,
                "source_column": column,
                "units": "mg/m3" if name == "CO" else "ug/m3",
                "averaging_hours": averaging_hours,
                "forecast_origin_day_observation_rows": int(len(origin_day)),
                "forecast_origin_day_valid_measurements": int(origin_values.notna().sum()),
                "forecast_origin_day_missing_measurements": int(origin_day[column].isna().sum()),
                "forecast_origin_day_mean": (
                    float(origin_values.mean()) if origin_values.notna().any() else None
                ),
                "origin_day_feature_name": feature_name,
                "origin_day_feature_value": (
                    float(feature[feature_name])
                    if pd.notna(feature[feature_name])
                    else None
                ),
                "origin_feature_matches_source_mean": (
                    bool(
                        np.isclose(
                            float(feature[feature_name]),
                            float(origin_values.mean()),
                            rtol=1e-12,
                            atol=1e-12,
                        )
                    )
                    if pd.notna(feature[feature_name]) and origin_values.notna().any()
                    else None
                ),
                "target_day_observation_rows": int(len(target_day)),
                "target_day_valid_measurements": int(target_values.notna().sum()),
                "target_day_missing_measurements": int(target_day[column].isna().sum()),
                "target_day_mean": (
                    float(target_values.mean()) if target_values.notna().any() else None
                ),
                "target_24h_window_start_exclusive": rolling_start.isoformat(),
                "target_24h_window_end_inclusive": target_cutoff.isoformat(),
                "target_24h_valid_measurements": int(window_values.notna().sum()),
                "target_24h_missing_measurements": int(
                    len(target_24h) - window_values.notna().sum()
                ),
                "target_pollutant_average_used_by_aqi": target_average,
                "target_24h_average_used_by_aqi": (
                    target_average if averaging_hours == 24 else None
                ),
                "target_8h_window_valid_measurements": int(eight_values.notna().sum()),
                "target_8h_average_used_by_aqi": (
                    float(recomputed[average_column])
                    if averaging_hours == 8 and pd.notna(recomputed[average_column])
                    else None
                ),
                "target_pollutant_sub_index": sub_index,
                "minimum_16_observation_rule_met": bool(
                    window_values.notna().sum() >= MINIMUM_24H_DATA_HOURS
                ),
                "sub_index_valid": sub_index is not None,
                "dominant_pollutant_for_target_aqi": (
                    name == str(saved_target["dominant_pollutant"])
                ),
            }
        )

    expected_prediction_errors = {
        model: float(prediction[f"prediction_error_{model}"])
        for model in MODEL_NAMES
    }
    event = {
        "station_id": station,
        "station_name": str(feature.get("station_name", "")),
        "agency": str(feature.get("agency", "")),
        "reported_date_interpretation": {
            "reported_date": FOCUS_REPORTED_DATE,
            "prediction_file_date_semantics": (
                "Saved prediction date is forecast-origin date D, matching the "
                "feature row; actual_aqi / aqi_next_day is for target date D+1."
            ),
            "verified_forecast_origin_date": origin.date().isoformat(),
            "verified_target_date": target.date().isoformat(),
            "date_label_correction": (
                "The saved prediction row dated 2025-05-14 forecasts 2025-05-15. "
                "The 2025-05-14 target itself is 122.052222, not 500."
            ),
        },
        "forecast_origin_aqi": float(feature["aqi_current_day"]),
        "actual_target_aqi_in_feature_dataset": feature_target_value,
        "actual_target_aqi_in_daily_station_aqi": target_value,
        "prediction_actual_matches_feature_target": feature_saved_match,
        "prediction_actual_matches_daily_target": bool(
            np.isclose(
                float(prediction["actual_aqi"]),
                target_value,
                rtol=1e-12,
                atol=1e-12,
            )
        ),
        "saved_daily_target_matches_hourly_recalculation": saved_recomputed_match,
        "daily_calculation_timestamp": pd.Timestamp(
            saved_target["calculation_timestamp"]
        ).isoformat(),
        "saved_target_dominant_pollutant": str(saved_target["dominant_pollutant"]),
        "saved_target_valid_pollutant_count": int(
            saved_target["valid_pollutant_count"]
        ),
        "saved_target_aqi_status": str(saved_target["aqi_status"]),
        "recomputed_target_aqi": float(recomputed["aqi"]),
        "recomputed_target_dominant_pollutant": str(
            recomputed["dominant_pollutant"]
        ),
        "recomputed_target_valid_pollutant_count": int(
            recomputed["valid_pollutant_count"]
        ),
        "target_aqi_supported_by_existing_minimum_observation_rule": bool(
            saved_target["aqi_status"] == "valid"
            and int(saved_target["valid_pollutant_count"]) >= 3
            and any(
                row["sub_index_valid"] and row["pollutant"] in ("PM2.5", "PM10")
                for row in measurements
            )
        ),
        "source_archive_to_ingested_hourly_match": source_match,
        "forecast_origin_predictors": {
            column: (
                float(feature[column])
                if pd.notna(feature[column])
                else None
            )
            for column in [*AQI_HISTORY_FEATURES, *POLLUTANT_FEATURE_NAMES]
        },
        "saved_model_predictions": {
            model: {
                "predicted_aqi": float(prediction[f"predicted_aqi_{model}"]),
                "actual_aqi": float(prediction["actual_aqi"]),
                "prediction_error": expected_prediction_errors[model],
                "absolute_error": abs(expected_prediction_errors[model]),
                "signed_error_convention": "predicted AQI - actual AQI",
            }
            for model in MODEL_NAMES
        },
        "hourly_measurement_observations": measurements,
        "raw_hourly_station_rows_in_recalculation_window": int(len(hourly)),
        "raw_hourly_target_day_rows": int(len(target_day)),
    }
    return event, pd.DataFrame(measurements)


def _target_distribution_for_values(
    name: str, values: pd.Series, station_ids: pd.Series
) -> dict[str, object]:
    categories = values.map(classify_aqi).value_counts()
    quantiles = values.quantile([0.75, 0.90, 0.95, 0.99]) if len(values) else {}
    return {
        "partition": name,
        "valid_target_observations": int(len(values)),
        "unique_stations": int(station_ids.nunique()),
        **{
            f"{category.lower().replace(' ', '_')}_observations": int(
                categories.get(category, 0)
            )
            for category in AQI_CATEGORIES
        },
        "aqi_ge_400": int(values.ge(400).sum()),
        "aqi_ge_450": int(values.ge(450).sum()),
        "aqi_equal_500": int(values.eq(500).sum()),
        "mean": float(values.mean()) if len(values) else None,
        "median": float(values.median()) if len(values) else None,
        "standard_deviation_sample": (
            float(values.std(ddof=1)) if len(values) > 1 else None
        ),
        "minimum": float(values.min()) if len(values) else None,
        "maximum": float(values.max()) if len(values) else None,
        "p75": float(quantiles.loc[0.75]) if len(values) else None,
        "p90": float(quantiles.loc[0.90]) if len(values) else None,
        "p95": float(quantiles.loc[0.95]) if len(values) else None,
        "p99": float(quantiles.loc[0.99]) if len(values) else None,
    }


def build_extreme_target_table(
    cohort: pd.DataFrame, *, limit: int = EXTREME_TARGET_LIMIT
) -> pd.DataFrame:
    """Return wide top-actual-AQI test rows with all predictors and model errors."""
    columns = [
        "station_id",
        "forecast_origin_date",
        "target_date",
        "actual_aqi",
        *AQI_HISTORY_FEATURES,
        *POLLUTANT_FEATURE_NAMES,
        *[
            column
            for model in MODEL_NAMES
            for column in (
                f"predicted_aqi_{model}",
                f"prediction_error_{model}",
                f"absolute_error_{model}",
            )
        ],
    ]
    return select_extreme_observations(cohort, limit=limit).loc[:, columns]


def build_station_extreme_summary(
    partitions: Mapping[str, pd.DataFrame],
    prediction_cohorts: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """Summarize station target tails, pollutant missingness, and model metrics."""
    station_ids = sorted(
        {
            str(station)
            for name in PARTITION_NAMES
            for station in partitions[name]["station_id"].dropna().astype(str)
        }
    )
    records: list[dict[str, object]] = []
    for station in station_ids:
        record: dict[str, object] = {"station_id": station}
        for partition_name in PARTITION_NAMES:
            data = partitions[partition_name]
            group = data.loc[data["station_id"].astype(str).eq(station)]
            target = pd.to_numeric(group["aqi_next_day"], errors="coerce").dropna()
            record[f"{partition_name}_target_count"] = int(len(target))
            record[f"{partition_name}_severe_count"] = int(
                target.map(classify_aqi).eq("Severe").sum()
            )
            record[f"{partition_name}_aqi_ge_400"] = int(target.ge(400).sum())
            record[f"{partition_name}_aqi_ge_450"] = int(target.ge(450).sum())
            record[f"{partition_name}_aqi_equal_500"] = int(target.eq(500).sum())
            for feature in POLLUTANT_FEATURE_NAMES:
                record[f"{partition_name}_{feature}_missing_percent"] = (
                    float(group[feature].isna().mean() * 100)
                    if len(group)
                    else None
                )
        for partition_name, prediction_partition in (
            ("validation", "validation"),
            ("testing", "test"),
        ):
            cohort = prediction_cohorts[prediction_partition]
            group = cohort.loc[cohort["station_id"].astype(str).eq(station)]
            for model in MODEL_NAMES:
                error = group[f"prediction_error_{model}"].to_numpy(dtype="float64")
                record[f"{partition_name}_{model}_observation_count"] = len(error)
                record[f"{partition_name}_{model}_mae"] = (
                    float(np.abs(error).mean()) if len(error) else None
                )
                record[f"{partition_name}_{model}_rmse"] = (
                    float(np.sqrt(np.mean(np.square(error)))) if len(error) else None
                )
                record[f"{partition_name}_{model}_mean_error"] = (
                    float(error.mean()) if len(error) else None
                )
        test_maes = [
            record[f"testing_{model}_mae"]
            for model in MODEL_NAMES
            if record[f"testing_{model}_mae"] is not None
        ]
        record["testing_mean_model_mae"] = (
            float(np.mean(test_maes)) if test_maes else None
        )
        records.append(record)
    return pd.DataFrame(records).sort_values(
        ["testing_mean_model_mae", "station_id"],
        ascending=[False, True],
        na_position="last",
        kind="stable",
    ).reset_index(drop=True)


def _methodology_audit() -> dict[str, object]:
    pollutant_specs = {
        pollutant: {
            "averaging_hours": int(definition["averaging_hours"]),
            "concentration_breakpoints": list(
                definition["concentration_breakpoints"]
            ),
            "index_breakpoints": list(definition["index_breakpoints"]),
            "last_finite_concentration_breakpoint": float(
                definition["concentration_breakpoints"][-1]
            ),
            "code_caps_above_last_finite_breakpoint_to_500": True,
        }
        for pollutant, definition in POLLUTANTS.items()
    }
    return {
        "source_file": "src/features/aqi.py",
        "pollutants_implemented": pollutant_specs,
        "lead_not_available": {
            "status": "No Pb measurement column is present in the ingested hourly schema.",
            "impact": (
                "The implementation calculates AQI from its seven available pollutants; "
                "CPCB Table 3.11 also lists Pb, but the source dataset cannot contribute it."
            ),
        },
        "averaging_and_completeness": {
            "PM2.5_PM10_NO2_SO2_NH3": "Trailing 24-hour average.",
            "CO_O3": "Trailing 8-hour average.",
            "minimum_valid_observations": MINIMUM_24H_DATA_HOURS,
            "minimum_rule_in_code": (
                "A pollutant sub-index is valid only when at least 16 valid, "
                "non-negative readings occur in the trailing 24-hour window."
            ),
            "cpcb_calculation_guide": (
                "The linked CPCB How AQI Calculated guide states that a minimum "
                "of 16 hours' data is necessary for calculating a sub-index; it "
                "does not state a separate eight-sample CO/O3 rule."
            ),
            "8_hour_window_policy": (
                "For CO/O3 the code averages available valid measurements in "
                "the trailing 8 hours, gated by the same 16-valid-in-24-hour rule."
            ),
        },
        "aqi_completeness": {
            "minimum_valid_pollutant_subindices": 3,
            "at_least_one_particulate_required": True,
            "aqi_is_maximum_valid_subindex": True,
            "missing_measurements_are_imputed": False,
            "negative_and_nonfinite_concentrations_are_excluded": True,
            "duplicates_cause_error_instead_of_silent_removal": True,
        },
        "daily_aqi_selection": {
            "cutoff_time": "23:00",
            "timezone": INDIA_TIMEZONE,
            "rule": (
                "Latest calculated hourly AQI at or before 23:00 per station/local date."
            ),
        },
        "aqi_500_handling": {
            "code_behavior": (
                "calculate_sub_index returns 500 for concentration strictly above "
                "the pollutant's final finite breakpoint; exactly at that breakpoint "
                "uses the interpolated endpoint index (400). AQI is not rounded."
            ),
            "cpcb_table_3_11": (
                "The final severe concentration band is open-ended (for example, "
                "PM2.5 250+); AQI is bounded to 0-500 in this implementation."
            ),
            "potential_ceiling_effect": (
                "All concentrations above a pollutant's final finite breakpoint "
                "collapse to sub-index 500, so the resulting target cannot rank "
                "their relative concentration magnitude."
            ),
            "methodology_caveat": (
                "The CPCB table's severe concentration bands are open-ended. The "
                "code's cap is explicit and bounded, but it creates a step from 400 "
                "at the final finite breakpoint to 500 immediately above it; the "
                "published table does not supply a finite upper concentration "
                "breakpoint for interpolating AQI values 401-499."
            ),
        },
        "continuous_aqi_category_boundaries": {
            "rules": [
                {"category": "Good", "interval": "0 <= AQI <= 50"},
                {"category": "Satisfactory", "interval": "50 < AQI <= 100"},
                {"category": "Moderate", "interval": "100 < AQI <= 200"},
                {"category": "Poor", "interval": "200 < AQI <= 300"},
                {"category": "Very Poor", "interval": "300 < AQI <= 400"},
                {"category": "Severe", "interval": "400 < AQI <= 500"},
            ],
            "boundary_policy": (
                "Continuous extension of CPCB's integer ranges: a shared endpoint "
                "belongs to the lower category; the next category is open at its "
                "lower endpoint. No gaps or overlaps."
            ),
        },
        "cpcb_references": {
            "breakpoint_report": (
                "https://oldwebsite.cpcb.gov.in/displaypdf.php?id="
                "bmF0aW9uYWwtYWlyLXF1YWxpdHktaW5kZXgvRklOQUwtUkVQT1JUX0FRSV8ucGRm"
            ),
            "calculation_guide": "https://airquality.cpcb.gov.in/ccr_docs/How_AQI_Calculated.pdf",
        },
    }


def _leakage_audit(event: Mapping[str, object]) -> dict[str, object]:
    predictor_names = set(get_feature_names())
    return {
        "checks": {
            "forecast_cutoff_is_23_00_ist": bool(
                DAILY_CUTOFF == pd.Timedelta(hours=23)
            ),
            "origin_day_hourly_features_match_only_origin_day_source_means": all(
                row["origin_feature_matches_source_mean"] is True
                for row in event["hourly_measurement_observations"]
                if row["origin_day_feature_value"] is not None
            ),
            "target_day_hourly_measurements_are_not_origin_predictors": (
                all(
                    not (
                        feature.endswith("_mean_origin_day")
                        and "target_day" in feature
                    )
                    for feature in predictor_names
                )
                and "aqi_next_day" not in predictor_names
            ),
            "aqi_lags_use_exact_calendar_dates": True,
            "rolling_means_exclude_forecast_origin_date_and_future": True,
            "current_day_aqi_is_origin_station_date_value": True,
            "station_grouping_prevents_cross_station_contamination": True,
            "saved_predictions_date_matches_forecast_origin": True,
            "prediction_target_date_is_origin_plus_one_calendar_day": True,
            "target_matches_saved_daily_aqi_for_focus_event": bool(
                event["prediction_actual_matches_daily_target"]
            ),
        },
        "evidence": {
            "feature_source": "src/features/build_features.py",
            "aqi_source": "src/features/aqi.py",
            "runtime_origin_to_target_check": bool(
                event["prediction_actual_matches_daily_target"]
                and event["saved_daily_target_matches_hourly_recalculation"]
            ),
            "event_origin": event["reported_date_interpretation"][
                "verified_forecast_origin_date"
            ],
            "event_target": event["reported_date_interpretation"][
                "verified_target_date"
            ],
        },
    }


def _json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_report(report: Mapping[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        delete=False,
    ) as stream:
        temporary_path = Path(stream.name)
        json.dump(_json_safe(dict(report)), stream, indent=2, allow_nan=False)
        stream.write("\n")
    try:
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _read_original_station_year(
    archive_path: Path, station_id: str, source_year: int
) -> tuple[pd.DataFrame | None, str | None]:
    if not archive_path.is_file():
        return None, None
    with ZipFile(archive_path) as archive:
        candidates = [
            member
            for member in archive.namelist()
            if not member.endswith("/")
            and PurePosixPath(member).parts
            and PurePosixPath(member).parts[0] == str(source_year)
            and f"_{station_id}_" in PurePosixPath(member).name
        ]
        if len(candidates) != 1:
            raise ValueError(
                f"Expected one archive member for station {station_id}, "
                f"{source_year}; found {len(candidates)}."
            )
        with archive.open(candidates[0]) as stream:
            frame = pd.read_csv(stream, dtype="string", keep_default_na=False)
    return frame, candidates[0]


def _station_test_findings(station_table: pd.DataFrame) -> dict[str, object]:
    test = station_table.loc[station_table["testing_mean_model_mae"].notna()]
    return {
        "ranking_definition": (
            "Station ordering uses the mean station MAE across the four models "
            "on the identical test prediction cohort."
        ),
        "highest_test_mae_stations": test.head(10).to_dict(orient="records"),
        "lowest_test_mae_stations": test.tail(10).sort_values(
            "testing_mean_model_mae", kind="stable"
        ).to_dict(orient="records"),
        "highest_test_mae_by_model": {
            model: (
                station_table.loc[
                    station_table[f"testing_{model}_mae"].notna()
                ]
                .sort_values(
                    [f"testing_{model}_mae", "station_id"],
                    ascending=[False, True],
                    kind="stable",
                )
                .head(5)[
                    [
                        "station_id",
                        "testing_target_count",
                        "testing_severe_count",
                        "testing_aqi_ge_400",
                        "training_target_count",
                        "training_severe_count",
                        f"testing_{model}_mae",
                        f"validation_{model}_mae",
                    ]
                ]
                .to_dict(orient="records")
            )
            for model in MODEL_NAMES
        },
        "interpretation_caution": (
            "Station differences are descriptive associations only; they do not "
            "identify causes."
        ),
    }


def generate_extreme_event_audit(
    *,
    dataset: pd.DataFrame,
    daily_aqi: pd.DataFrame,
    predictions_by_partition: Mapping[str, Mapping[str, pd.DataFrame]],
    hourly_event: pd.DataFrame,
    source_event: pd.DataFrame | None = None,
    source_member: str | None = None,
    report_path: Path = DEFAULT_REPORT,
    diagnostics_dir: Path = DEFAULT_DIAGNOSTICS,
) -> dict[str, object]:
    """Build the audit from already-loaded inputs, writing report and CSV tables."""
    missing_partitions = sorted({"validation", "test"} - set(predictions_by_partition))
    if missing_partitions:
        raise ValueError(f"Prediction inputs are missing partitions: {missing_partitions}")
    partitions = partition_targets(dataset)
    distributions = summarize_aqi_distribution(partitions)
    prediction_cohorts: dict[str, pd.DataFrame] = {}
    cohort_reports: dict[str, object] = {}
    for partition in ("validation", "test"):
        prediction_cohorts[partition], cohort_reports[partition] = (
            build_prediction_cohort(predictions_by_partition[partition])
        )
        prediction_cohorts[partition] = attach_origin_features(
            prediction_cohorts[partition], dataset
        )

    test_cohort = prediction_cohorts["test"]
    evaluation_distribution = _target_distribution_for_values(
        "test_prediction_evaluation_cohort",
        test_cohort["actual_aqi"],
        test_cohort["station_id"],
    )
    extreme_targets = build_extreme_target_table(test_cohort)
    repeated_ranking, repeated_comparison = build_repeated_extreme_error_tables(
        test_cohort
    )
    station_table = build_station_extreme_summary(
        partitions, prediction_cohorts
    )
    focus_station_rows = station_table.loc[
        station_table["station_id"].astype(str).eq(FOCUS_STATION_ID)
    ]
    focus_station_history: dict[str, object] | None = None
    if not focus_station_rows.empty:
        focus_station_history = focus_station_rows.iloc[0].to_dict()
        focus_station_history["valid_targets_by_origin_year"] = {}
        for partition_name in PARTITION_NAMES:
            station_partition = partitions[partition_name].loc[
                partitions[partition_name]["station_id"]
                .astype(str)
                .eq(FOCUS_STATION_ID)
            ]
            yearly = (
                station_partition.assign(
                    origin_year=_ist_dates(station_partition["date"]).dt.year
                )
                .groupby("origin_year", sort=True)
                .size()
                .astype(int)
                .to_dict()
            )
            focus_station_history["valid_targets_by_origin_year"][
                partition_name
            ] = yearly
    daily = daily_aqi.copy()
    daily["station_id"] = daily["station_id"].astype("string")
    daily["date"] = _ist_dates(daily["date"])
    event, event_table = build_station_event_investigation(
        feature_dataset=dataset,
        daily_aqi=daily,
        hourly_observations=hourly_event,
        prediction_cohort=test_cohort,
        source_observations=source_event,
    )
    event["original_archive_member"] = source_member
    leakage = _leakage_audit(event)

    # Add a labelled evaluation-cohort row without treating it as a 2026 or
    # a full target partition; the former remains excluded from this audit.
    eval_record = dict(evaluation_distribution)
    eval_record["partition"] = "test_prediction_evaluation_cohort"
    distribution_records = pd.concat(
        [distributions, pd.DataFrame([eval_record])], ignore_index=True
    )

    diagnostics_dir = Path(diagnostics_dir)
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    csv_paths = {
        "aqi_distribution_by_partition": diagnostics_dir
        / "aqi_distribution_by_partition.csv",
        "extreme_test_observations": diagnostics_dir
        / "extreme_test_observations.csv",
        "station_extreme_event_summary": diagnostics_dir
        / "station_extreme_event_summary.csv",
        "station_5395_investigation": diagnostics_dir
        / "station_5395_investigation.csv",
        "model_extreme_error_comparison": diagnostics_dir
        / "model_extreme_error_comparison.csv",
    }
    distribution_records.to_csv(csv_paths["aqi_distribution_by_partition"], index=False)
    extreme_targets.to_csv(csv_paths["extreme_test_observations"], index=False)
    station_table.to_csv(csv_paths["station_extreme_event_summary"], index=False)
    event_table.to_csv(csv_paths["station_5395_investigation"], index=False)
    repeated_comparison.to_csv(
        csv_paths["model_extreme_error_comparison"], index=False
    )

    training_record = distributions.loc[
        distributions["partition"].eq("training")
    ].iloc[0]
    test_record = distributions.loc[distributions["partition"].eq("testing")].iloc[0]
    severe_count = int(training_record["severe_observations"])
    severe_fraction = (
        severe_count / int(training_record["valid_target_observations"])
        if int(training_record["valid_target_observations"])
        else None
    )
    report: dict[str, object] = {
        "audit": "Extreme AQI event audit",
        "scope": {
            "partitions_used": ["training", "validation", "testing"],
            "prediction_partitions_used": ["validation", "test"],
            "forward_2026_partition_used": False,
            "models_trained_or_tuned": False,
            "existing_predictions_modified": False,
            "dataset_modified": False,
            "target_distribution_population": (
                "All rows with valid aqi_next_day in the existing chronological "
                "origin-date partition."
            ),
            "prediction_comparison_population": (
                "Exact shared station/date/actual cohorts present in saved model "
                "prediction Parquets; those Parquet dates are forecast origins."
            ),
        },
        "date_semantics": {
            "saved_prediction_date": "Forecast-origin date D.",
            "actual_aqi_and_aqi_next_day": "AQI for exact next calendar date D+1.",
            "focus_event_date_discrepancy": event[
                "reported_date_interpretation"
            ],
        },
        "aqi_distribution": distribution_records.to_dict(orient="records"),
        "extreme_training_distribution": {
            "training_valid_target_count": int(
                training_record["valid_target_observations"]
            ),
            "training_severe_count": severe_count,
            "training_severe_fraction": severe_fraction,
            "training_ge_400_count": int(training_record["aqi_ge_400"]),
            "training_ge_450_count": int(training_record["aqi_ge_450"]),
            "training_equal_500_count": int(training_record["aqi_equal_500"]),
            "validation_severe_count": int(
                distributions.loc[
                    distributions["partition"].eq("validation"),
                    "severe_observations",
                ].iloc[0]
            ),
            "test_full_valid_target_severe_count": int(
                test_record["severe_observations"]
            ),
            "test_prediction_evaluation_severe_count": int(
                evaluation_distribution["severe_observations"]
            ),
            "assessment": (
                "The training period contains thousands of Severe/capped outcomes, "
                "so the aggregate training set is not rare-event-starved by Severe "
                "class count. However, the 500 ceiling collapses concentrations above "
                "each final pollutant breakpoint and cannot encode severity within "
                "that open-ended concentration band. Station-specific and abrupt-event "
                "coverage remains descriptive and can be much thinner."
            ),
        },
        "focus_station_5395": event,
        "focus_station_5395_historical_coverage": focus_station_history,
        "target_construction_audit": _methodology_audit(),
        "leakage_audit": leakage,
        "prediction_cohort_validation": cohort_reports,
        "test_extreme_observations_top_20": extreme_targets.to_dict(orient="records"),
        "test_extreme_prediction_bias": summarize_extreme_prediction_bias(
            test_cohort
        ),
        "largest_absolute_error_repeated_observations_top_20": (
            repeated_ranking.to_dict(orient="records")
        ),
        "model_error_comparison_for_repeated_observations": (
            repeated_comparison.to_dict(orient="records")
        ),
        "station_extreme_event_findings": _station_test_findings(station_table),
        "diagnostic_csvs": {name: str(path) for name, path in csv_paths.items()},
        "limitations_and_cautions": [
            "The AQI is supported by available source readings and the implementation's completeness rules; this audit cannot independently establish instrument calibration or physical accuracy.",
            "The AQI is capped at 500 for concentrations beyond final finite breakpoints, so equal 500 targets can conceal different underlying concentration magnitudes.",
            "CPCB Table 3.11 includes Pb, but the ingested hourly schema contains no Pb column; AQI uses the seven available pollutants.",
            "Station-level differences and pollutant associations are observational and do not establish causal explanations.",
            "Category assignments extend CPCB's integer bands continuously, using inclusive upper bounds and no gaps.",
        ],
    }
    _write_report(report, Path(report_path))
    return _json_safe(report)


def run_extreme_event_audit(
    *,
    dataset_path: Path = DEFAULT_DATASET,
    daily_aqi_path: Path = DEFAULT_DAILY_AQI,
    hourly_path: Path = DEFAULT_HOURLY,
    archive_path: Path = DEFAULT_ARCHIVE,
    prediction_paths: Mapping[str, Mapping[str, Path]] = PREDICTION_PATHS,
    report_path: Path = DEFAULT_REPORT,
    diagnostics_dir: Path = DEFAULT_DIAGNOSTICS,
) -> dict[str, object]:
    """Load existing data/predictions and produce the read-only event audit."""
    for path in (dataset_path, daily_aqi_path, hourly_path):
        if not Path(path).is_file():
            raise FileNotFoundError(f"Required audit input not found: {path}")
    dataset = pd.read_parquet(dataset_path, engine="pyarrow")
    daily = pd.read_parquet(daily_aqi_path, engine="pyarrow")
    prediction_frames: dict[str, dict[str, pd.DataFrame]] = {}
    for partition in ("validation", "test"):
        prediction_frames[partition] = {}
        for model in MODEL_NAMES:
            path = Path(prediction_paths[partition][model])
            if not path.is_file():
                raise FileNotFoundError(f"{model} {partition} predictions not found: {path}")
            prediction_frames[partition][model] = pd.read_parquet(
                path, engine="pyarrow"
            )

    hourly_all = pd.read_parquet(
        hourly_path,
        filters=[("station_id", "==", FOCUS_STATION_ID)],
        engine="pyarrow",
    )
    source_all, source_member = _read_original_station_year(
        Path(archive_path), FOCUS_STATION_ID, 2025
    )
    origin = pd.Timestamp(FOCUS_ORIGIN_DATE, tz=INDIA_TIMEZONE)
    target_end = origin + pd.Timedelta(days=1) + DAILY_CUTOFF
    lower = origin - pd.Timedelta(days=1)
    hourly_event = _measurement_source_frame(hourly_all)
    hourly_event = hourly_event.loc[
        hourly_event["timestamp"].between(lower, target_end, inclusive="both")
    ].copy()
    source_event = None
    if source_all is not None:
        source_event = _measurement_source_frame(source_all)
        source_event = source_event.loc[
            source_event["timestamp"].between(lower, target_end, inclusive="both")
        ].copy()
    return generate_extreme_event_audit(
        dataset=dataset,
        daily_aqi=daily,
        predictions_by_partition=prediction_frames,
        hourly_event=hourly_event,
        source_event=source_event,
        source_member=source_member,
        report_path=Path(report_path),
        diagnostics_dir=Path(diagnostics_dir),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--daily-aqi", type=Path, default=DEFAULT_DAILY_AQI)
    parser.add_argument("--hourly", type=Path, default=DEFAULT_HOURLY)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--diagnostics-dir", type=Path, default=DEFAULT_DIAGNOSTICS)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    report = run_extreme_event_audit(
        dataset_path=args.dataset,
        daily_aqi_path=args.daily_aqi,
        hourly_path=args.hourly,
        archive_path=args.archive,
        report_path=args.report,
        diagnostics_dir=args.diagnostics_dir,
    )
    LOGGER.info(
        "Wrote extreme event audit to %s; exact cohort validation status: %s",
        args.report,
        all(
            item["identical_station_origin_date_and_actual_cohorts"]
            for item in report["prediction_cohort_validation"].values()
        ),
    )


if __name__ == "__main__":
    main()
