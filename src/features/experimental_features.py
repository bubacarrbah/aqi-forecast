"""Build and evaluate experimental time-aware AQI forecasting features."""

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
import pyarrow.parquet as pq
from sklearn.pipeline import Pipeline

from src.features.build_features import (
    DAILY_CUTOFF,
    DEFAULT_BATCH_SIZE,
    DEFAULT_HOURLY_INPUT,
    HOURLY_FEATURE_COLUMNS,
    POLLUTANT_SOURCE_COLUMNS,
    _aggregate_hourly_parquet,
    _as_ist_timestamps,
    aggregate_hourly_features,
    get_feature_names,
)
from src.models.linear_regression import (
    calculate_metrics,
    predict_partition,
    train_linear_regression,
)
from src.models.prepare_data import (
    DEFAULT_DATASET,
    PARTITION_PERIODS,
)
from src.models.random_forest import (
    MODEL_PARAMETERS as RANDOM_FOREST_PARAMETERS,
    train_random_forest,
)


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "experimental_forecasting_dataset.parquet"
)
DEFAULT_AUDIT = PROJECT_ROOT / "reports" / "experimental_feature_audit.json"
DEFAULT_EVALUATION_REPORT = (
    PROJECT_ROOT / "reports" / "experimental_feature_evaluation.json"
)
TARGET_COLUMN = "aqi_next_day"
CURRENT_AQI_COLUMN = "aqi_current_day"
IDENTIFIER_COLUMNS = ("station_id", "date")

AQI_TREND_FEATURES = (
    "aqi_change_1d",
    "aqi_change_from_rolling_mean_3d",
    "aqi_relative_change_1d",
)
POLLUTANT_NAMES = ("pm25", "pm10", "no2", "so2", "co", "ozone")
POLLUTANT_MEAN_COLUMNS = {
    name: HOURLY_FEATURE_COLUMNS[name] for name in POLLUTANT_NAMES
}
POLLUTANT_HOURLY_SOURCE_COLUMNS = {
    name: POLLUTANT_SOURCE_COLUMNS[name] for name in POLLUTANT_NAMES
}
POLLUTANT_TREND_FEATURES = tuple(
    feature
    for name in POLLUTANT_NAMES
    for feature in (
        f"{name}_change_1d",
        f"{name}_change_from_rolling_mean_3d",
    )
)
POLLUTANT_VARIABILITY_FEATURES = tuple(
    f"{name}_std_origin_day" for name in POLLUTANT_NAMES
)
EXPERIMENTAL_FEATURE_NAMES = (
    *AQI_TREND_FEATURES,
    *POLLUTANT_TREND_FEATURES,
    *POLLUTANT_VARIABILITY_FEATURES,
)
BASELINE_FEATURE_NAMES = tuple(get_feature_names())

FEATURE_DEFINITIONS = {
    "aqi_change_1d": (
        "aqi_current_day on D minus aqi_lag_1d, which is AQI on exact date D-1."
    ),
    "aqi_change_from_rolling_mean_3d": (
        "aqi_current_day on D minus aqi_rolling_mean_3d, the mean of available "
        "AQI values on D-3 through D-1; date D is excluded."
    ),
    "aqi_relative_change_1d": (
        "(aqi_current_day on D - AQI on exact date D-1) / AQI on exact date D-1. "
        "Missing when the denominator is missing or zero."
    ),
}
for _pollutant in POLLUTANT_NAMES:
    FEATURE_DEFINITIONS[f"{_pollutant}_change_1d"] = (
        f"{POLLUTANT_MEAN_COLUMNS[_pollutant]} on D minus that pollutant's "
        "origin-day mean on exact calendar date D-1."
    )
    FEATURE_DEFINITIONS[
        f"{_pollutant}_change_from_rolling_mean_3d"
    ] = (
        f"{POLLUTANT_MEAN_COLUMNS[_pollutant]} on D minus the mean of available "
        f"{POLLUTANT_MEAN_COLUMNS[_pollutant]} values on D-3 through D-1; "
        "date D is excluded."
    )
    FEATURE_DEFINITIONS[f"{_pollutant}_std_origin_day"] = (
        f"Sample standard deviation (ddof=1) of hourly "
        f"{POLLUTANT_HOURLY_SOURCE_COLUMNS[_pollutant]} readings from local "
        "date D through 23:00 IST inclusive; missing unless at least two valid "
        "measurements are available."
    )


def _validate_baseline_dataset(
    dataset: pd.DataFrame, *, require_target: bool = True
) -> pd.DataFrame:
    required = {
        *IDENTIFIER_COLUMNS,
        *BASELINE_FEATURE_NAMES,
    }
    if require_target:
        required.add(TARGET_COLUMN)
    missing = sorted(required - set(dataset.columns))
    if missing:
        raise ValueError(f"Forecasting dataset is missing columns: {missing}")

    frame = dataset.copy()
    frame["station_id"] = frame["station_id"].astype("string")
    if frame["station_id"].isna().any():
        raise ValueError("Forecasting dataset contains a missing station_id.")
    frame["date"] = _as_ist_timestamps(frame["date"], errors="raise").dt.normalize()
    if frame["date"].isna().any():
        raise ValueError("Forecasting dataset contains an invalid date.")
    if frame.duplicated(list(IDENTIFIER_COLUMNS)).any():
        raise ValueError("Forecasting dataset contains duplicate station/date rows.")
    numeric_columns = list(BASELINE_FEATURE_NAMES)
    if require_target:
        numeric_columns.append(TARGET_COLUMN)
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    return frame


def _normalize_hourly_summary(
    summary: pd.DataFrame,
    feature_columns: Sequence[str],
    *,
    description: str,
) -> pd.DataFrame:
    required = {*IDENTIFIER_COLUMNS}
    missing = sorted(required - set(summary.columns))
    if missing:
        raise ValueError(f"{description} is missing columns: {missing}")
    frame = summary.copy()
    frame["station_id"] = frame["station_id"].astype("string")
    frame["date"] = _as_ist_timestamps(frame["date"], errors="raise").dt.normalize()
    if frame.duplicated(list(IDENTIFIER_COLUMNS)).any():
        raise ValueError(f"{description} contains duplicate station/date rows.")
    for column in feature_columns:
        if column not in frame.columns:
            frame[column] = np.nan
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    return frame.loc[:, [*IDENTIFIER_COLUMNS, *feature_columns]]


def _hourly_batch_moments(
    hourly: pd.DataFrame, available_sources: dict[str, str]
) -> tuple[pd.DataFrame, int]:
    """Return per-station/day count, mean, and centered sum of squares."""
    required = {"station_id", "timestamp"}
    missing = sorted(required - set(hourly.columns))
    if missing:
        raise ValueError(f"Hourly observations are missing columns: {missing}")
    timestamps = _as_ist_timestamps(hourly["timestamp"], errors="coerce")
    invalid_timestamp_count = int(timestamps.isna().sum())
    valid_timestamps = timestamps.notna()
    if not valid_timestamps.any():
        return pd.DataFrame(), invalid_timestamp_count

    selected_sources = {
        name: source
        for name, source in available_sources.items()
        if source in hourly.columns
    }
    frame = hourly.loc[
        valid_timestamps, ["station_id", *selected_sources.values()]
    ].copy()
    frame["station_id"] = frame["station_id"].astype("string")
    frame["timestamp"] = timestamps.loc[valid_timestamps]
    frame = frame.loc[frame["station_id"].notna()].copy()
    frame["date"] = frame["timestamp"].dt.normalize()
    frame = frame.loc[
        frame["timestamp"] <= frame["date"] + DAILY_CUTOFF
    ].copy()
    if frame.empty:
        return pd.DataFrame(), invalid_timestamp_count
    for source in selected_sources.values():
        frame[source] = pd.to_numeric(frame[source], errors="coerce")

    aggregations: dict[str, tuple[str, str]] = {}
    for name, source in selected_sources.items():
        aggregations[f"{name}__count"] = (source, "count")
        aggregations[f"{name}__mean"] = (source, "mean")
        aggregations[f"{name}__variance"] = (source, "var")
    if not aggregations:
        return pd.DataFrame(), invalid_timestamp_count

    moments = (
        frame.groupby(["station_id", "date"], sort=False)
        .agg(**aggregations)
        .reset_index()
    )
    for name in POLLUTANT_NAMES:
        if name not in selected_sources:
            moments[f"{name}__count"] = 0
            moments[f"{name}__mean"] = np.nan
            moments[f"{name}__m2"] = 0.0
            continue
        count_column = f"{name}__count"
        variance_column = f"{name}__variance"
        moments[f"{name}__m2"] = (
            moments[variance_column].fillna(0.0)
            * (moments[count_column] - 1).clip(lower=0)
        )
        moments = moments.drop(columns=[variance_column])
    return moments, invalid_timestamp_count


def _merge_hourly_moments(
    left: pd.DataFrame, right: pd.DataFrame
) -> pd.DataFrame:
    """Combine batch moments using the parallel-variance identity."""
    if left.empty:
        return right
    if right.empty:
        return left
    merged = left.merge(
        right,
        on=list(IDENTIFIER_COLUMNS),
        how="outer",
        suffixes=("_left", "_right"),
        validate="one_to_one",
    )
    result = merged.loc[:, list(IDENTIFIER_COLUMNS)].copy()
    for name in POLLUTANT_NAMES:
        count_left = merged[f"{name}__count_left"].fillna(0.0).to_numpy()
        count_right = merged[f"{name}__count_right"].fillna(0.0).to_numpy()
        mean_left = merged[f"{name}__mean_left"].to_numpy(dtype="float64")
        mean_right = merged[f"{name}__mean_right"].to_numpy(dtype="float64")
        m2_left = merged[f"{name}__m2_left"].fillna(0.0).to_numpy()
        m2_right = merged[f"{name}__m2_right"].fillna(0.0).to_numpy()
        count_total = count_left + count_right
        has_left = count_left > 0
        has_right = count_right > 0
        both = has_left & has_right
        mean = np.full(count_total.shape, np.nan, dtype="float64")
        mean[has_left & ~has_right] = mean_left[has_left & ~has_right]
        mean[has_right & ~has_left] = mean_right[has_right & ~has_left]
        delta = np.zeros(count_total.shape, dtype="float64")
        delta[both] = mean_right[both] - mean_left[both]
        mean[both] = (
            mean_left[both]
            + delta[both] * count_right[both] / count_total[both]
        )
        m2 = np.zeros(count_total.shape, dtype="float64")
        m2[has_left & ~has_right] = m2_left[has_left & ~has_right]
        m2[has_right & ~has_left] = m2_right[has_right & ~has_left]
        m2[both] = (
            m2_left[both]
            + m2_right[both]
            + delta[both] ** 2
            * count_left[both]
            * count_right[both]
            / count_total[both]
        )
        result[f"{name}__count"] = count_total
        result[f"{name}__mean"] = mean
        result[f"{name}__m2"] = m2
    return result


def _finish_hourly_variability(moments: pd.DataFrame) -> pd.DataFrame:
    if moments.empty:
        result = pd.DataFrame(
            {
                "station_id": pd.Series(dtype="string"),
                "date": pd.Series(dtype=f"datetime64[ns, Asia/Kolkata]"),
            }
        )
    else:
        result = moments.loc[:, list(IDENTIFIER_COLUMNS)].copy()
    for name, feature_column in zip(
        POLLUTANT_NAMES, POLLUTANT_VARIABILITY_FEATURES, strict=True
    ):
        if moments.empty:
            result[feature_column] = pd.Series(dtype="float64")
            continue
        count = moments[f"{name}__count"].to_numpy(dtype="float64")
        m2 = moments[f"{name}__m2"].to_numpy(dtype="float64")
        standard_deviation = np.full(count.shape, np.nan, dtype="float64")
        eligible = count >= 2
        standard_deviation[eligible] = np.sqrt(
            np.maximum(m2[eligible], 0.0) / (count[eligible] - 1)
        )
        result[feature_column] = standard_deviation
    return result


def aggregate_hourly_variability(
    hourly_observations: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate cutoff-compliant sample deviations from hourly pollutant values."""
    missing = sorted({"station_id", "timestamp"} - set(hourly_observations.columns))
    if missing:
        raise ValueError(f"Hourly observations are missing columns: {missing}")
    available_sources = {
        name: source
        for name, source in POLLUTANT_HOURLY_SOURCE_COLUMNS.items()
        if source in hourly_observations.columns
    }
    moments, invalid_count = _hourly_batch_moments(
        hourly_observations, available_sources
    )
    result = _finish_hourly_variability(moments)
    result.attrs["source_columns_available"] = sorted(available_sources.values())
    result.attrs["invalid_timestamp_count"] = invalid_count
    return result


def _aggregate_hourly_variability_parquet(
    input_path: Path, batch_size: int
) -> tuple[pd.DataFrame, list[str], int]:
    parquet = pq.ParquetFile(input_path)
    available_columns = set(parquet.schema_arrow.names)
    missing = sorted({"station_id", "timestamp"} - available_columns)
    if missing:
        raise ValueError(f"Hourly Parquet file is missing columns: {missing}")
    available_sources = {
        name: source
        for name, source in POLLUTANT_HOURLY_SOURCE_COLUMNS.items()
        if source in available_columns
    }
    selected_columns = [
        "station_id",
        "timestamp",
        *available_sources.values(),
    ]
    combined = pd.DataFrame()
    invalid_timestamp_count = 0
    for batch_number, batch in enumerate(
        parquet.iter_batches(batch_size=batch_size, columns=selected_columns),
        start=1,
    ):
        moments, invalid_count = _hourly_batch_moments(
            batch.to_pandas(), available_sources
        )
        if not moments.empty:
            combined = _merge_hourly_moments(combined, moments)
        invalid_timestamp_count += invalid_count
        if batch_number % 10 == 0:
            LOGGER.info(
                "Aggregated hourly variability from %d Parquet batches.",
                batch_number,
            )
    return (
        _finish_hourly_variability(combined),
        sorted(available_sources.values()),
        invalid_timestamp_count,
    )


def _build_from_hourly_summaries(
    baseline_dataset: pd.DataFrame,
    hourly_means: pd.DataFrame,
    hourly_variability: pd.DataFrame,
    *,
    require_target: bool = True,
) -> pd.DataFrame:
    frame = _validate_baseline_dataset(
        baseline_dataset, require_target=require_target
    )
    means = _normalize_hourly_summary(
        hourly_means,
        list(HOURLY_FEATURE_COLUMNS.values()),
        description="Hourly daily means",
    )
    variability = _normalize_hourly_summary(
        hourly_variability,
        list(POLLUTANT_VARIABILITY_FEATURES),
        description="Hourly variability",
    )

    frame["aqi_change_1d"] = frame[CURRENT_AQI_COLUMN] - frame["aqi_lag_1d"]
    frame["aqi_change_from_rolling_mean_3d"] = (
        frame[CURRENT_AQI_COLUMN] - frame["aqi_rolling_mean_3d"]
    )
    previous_aqi = frame["aqi_lag_1d"].where(frame["aqi_lag_1d"].ne(0))
    frame["aqi_relative_change_1d"] = (
        frame["aqi_change_1d"] / previous_aqi
    )

    hour_means_by_station = {
        station_id: station_frame.set_index("date")
        for station_id, station_frame in means.groupby("station_id", sort=False)
    }
    for station_id, station_rows in frame.groupby("station_id", sort=False):
        dates = pd.DatetimeIndex(station_rows["date"])
        historical_means = hour_means_by_station.get(station_id)
        date_indexes = [dates]
        if historical_means is not None and not historical_means.empty:
            date_indexes.append(pd.DatetimeIndex(historical_means.index))
        calendar = pd.date_range(
            min(index.min() for index in date_indexes),
            max(index.max() for index in date_indexes),
            freq="D",
        )
        if historical_means is None:
            daily_means = pd.DataFrame(
                index=calendar,
                columns=list(HOURLY_FEATURE_COLUMNS.values()),
                dtype="float64",
            )
        else:
            daily_means = historical_means.reindex(calendar)[
                list(HOURLY_FEATURE_COLUMNS.values())
            ]

        for pollutant in POLLUTANT_NAMES:
            mean_column = POLLUTANT_MEAN_COLUMNS[pollutant]
            current_mean = daily_means[mean_column]
            previous_mean = current_mean.shift(1)
            preceding_three_day_mean = current_mean.shift(1).rolling(
                window=3, min_periods=1
            ).mean()
            one_day_change = current_mean - previous_mean
            rolling_change = current_mean - preceding_three_day_mean
            row_dates = pd.DatetimeIndex(station_rows["date"])
            frame.loc[station_rows.index, f"{pollutant}_change_1d"] = (
                one_day_change.reindex(row_dates).to_numpy()
            )
            frame.loc[
                station_rows.index,
                f"{pollutant}_change_from_rolling_mean_3d",
            ] = rolling_change.reindex(row_dates).to_numpy()

    frame["_experimental_row_order"] = np.arange(len(frame), dtype="int64")
    frame = frame.merge(
        variability,
        on=list(IDENTIFIER_COLUMNS),
        how="left",
        validate="one_to_one",
        sort=False,
    )
    frame = frame.sort_values("_experimental_row_order", kind="stable").drop(
        columns="_experimental_row_order"
    )
    if len(frame) != len(baseline_dataset):
        raise ValueError("Experimental features changed the source row count.")
    return frame.reset_index(drop=True)


def build_experimental_features(
    baseline_dataset: pd.DataFrame,
    hourly_observations: pd.DataFrame,
) -> pd.DataFrame:
    """Add experimental features without changing the baseline input frame."""
    hourly_means = aggregate_hourly_features(hourly_observations)
    hourly_variability = aggregate_hourly_variability(hourly_observations)
    return _build_from_hourly_summaries(
        baseline_dataset,
        hourly_means,
        hourly_variability,
    )


def build_experimental_predictors(
    baseline_predictors: pd.DataFrame,
    hourly_observations: pd.DataFrame,
) -> pd.DataFrame:
    """Add experimental predictors without requiring or processing a target."""
    hourly_means = aggregate_hourly_features(hourly_observations)
    hourly_variability = aggregate_hourly_variability(hourly_observations)
    return _build_from_hourly_summaries(
        baseline_predictors,
        hourly_means,
        hourly_variability,
        require_target=False,
    )


def _json_safe_missingness(
    frame: pd.DataFrame, feature_columns: Sequence[str]
) -> dict[str, dict[str, float | int | None]]:
    if frame.empty:
        return {
            feature: {"rows": 0, "missing_count": 0, "missing_percent": None}
            for feature in feature_columns
        }
    return {
        feature: {
            "rows": len(frame),
            "missing_count": int(frame[feature].isna().sum()),
            "missing_percent": float(frame[feature].isna().mean() * 100),
        }
        for feature in feature_columns
    }


def _development_rows(
    frame: pd.DataFrame, partition_name: str
) -> pd.DataFrame:
    start, end = PARTITION_PERIODS[partition_name]
    dates = frame["date"]
    timezone = dates.dt.tz
    start_bound = pd.Timestamp(start, tz=timezone)
    end_bound = pd.Timestamp(end, tz=timezone)
    mask = dates.ge(start_bound) & dates.lt(end_bound)
    return frame.loc[mask & frame[TARGET_COLUMN].notna()]


def _build_audit_report(
    dataset: pd.DataFrame,
    *,
    dataset_path: Path,
    hourly_input_path: Path,
    output_path: Path,
    available_hourly_sources: Sequence[str],
    invalid_hourly_timestamps: int,
) -> dict[str, object]:
    feature_columns = list(EXPERIMENTAL_FEATURE_NAMES)
    development = {
        name: _development_rows(dataset, name)
        for name in ("training", "validation")
    }
    return {
        "baseline_dataset": str(dataset_path),
        "hourly_input": str(hourly_input_path),
        "experimental_dataset": str(output_path),
        "dataset_rows": len(dataset),
        "experimental_feature_count": len(EXPERIMENTAL_FEATURE_NAMES),
        "baseline_feature_count": len(BASELINE_FEATURE_NAMES),
        "expanded_feature_count": len(BASELINE_FEATURE_NAMES)
        + len(EXPERIMENTAL_FEATURE_NAMES),
        "feature_definitions": FEATURE_DEFINITIONS,
        "feature_families": {
            "aqi_trends": list(AQI_TREND_FEATURES),
            "pollutant_trends": list(POLLUTANT_TREND_FEATURES),
            "hourly_pollutant_variability": list(
                POLLUTANT_VARIABILITY_FEATURES
            ),
        },
        "missingness_scope": (
            "Valid-target training (2018–2023) and validation (2024) rows only; "
            "2025 test and 2026 forward-evaluation data are not summarized for "
            "feature selection."
        ),
        "missingness_by_partition": {
            name: _json_safe_missingness(frame, feature_columns)
            for name, frame in development.items()
        },
        "hourly_variability": {
            "source_columns_available": list(available_hourly_sources),
            "sample_standard_deviation_ddof": 1,
            "minimum_valid_hourly_observations": 2,
            "missing_when_fewer_than_two_valid_observations": True,
            "invalid_timestamps_skipped": int(invalid_hourly_timestamps),
            "source_columns_by_feature": {
                f"{name}_std_origin_day": POLLUTANT_HOURLY_SOURCE_COLUMNS[name]
                for name in POLLUTANT_NAMES
            },
        },
        "temporal_availability": {
            "forecast_origin": "23:00 Asia/Kolkata on station/date D",
            "aqi_features_use_only_D_and_prior_calendar_dates": True,
            "pollutant_trends_use_D_and_prior_calendar_dates_only": True,
            "hourly_variability_uses_D_through_23_00_ist_inclusive": True,
            "exact_calendar_date_matching_used_for_one_day_trends": True,
            "preceding_3_day_windows_exclude_D": True,
            "no_future_observation_filling_or_interpolation": True,
            "missing_values_remain_missing": True,
            "station_grouping_applied": True,
            "D_plus_1_pollutant_measurements_used": False,
            "target_column_used_to_calculate_predictors": False,
        },
        "development_data_policy": {
            "training_period": "2018–2023",
            "validation_period": "2024",
            "test_2025_used_for_feature_selection": False,
            "forward_2026_used_for_feature_selection": False,
        },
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


def build_experimental_dataset(
    baseline_dataset_path: Path = DEFAULT_DATASET,
    hourly_input_path: Path = DEFAULT_HOURLY_INPUT,
    output_path: Path = DEFAULT_OUTPUT,
    audit_path: Path = DEFAULT_AUDIT,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, object]:
    """Create the separate experimental Parquet and feature audit report."""
    baseline_dataset_path = Path(baseline_dataset_path)
    hourly_input_path = Path(hourly_input_path)
    output_path = Path(output_path)
    audit_path = Path(audit_path)
    if batch_size < 1:
        raise ValueError("batch_size must be greater than zero.")
    for path in (baseline_dataset_path, hourly_input_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required input dataset not found: {path}")

    baseline_dataset = pd.read_parquet(baseline_dataset_path, engine="pyarrow")
    hourly_means, invalid_mean_timestamps = _aggregate_hourly_parquet(
        hourly_input_path, batch_size
    )
    (
        hourly_variability,
        available_sources,
        invalid_variability_timestamps,
    ) = _aggregate_hourly_variability_parquet(hourly_input_path, batch_size)
    if invalid_mean_timestamps != invalid_variability_timestamps:
        raise ValueError("Hourly aggregations disagreed on invalid timestamp counts.")
    experimental_dataset = _build_from_hourly_summaries(
        baseline_dataset,
        hourly_means,
        hourly_variability,
    )
    report = _build_audit_report(
        experimental_dataset,
        dataset_path=baseline_dataset_path,
        hourly_input_path=hourly_input_path,
        output_path=output_path,
        available_hourly_sources=available_sources,
        invalid_hourly_timestamps=invalid_mean_timestamps,
    )

    _write_atomically(
        output_path,
        lambda temporary_path: experimental_dataset.to_parquet(
            temporary_path, index=False, engine="pyarrow"
        ),
    )
    _write_json(report, audit_path)
    LOGGER.info(
        "Wrote experimental feature data (%d rows, %d added features) to %s.",
        len(experimental_dataset),
        len(EXPERIMENTAL_FEATURE_NAMES),
        output_path,
    )
    return report


def _assert_same_cohort(
    expected: pd.DataFrame,
    observed: pd.DataFrame,
    *,
    description: str,
) -> None:
    columns = ["station_id", "date"]
    left = expected.loc[:, columns].sort_values(columns, kind="stable").reset_index(
        drop=True
    )
    right = observed.loc[:, columns].sort_values(columns, kind="stable").reset_index(
        drop=True
    )
    try:
        pd.testing.assert_frame_equal(
            left, right, check_dtype=False, check_exact=True
        )
    except AssertionError as error:
        raise ValueError(f"{description} has mismatched station/date rows.") from error

    left_actual = expected[["station_id", "date", "actual_aqi"]].merge(
        observed[["station_id", "date", "actual_aqi"]],
        on=columns,
        how="outer",
        suffixes=("_expected", "_observed"),
        validate="one_to_one",
        indicator=True,
    )
    if not left_actual["_merge"].eq("both").all() or not np.allclose(
        left_actual["actual_aqi_expected"].to_numpy(dtype="float64"),
        left_actual["actual_aqi_observed"].to_numpy(dtype="float64"),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    ):
        raise ValueError(f"{description} has mismatched actual AQI values.")


def _partition_row_counts(dataset: pd.DataFrame) -> dict[str, int]:
    dates = dataset["date"]
    timezone = dates.dt.tz
    counts: dict[str, int] = {}
    for name in ("training", "validation"):
        start, end = PARTITION_PERIODS[name]
        start_bound = pd.Timestamp(start, tz=timezone)
        end_bound = pd.Timestamp(end, tz=timezone)
        counts[name] = int(
            (dates.ge(start_bound) & dates.lt(end_bound)).sum()
        )
    return counts


def _metric_summary(
    predictions: pd.DataFrame,
    *,
    total_rows: int,
    valid_target_rows: int,
) -> dict[str, object]:
    count = len(predictions)
    return {
        "total_rows": total_rows,
        "valid_target_rows": valid_target_rows,
        "evaluated_rows": count,
        "excluded_rows": total_rows - count,
        "evaluation_coverage_percent": (
            float(count / valid_target_rows * 100) if valid_target_rows else 0.0
        ),
        "metrics": calculate_metrics(
            predictions["actual_aqi"], predictions["predicted_aqi"]
        ),
    }


def _candidate_feature_importance(
    model: Pipeline,
    model_name: str,
    feature_columns: Sequence[str],
) -> list[dict[str, object]]:
    estimator = model.named_steps["regressor"]
    if model_name == "linear_regression":
        scores = np.asarray(estimator.coef_, dtype="float64").reshape(-1)
        records = [
            {
                "feature": feature,
                "coefficient": float(score),
                "absolute_coefficient": float(abs(score)),
                "importance": float(abs(score)),
            }
            for feature, score in zip(feature_columns, scores, strict=True)
        ]
    else:
        scores = np.asarray(estimator.feature_importances_, dtype="float64")
        records = [
            {
                "feature": feature,
                "importance": float(score),
            }
            for feature, score in zip(feature_columns, scores, strict=True)
        ]
    experimental_names = set(EXPERIMENTAL_FEATURE_NAMES)
    records = [
        record for record in records if record["feature"] in experimental_names
    ]
    records.sort(
        key=lambda record: (-float(record["importance"]), str(record["feature"]))
    )
    for rank, record in enumerate(records, start=1):
        record["rank"] = rank
    return records


def _delta_metrics(
    baseline_metrics: dict[str, float | None],
    experimental_metrics: dict[str, float | None],
) -> dict[str, float | None]:
    return {
        metric: (
            float(experimental_metrics[metric] - baseline_metrics[metric])
            if baseline_metrics[metric] is not None
            and experimental_metrics[metric] is not None
            else None
        )
        for metric in ("mae", "rmse", "r2")
    }


def evaluate_feature_sets(
    baseline_dataset: pd.DataFrame,
    experimental_dataset: pd.DataFrame,
    *,
    results_path: Path | None = DEFAULT_EVALUATION_REPORT,
) -> dict[str, object]:
    """Compare baseline and expanded predictors on 2018–2023/2024 only."""
    baseline = _validate_baseline_dataset(baseline_dataset)
    experimental = _validate_baseline_dataset(experimental_dataset)
    for feature in EXPERIMENTAL_FEATURE_NAMES:
        if feature not in experimental.columns:
            raise ValueError(
                f"Experimental dataset is missing feature: {feature}"
            )
        experimental[feature] = pd.to_numeric(
            experimental[feature], errors="raise"
        )

    _assert_same_cohort(
        baseline.rename(columns={TARGET_COLUMN: "actual_aqi"}),
        experimental.rename(columns={TARGET_COLUMN: "actual_aqi"}),
        description="Baseline and experimental source datasets",
    )
    baseline_partitions = {
        name: _development_rows(baseline, name)
        .sort_values("date", kind="stable")
        .reset_index(drop=True)
        for name in ("training", "validation")
    }
    experimental_partitions = {
        name: _development_rows(experimental, name)
        .sort_values("date", kind="stable")
        .reset_index(drop=True)
        for name in ("training", "validation")
    }
    for name in ("training", "validation"):
        _assert_same_cohort(
            baseline_partitions[name].rename(
                columns={TARGET_COLUMN: "actual_aqi"}
            ),
            experimental_partitions[name].rename(
                columns={TARGET_COLUMN: "actual_aqi"}
            ),
            description=f"Baseline and experimental {name} partitions",
        )

    row_counts = _partition_row_counts(baseline)
    predictor_sets = {
        "baseline": list(BASELINE_FEATURE_NAMES),
        "experimental": [
            *BASELINE_FEATURE_NAMES,
            *EXPERIMENTAL_FEATURE_NAMES,
        ],
    }
    evaluation: dict[str, object] = {}
    model_importance: dict[str, object] = {}

    for model_name in ("linear_regression", "random_forest"):
        if model_name == "linear_regression":
            train_model = train_linear_regression
            configuration: dict[str, object] = {
                "estimator": "sklearn.linear_model.LinearRegression",
                "fit_intercept": True,
            }
        else:
            train_model = train_random_forest
            configuration = {
                "estimator": "sklearn.ensemble.RandomForestRegressor",
                **RANDOM_FOREST_PARAMETERS,
            }

        model_results: dict[str, object] = {}
        model_importance[model_name] = {}
        predictions_by_feature_set: dict[str, dict[str, pd.DataFrame]] = {}
        for feature_set_name, predictors in predictor_sets.items():
            model = train_model(
                baseline_partitions["training"]
                if feature_set_name == "baseline"
                else experimental_partitions["training"],
                predictors,
            )
            validation_frame = (
                baseline_partitions["validation"]
                if feature_set_name == "baseline"
                else experimental_partitions["validation"]
            )
            predictions = predict_partition(model, validation_frame, predictors)
            full_predictions = predictions
            comparison_predictions = predictions.loc[
                predictions[CURRENT_AQI_COLUMN].notna()
            ].reset_index(drop=True)
            predictions_by_feature_set[feature_set_name] = {
                "full": full_predictions,
                "comparison": comparison_predictions,
            }
            model_results[feature_set_name] = {
                "full_valid_target_cohort": _metric_summary(
                    full_predictions,
                    total_rows=row_counts["validation"],
                    valid_target_rows=len(baseline_partitions["validation"]),
                ),
                "persistence_comparison_identical_cohort": _metric_summary(
                    comparison_predictions,
                    total_rows=len(baseline_partitions["validation"]),
                    valid_target_rows=len(baseline_partitions["validation"]),
                ),
                "predictor_count": len(predictors),
            }
            model_importance[model_name][feature_set_name] = (
                _candidate_feature_importance(
                    model,
                    model_name,
                    predictors,
                )
                if feature_set_name == "experimental"
                else []
            )

        for cohort_name in ("full", "comparison"):
            _assert_same_cohort(
                predictions_by_feature_set["baseline"][cohort_name],
                predictions_by_feature_set["experimental"][cohort_name],
                description=f"{model_name} {cohort_name} feature-set comparison",
            )
        for cohort_name in (
            "full_valid_target_cohort",
            "persistence_comparison_identical_cohort",
        ):
            base_predictions = model_results["baseline"][cohort_name]
            expanded_predictions = model_results["experimental"][cohort_name]
            base_metrics = base_predictions["metrics"]
            expanded_metrics = expanded_predictions["metrics"]
            model_results[f"{cohort_name}_experimental_minus_baseline"] = {
                "metric_differences": _delta_metrics(base_metrics, expanded_metrics),
                "mae_improvement_aqi_points": (
                    float(base_metrics["mae"] - expanded_metrics["mae"])
                    if base_metrics["mae"] is not None
                    and expanded_metrics["mae"] is not None
                    else None
                ),
                "mae_improvement_percent": (
                    float(
                        (base_metrics["mae"] - expanded_metrics["mae"])
                        / base_metrics["mae"]
                        * 100
                    )
                    if base_metrics["mae"] is not None and base_metrics["mae"] != 0
                    and expanded_metrics["mae"] is not None
                    else None
                ),
            }
        evaluation[model_name] = {
            "model_configuration": configuration,
            "validation": model_results,
        }

    # Cohort counts and identities are independent of model and feature set.
    validation = baseline_partitions["validation"]
    valid_current = validation[CURRENT_AQI_COLUMN].notna()
    shared_count = int(valid_current.sum())
    comparison_coverage = (
        float(shared_count / len(validation) * 100) if len(validation) else 0.0
    )
    report: dict[str, object] = {
        "training_period": "2018–2023",
        "validation_period": "2024",
        "partition_rows": {
            name: {
                "total_rows": row_counts[name],
                "valid_target_rows": len(
                    baseline_partitions[name]
                ),
            }
            for name in ("training", "validation")
        },
        "test_2025_used_for_feature_selection_or_evaluation": False,
        "forward_2026_used_for_feature_selection_or_evaluation": False,
        "hyperparameters_changed": False,
        "preprocessing_fit_scope": "Training rows only, separately for each feature set.",
        "feature_sets": {
            "baseline": {
                "predictor_count": len(BASELINE_FEATURE_NAMES),
                "predictors": list(BASELINE_FEATURE_NAMES),
            },
            "experimental": {
                "predictor_count": len(predictor_sets["experimental"]),
                "added_predictors": list(EXPERIMENTAL_FEATURE_NAMES),
                "predictors": predictor_sets["experimental"],
            },
        },
        "validation_cohorts": {
            "full_valid_target": {
                "total_rows": row_counts["validation"],
                "valid_target_rows": len(validation),
                "evaluated_rows": len(validation),
                "coverage_percent": 100.0 if len(validation) else 0.0,
                "meaning": "All 2024 rows with a valid aqi_next_day target.",
            },
            "persistence_comparison_identical": {
                "valid_target_rows": len(validation),
                "evaluated_rows": shared_count,
                "excluded_rows": len(validation) - shared_count,
                "coverage_percent": comparison_coverage,
                "meaning": (
                    "Valid target and valid aqi_current_day; same station/date/actual "
                    "observations for baseline and experimental feature sets."
                ),
            },
        },
        "models": evaluation,
        "experimental_feature_importance": model_importance,
        "importance_interpretation": (
            "Importance and standardized linear coefficient magnitude are "
            "model-specific predictive diagnostics, not causal effects. They do "
            "not establish that an individual feature improves generalization."
        ),
        "evaluation_scope": (
            "Validation-only comparisons are diagnostic. No feature or model "
            "selection was performed using 2025 test or 2026 forward data."
        ),
    }
    if results_path is not None:
        _write_json(report, Path(results_path))
    return report


def run_experimental_feature_study(
    *,
    baseline_dataset_path: Path = DEFAULT_DATASET,
    hourly_input_path: Path = DEFAULT_HOURLY_INPUT,
    experimental_dataset_path: Path = DEFAULT_OUTPUT,
    audit_path: Path = DEFAULT_AUDIT,
    evaluation_report_path: Path = DEFAULT_EVALUATION_REPORT,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, object]:
    """Build the experimental artifact, audit it, and compare validation models."""
    audit = build_experimental_dataset(
        baseline_dataset_path=baseline_dataset_path,
        hourly_input_path=hourly_input_path,
        output_path=experimental_dataset_path,
        audit_path=audit_path,
        batch_size=batch_size,
    )
    baseline_dataset = pd.read_parquet(baseline_dataset_path, engine="pyarrow")
    experimental_dataset = pd.read_parquet(
        experimental_dataset_path, engine="pyarrow"
    )
    evaluation = evaluate_feature_sets(
        baseline_dataset,
        experimental_dataset,
        results_path=evaluation_report_path,
    )
    return {"feature_audit": audit, "evaluation": evaluation}


def main() -> None:
    """Build and evaluate experimental time-aware features."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--hourly-input", type=Path, default=DEFAULT_HOURLY_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument(
        "--evaluation-report",
        type=Path,
        default=DEFAULT_EVALUATION_REPORT,
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run_experimental_feature_study(
        baseline_dataset_path=args.dataset,
        hourly_input_path=args.hourly_input,
        experimental_dataset_path=args.output,
        audit_path=args.audit,
        evaluation_report_path=args.evaluation_report,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
