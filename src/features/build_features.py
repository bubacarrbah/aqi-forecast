"""Build leakage-free station-level features for next-day AQI forecasting."""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DAILY_INPUT = PROJECT_ROOT / "data" / "processed" / "daily_station_aqi.parquet"
DEFAULT_HOURLY_INPUT = PROJECT_ROOT / "data" / "processed" / "hourly_observations.parquet"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "forecasting_dataset.parquet"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "feature_engineering_report.json"
DEFAULT_BATCH_SIZE = 100_000
INDIA_TIMEZONE = "Asia/Kolkata"
DAILY_CUTOFF = pd.Timedelta(hours=23)

POLLUTANT_SOURCE_COLUMNS = {
    "pm25": "PM2.5 (µg/m³)",
    "pm10": "PM10 (µg/m³)",
    "no2": "NO2 (µg/m³)",
    "so2": "SO2 (µg/m³)",
    "co": "CO (mg/m³)",
    "ozone": "Ozone (µg/m³)",
    "nh3": "NH3 (µg/m³)",
}
WEATHER_SOURCE_COLUMNS = {
    "temperature": "AT (°C)",
    "humidity": "RH (%)",
    "wind_speed": "WS (m/s)",
}
HOURLY_FEATURE_SOURCES = {
    **POLLUTANT_SOURCE_COLUMNS,
    **WEATHER_SOURCE_COLUMNS,
}
HOURLY_FEATURE_COLUMNS = {
    name: f"{name}_mean_origin_day" for name in HOURLY_FEATURE_SOURCES
}
AQI_LAGS = (1, 2, 3, 7)
AQI_ROLLING_WINDOWS = (3, 7)
IDENTITY_COLUMNS = ("station_id", "station_name", "agency", "date")
DAILY_REQUIRED_COLUMNS = (*IDENTITY_COLUMNS, "aqi")


def _as_ist_timestamps(values: pd.Series, *, errors: str) -> pd.Series:
    """Parse timestamps and interpret naive values as local India time."""
    parsed = pd.to_datetime(values, errors=errors)
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        return parsed.dt.tz_convert(INDIA_TIMEZONE)
    if pd.api.types.is_datetime64_dtype(parsed.dtype):
        return parsed.dt.tz_localize(INDIA_TIMEZONE)

    converted: list[object] = []
    for value in parsed:
        if pd.isna(value):
            converted.append(None)
            continue
        timestamp = pd.Timestamp(value)
        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize(INDIA_TIMEZONE)
        else:
            timestamp = timestamp.tz_convert(INDIA_TIMEZONE)
        converted.append(timestamp)
    return pd.Series(
        pd.DatetimeIndex(converted), index=values.index, name=values.name
    )


def _validate_daily_aqi(daily_aqi: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize the daily station AQI input."""
    missing_columns = sorted(set(DAILY_REQUIRED_COLUMNS) - set(daily_aqi.columns))
    if missing_columns:
        raise ValueError(f"Daily AQI data is missing columns: {missing_columns}")

    frame = daily_aqi.loc[:, list(DAILY_REQUIRED_COLUMNS)].copy()
    frame["station_id"] = frame["station_id"].astype("string")
    if frame["station_id"].isna().any():
        raise ValueError("Daily AQI data contains a missing station_id.")
    frame["date"] = _as_ist_timestamps(frame["date"], errors="coerce").dt.normalize()
    if frame["date"].isna().any():
        raise ValueError("Daily AQI data contains an invalid date.")
    frame["aqi"] = pd.to_numeric(frame["aqi"], errors="coerce")

    duplicated = frame.duplicated(["station_id", "date"], keep=False)
    if duplicated.any():
        examples = (
            frame.loc[duplicated, ["station_id", "date"]]
            .drop_duplicates()
            .head(5)
            .to_dict("records")
        )
        raise ValueError(
            f"Daily AQI data contains duplicate station/date rows: {examples}"
        )
    return frame.sort_values(["station_id", "date"], kind="stable").reset_index(
        drop=True
    )


def _aggregate_hourly_chunk(
    hourly: pd.DataFrame, available_sources: Iterable[str]
) -> tuple[pd.DataFrame, int]:
    """Aggregate one hourly chunk into local-day sums and counts through cutoff."""
    sources = list(available_sources)
    timestamps = _as_ist_timestamps(hourly["timestamp"], errors="coerce")
    invalid_timestamp_count = int(timestamps.isna().sum())
    frame = hourly.loc[timestamps.notna(), ["station_id", *sources]].copy()
    if frame.empty:
        return pd.DataFrame(), invalid_timestamp_count
    if not sources:
        return pd.DataFrame(), invalid_timestamp_count

    frame["station_id"] = frame["station_id"].astype("string")
    frame["timestamp"] = timestamps.loc[timestamps.notna()]
    frame = frame.loc[frame["station_id"].notna()].copy()
    frame["date"] = frame["timestamp"].dt.normalize()
    frame = frame.loc[frame["timestamp"] <= frame["date"] + DAILY_CUTOFF].copy()
    if frame.empty:
        return pd.DataFrame(), invalid_timestamp_count

    for column in sources:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    grouped = frame.groupby(["station_id", "date"], sort=False)[sources].agg(
        ["sum", "count"]
    )
    grouped.columns = [
        f"{source}__{statistic}" for source, statistic in grouped.columns
    ]
    return grouped, invalid_timestamp_count


def _finish_hourly_aggregates(
    parts: list[pd.DataFrame], available_sources: Iterable[str]
) -> pd.DataFrame:
    """Combine chunk summaries and expose daily means as forecast features."""
    sources = list(available_sources)
    if parts:
        combined = pd.concat(parts)
        totals = combined.groupby(level=["station_id", "date"], sort=False).sum()
        result = totals.reset_index()
    else:
        result = pd.DataFrame(
            {
                "station_id": pd.Series(dtype="string"),
                "date": pd.Series(dtype=f"datetime64[ns, {INDIA_TIMEZONE}]"),
            }
        )

    for feature_name, source_column in HOURLY_FEATURE_SOURCES.items():
        feature_column = HOURLY_FEATURE_COLUMNS[feature_name]
        if source_column not in sources or result.empty:
            result[feature_column] = np.nan
            continue
        counts = result[f"{source_column}__count"].replace(0, np.nan)
        result[feature_column] = result[f"{source_column}__sum"] / counts
    return result[["station_id", "date", *HOURLY_FEATURE_COLUMNS.values()]]


def aggregate_hourly_features(hourly_observations: pd.DataFrame) -> pd.DataFrame:
    """Create same-day measurement means using only data through 23:00 IST.

    The resulting ``*_mean_origin_day`` features describe the forecast-origin
    date, through 23:00 IST. Missing source columns or measurements remain
    missing; they are not imputed.
    """
    required = {"station_id", "timestamp"}
    missing = sorted(required - set(hourly_observations.columns))
    if missing:
        raise ValueError(f"Hourly observations are missing columns: {missing}")
    available_sources = [
        column for column in HOURLY_FEATURE_SOURCES.values()
        if column in hourly_observations.columns
    ]
    part, invalid_timestamp_count = _aggregate_hourly_chunk(
        hourly_observations, available_sources
    )
    result = _finish_hourly_aggregates(
        [part] if not part.empty else [], available_sources
    )
    result.attrs["invalid_timestamp_count"] = invalid_timestamp_count
    return result


def _calendar_features(
    station_frame: pd.DataFrame, *, include_target: bool = True
) -> pd.DataFrame:
    """Build calendar-day-aligned AQI predictors and optionally the offline target."""
    dates = pd.DatetimeIndex(station_frame["date"])
    calendar = pd.date_range(dates.min(), dates.max(), freq="D")
    calendar_aqi = station_frame.set_index("date")["aqi"].reindex(calendar)
    features = pd.DataFrame(index=calendar)

    for lag in AQI_LAGS:
        features[f"aqi_lag_{lag}d"] = calendar_aqi.shift(lag)
    features["aqi_current_day"] = calendar_aqi
    shifted_aqi = calendar_aqi.shift(1)
    for window in AQI_ROLLING_WINDOWS:
        features[f"aqi_rolling_mean_{window}d"] = shifted_aqi.rolling(
            window=window, min_periods=1
        ).mean()
    if include_target:
        features["aqi_next_day"] = calendar_aqi.shift(-1)
    return features.reindex(dates).reset_index(drop=True)


def build_features(
    daily_aqi: pd.DataFrame, hourly_observations: pd.DataFrame
) -> pd.DataFrame:
    """Build one row per station/date with strictly historical predictors.

    Current-day AQI is available at the 23:00 IST forecast origin. AQI lags
    and the target are matched by exact calendar dates. Rolling means cover
    the preceding 3 or 7 calendar dates, exclude the row's date, and average
    whatever valid AQI values exist in that window. Hourly pollutant and
    weather features are means from the forecast-origin date through 23:00 IST.
    """
    hourly_features = aggregate_hourly_features(hourly_observations)
    return _build_from_hourly_features(daily_aqi, hourly_features)


def build_predictor_features(
    daily_aqi: pd.DataFrame, hourly_observations: pd.DataFrame
) -> pd.DataFrame:
    """Build target-independent baseline predictors from daily AQI and hourly data."""
    hourly_features = aggregate_hourly_features(hourly_observations)
    return _build_from_hourly_features(
        daily_aqi, hourly_features, include_target=False
    )


def get_feature_names() -> list[str]:
    """Return predictor columns, excluding identifiers, target, and target status."""
    return [
        "aqi_current_day",
        *(f"aqi_lag_{lag}d" for lag in AQI_LAGS),
        *(f"aqi_rolling_mean_{window}d" for window in AQI_ROLLING_WINDOWS),
        *HOURLY_FEATURE_COLUMNS.values(),
        "month",
        "day_of_week",
        "day_of_year",
    ]


def _aggregate_hourly_parquet(
    input_path: Path, batch_size: int
) -> tuple[pd.DataFrame, int]:
    """Stream hourly Parquet batches into compact station/day summaries."""
    parquet = pq.ParquetFile(input_path)
    available_columns = set(parquet.schema_arrow.names)
    missing = sorted({"station_id", "timestamp"} - available_columns)
    if missing:
        raise ValueError(f"Hourly Parquet file is missing columns: {missing}")
    available_sources = [
        column for column in HOURLY_FEATURE_SOURCES.values()
        if column in available_columns
    ]
    selected_columns = ["station_id", "timestamp", *available_sources]
    parts: list[pd.DataFrame] = []
    invalid_timestamp_count = 0
    for batch_number, batch in enumerate(
        parquet.iter_batches(batch_size=batch_size, columns=selected_columns), start=1
    ):
        part, invalid_count = _aggregate_hourly_chunk(
            batch.to_pandas(), available_sources
        )
        if not part.empty:
            parts.append(part)
        invalid_timestamp_count += invalid_count
        if batch_number % 10 == 0:
            LOGGER.info("Aggregated %d hourly Parquet batches.", batch_number)
    return (
        _finish_hourly_aggregates(parts, available_sources),
        invalid_timestamp_count,
    )


def _temporary_path(destination: Path) -> Path:
    """Reserve a temporary sibling file for atomic output replacement."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent,
        delete=False,
    ) as temporary:
        return Path(temporary.name)


def build_dataset(
    daily_input: Path = DEFAULT_DAILY_INPUT,
    hourly_input: Path = DEFAULT_HOURLY_INPUT,
    output_path: Path = DEFAULT_OUTPUT,
    report_path: Path = DEFAULT_REPORT,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, object]:
    """Build the Parquet forecasting dataset and its quality/leakage report."""
    daily_input = Path(daily_input)
    hourly_input = Path(hourly_input)
    output_path = Path(output_path)
    report_path = Path(report_path)
    if batch_size < 1:
        raise ValueError("batch_size must be greater than zero.")
    for path in (daily_input, hourly_input):
        if not path.is_file():
            raise FileNotFoundError(f"Input dataset not found: {path}")

    daily = pd.read_parquet(daily_input, engine="pyarrow")
    hourly_features, invalid_timestamp_count = _aggregate_hourly_parquet(
        hourly_input, batch_size
    )
    # Reuse the same calendar/target assembly path as the in-memory builder.
    daily_features = _build_from_hourly_features(daily, hourly_features)
    feature_names = get_feature_names()
    valid_target_count = int(daily_features["aqi_next_day"].notna().sum())
    missing_target_count = len(daily_features) - valid_target_count
    station_counts = (
        daily_features.groupby("station_id", sort=True)
        .size()
        .astype(int)
        .to_dict()
    )
    missingness = {
        feature: {
            "missing_count": int(daily_features[feature].isna().sum()),
            "missing_fraction": float(daily_features[feature].isna().mean()),
        }
        for feature in feature_names
    }
    report: dict[str, object] = {
        "daily_input": str(daily_input),
        "hourly_input": str(hourly_input),
        "output": str(output_path),
        "total_rows": len(daily_features),
        "rows_with_valid_next_day_targets": valid_target_count,
        "rows_excluded_because_of_missing_targets": missing_target_count,
        "rows_excluded_from_supervised_training_because_of_missing_targets": (
            missing_target_count
        ),
        "missing_target_rows_retained": True,
        "feature_names": feature_names,
        "missingness_per_feature": missingness,
        "date_range": {
            "start": daily_features["date"].min().date().isoformat(),
            "end": daily_features["date"].max().date().isoformat(),
        },
        "unique_stations": len(station_counts),
        "rows_by_station_id": station_counts,
        "invalid_hourly_timestamps_skipped": invalid_timestamp_count,
        "leakage_checks": {
            "current_day_aqi_available_at_23_00_ist_forecast_origin": True,
            "current_day_aqi_is_separate_from_next_day_target": True,
            "aqi_lags_use_exact_prior_calendar_dates": True,
            "rolling_means_exclude_the_row_date": True,
            "target_uses_exact_next_calendar_date": True,
            "hourly_measurements_after_23_00_ist_excluded": True,
            "hourly_measurements_limited_to_forecast_origin_date": True,
            "target_day_pollutant_measurements_used_as_features": False,
            "missing_targets_imputed": False,
        },
        "methodology": {
            "prediction": "At 23:00 Asia/Kolkata on date D, predict AQI at 23:00 on D+1.",
            "aqi_current_day": (
                "AQI for the row's station and date D; available at the 23:00 IST "
                "forecast origin and distinct from the D+1 target."
            ),
            "aqi_lags": (
                "Exact calendar-date AQI values on D-1, D-2, D-3, and D-7; "
                "missing dates remain missing."
            ),
            "rolling_aqi": (
                "Means of available AQI values on D-3 through D-1 (3-day) and "
                "D-7 through D-1 (7-day); D is excluded and missing dates are not filled."
            ),
            "pollutant_and_weather_features": (
                "Means of hourly pollutant and weather readings from forecast-origin "
                "date D through 23:00 IST, inclusive; no D+1 measurements are used. "
                "Missing values are retained."
            ),
            "target_handling": (
                "Target is matched to the exact next calendar date. Rows with missing "
                "targets remain in the artifact with target_status=missing_next_day_target; "
                "the report counts them as excluded from supervised training."
            ),
        },
    }

    output_temp = _temporary_path(output_path)
    report_temp = _temporary_path(report_path)
    try:
        daily_features.to_parquet(output_temp, index=False, engine="pyarrow")
        with report_temp.open("w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        os.replace(output_temp, output_path)
        os.replace(report_temp, report_path)
    finally:
        output_temp.unlink(missing_ok=True)
        report_temp.unlink(missing_ok=True)
    LOGGER.info(
        "Wrote %d feature rows (%d with valid next-day targets) to %s.",
        len(daily_features),
        valid_target_count,
        output_path,
    )
    return report


def _build_from_hourly_features(
    daily_aqi: pd.DataFrame,
    hourly_features: pd.DataFrame,
    *,
    include_target: bool = True,
) -> pd.DataFrame:
    """Build final rows from pre-aggregated hourly daily features."""
    daily = _validate_daily_aqi(daily_aqi)
    if daily.empty:
        raise ValueError("Daily AQI data contains no rows.")
    feature_parts: list[pd.DataFrame] = []
    for _, station_frame in daily.groupby("station_id", sort=False):
        station_frame = station_frame.sort_values("date", kind="stable").reset_index(
            drop=True
        )
        calendar_features = _calendar_features(
            station_frame, include_target=include_target
        )
        result = station_frame.copy()
        for column in calendar_features:
            result[column] = calendar_features[column].to_numpy()
        feature_parts.append(result)

    features = pd.concat(feature_parts, ignore_index=True).merge(
        hourly_features,
        on=["station_id", "date"],
        how="left",
        validate="one_to_one",
        sort=False,
    )
    features["month"] = features["date"].dt.month.astype("int8")
    features["day_of_week"] = features["date"].dt.day_of_week.astype("int8")
    features["day_of_year"] = features["date"].dt.day_of_year.astype("int16")
    output_columns = [*IDENTITY_COLUMNS, *get_feature_names()]
    if include_target:
        features["target_status"] = np.where(
            features["aqi_next_day"].notna(), "valid", "missing_next_day_target"
        )
        output_columns.extend(["aqi_next_day", "target_status"])
    return features[output_columns].sort_values(
        ["station_id", "date"], kind="stable"
    ).reset_index(drop=True)


def main() -> None:
    """Run feature engineering from the project root or any working directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daily-input", type=Path, default=DEFAULT_DAILY_INPUT)
    parser.add_argument("--hourly-input", type=Path, default=DEFAULT_HOURLY_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    build_dataset(
        daily_input=args.daily_input,
        hourly_input=args.hourly_input,
        output_path=args.output,
        report_path=args.report,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
