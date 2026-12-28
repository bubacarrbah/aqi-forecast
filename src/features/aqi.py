"""Calculate CPCB National AQI sub-indices and daily station-level AQI."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "hourly_observations.parquet"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "daily_station_aqi.parquet"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "aqi_calculation_report.json"
DEFAULT_BATCH_SIZE = 100_000
INDIA_TIMEZONE = "Asia/Kolkata"
DAILY_CUTOFF = pd.Timedelta(hours=23)
MINIMUM_24H_DATA_HOURS = 16

# Concentration and AQI endpoints transcribed from CPCB Final Report on AQI,
# Table 3.11 (page 35). The final Severe category is open-ended in that table;
# values above its lower endpoint are capped at the table's maximum AQI of 500.
POLLUTANTS: dict[str, dict[str, object]] = {
    "PM2.5": {
        "column": "PM2.5 (µg/m³)",
        "averaging_hours": 24,
        "concentration_breakpoints": (0.0, 30.0, 60.0, 90.0, 120.0, 250.0),
        "index_breakpoints": (0.0, 50.0, 100.0, 200.0, 300.0, 400.0),
        "sub_index_column": "pm25_sub_index",
        "average_column": "pm25_24h_average",
    },
    "PM10": {
        "column": "PM10 (µg/m³)",
        "averaging_hours": 24,
        "concentration_breakpoints": (0.0, 50.0, 100.0, 250.0, 350.0, 430.0),
        "index_breakpoints": (0.0, 50.0, 100.0, 200.0, 300.0, 400.0),
        "sub_index_column": "pm10_sub_index",
        "average_column": "pm10_24h_average",
    },
    "NO2": {
        "column": "NO2 (µg/m³)",
        "averaging_hours": 24,
        "concentration_breakpoints": (0.0, 40.0, 80.0, 180.0, 280.0, 400.0),
        "index_breakpoints": (0.0, 50.0, 100.0, 200.0, 300.0, 400.0),
        "sub_index_column": "no2_sub_index",
        "average_column": "no2_24h_average",
    },
    "SO2": {
        "column": "SO2 (µg/m³)",
        "averaging_hours": 24,
        "concentration_breakpoints": (0.0, 40.0, 80.0, 380.0, 800.0, 1600.0),
        "index_breakpoints": (0.0, 50.0, 100.0, 200.0, 300.0, 400.0),
        "sub_index_column": "so2_sub_index",
        "average_column": "so2_24h_average",
    },
    "CO": {
        "column": "CO (mg/m³)",
        "averaging_hours": 8,
        "concentration_breakpoints": (0.0, 1.0, 2.0, 10.0, 17.0, 34.0),
        "index_breakpoints": (0.0, 50.0, 100.0, 200.0, 300.0, 400.0),
        "sub_index_column": "co_sub_index",
        "average_column": "co_8h_average",
    },
    "O3": {
        "column": "Ozone (µg/m³)",
        "averaging_hours": 8,
        "concentration_breakpoints": (0.0, 50.0, 100.0, 168.0, 208.0, 748.0),
        "index_breakpoints": (0.0, 50.0, 100.0, 200.0, 300.0, 400.0),
        "sub_index_column": "ozone_sub_index",
        "average_column": "ozone_8h_average",
    },
    "NH3": {
        "column": "NH3 (µg/m³)",
        "averaging_hours": 24,
        "concentration_breakpoints": (0.0, 200.0, 400.0, 800.0, 1200.0, 1800.0),
        "index_breakpoints": (0.0, 50.0, 100.0, 200.0, 300.0, 400.0),
        "sub_index_column": "nh3_sub_index",
        "average_column": "nh3_24h_average",
    },
}
PARTICULATE_POLLUTANTS = ("PM2.5", "PM10")
SUB_INDEX_COLUMNS = {
    pollutant: str(definition["sub_index_column"])
    for pollutant, definition in POLLUTANTS.items()
}
POLLUTANT_ALIASES = {
    "pm2.5": "PM2.5",
    "pm25": "PM2.5",
    "pm10": "PM10",
    "no2": "NO2",
    "so2": "SO2",
    "co": "CO",
    "o3": "O3",
    "ozone": "O3",
    "nh3": "NH3",
}
REQUIRED_COLUMNS = [
    "station_id",
    "station_name",
    "agency",
    "timestamp",
    *(str(definition["column"]) for definition in POLLUTANTS.values()),
]
CPCB_REPORT_URL = (
    "https://oldwebsite.cpcb.gov.in/displaypdf.php?id="
    "bmF0aW9uYWwtYWlyLXF1YWxpdHktaW5kZXgvRklOQUwtUkVQT1JUX0FRSV8ucGRm"
)
CPCB_CALCULATION_GUIDE_URL = (
    "https://airquality.cpcb.gov.in/ccr_docs/How_AQI_Calculated.pdf"
)


def _normalize_pollutant(pollutant: str) -> str:
    """Resolve a pollutant name or alias to its CPCB table entry."""
    try:
        return POLLUTANT_ALIASES[pollutant.strip().casefold()]
    except (AttributeError, KeyError) as error:
        raise ValueError(f"Unsupported CPCB AQI pollutant: {pollutant!r}") from error


def calculate_sub_index(pollutant: str, concentration: object) -> float:
    """Interpolate a CPCB sub-index; return NaN for invalid concentrations.

    Concentrations above the last published finite breakpoint fall in the
    open-ended Severe band and are capped at AQI 500. Negative, missing,
    non-numeric, and infinite concentrations do not produce a sub-index.
    """
    canonical = _normalize_pollutant(pollutant)
    try:
        value = float(concentration)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return math.nan
    if not math.isfinite(value) or value < 0:
        return math.nan

    definition = POLLUTANTS[canonical]
    concentrations = definition["concentration_breakpoints"]
    indices = definition["index_breakpoints"]
    assert isinstance(concentrations, tuple)
    assert isinstance(indices, tuple)
    if value > concentrations[-1]:
        return 500.0

    for position in range(1, len(concentrations)):
        lower_concentration = float(concentrations[position - 1])
        upper_concentration = float(concentrations[position])
        if value <= upper_concentration:
            lower_index = float(indices[position - 1])
            upper_index = float(indices[position])
            return lower_index + (
                (upper_index - lower_index)
                * (value - lower_concentration)
                / (upper_concentration - lower_concentration)
            )
    return 0.0


def _numeric_measurements(frame: pd.DataFrame) -> pd.DataFrame:
    """Coerce supported concentrations to numeric and invalidate negative values."""
    numeric = frame.copy()
    for definition in POLLUTANTS.values():
        column = str(definition["column"])
        values = pd.to_numeric(numeric[column], errors="coerce").astype("float64")
        numeric[column] = values.where(np.isfinite(values) & (values >= 0))
    return numeric


def _calculate_station_hourly(station_frame: pd.DataFrame) -> pd.DataFrame:
    """Compute trailing pollutant concentrations and sub-indices per station."""
    frame = station_frame.sort_values("timestamp", kind="stable").copy()
    numeric = _numeric_measurements(frame)
    indexed = numeric.set_index("timestamp")
    for pollutant, definition in POLLUTANTS.items():
        source_column = str(definition["column"])
        average_column = str(definition["average_column"])
        averaging_hours = int(definition["averaging_hours"])
        concentration = indexed[source_column]
        trailing_24h_count = (
            concentration.rolling("24h", closed="right", min_periods=1).count()
        )
        if averaging_hours == 24:
            average = concentration.rolling(
                "24h", closed="right", min_periods=1
            ).mean()
            average = average.where(
                trailing_24h_count >= MINIMUM_24H_DATA_HOURS
            )
        else:
            average = concentration.rolling(
                "8h", closed="right", min_periods=1
            ).mean().where(trailing_24h_count >= MINIMUM_24H_DATA_HOURS)

        sub_index = average.map(lambda value: calculate_sub_index(pollutant, value))
        frame[average_column] = average.to_numpy()
        frame[str(definition["sub_index_column"])] = sub_index.to_numpy()

    sub_index_columns = list(SUB_INDEX_COLUMNS.values())
    frame["valid_pollutant_count"] = frame[sub_index_columns].notna().sum(axis=1)
    particulate_valid = frame[
        [SUB_INDEX_COLUMNS[pollutant] for pollutant in PARTICULATE_POLLUTANTS]
    ].notna().any(axis=1)
    aqi_valid = (frame["valid_pollutant_count"] >= 3) & particulate_valid
    frame["aqi"] = frame[sub_index_columns].max(axis=1, skipna=True).where(aqi_valid)
    frame["dominant_pollutant"] = pd.NA
    dominant_rows = frame.index[aqi_valid]
    if len(dominant_rows):
        dominant_values = frame.loc[dominant_rows, sub_index_columns].to_numpy()
        dominant_positions = np.nanargmax(dominant_values, axis=1)
        pollutant_order = list(POLLUTANTS)
        frame.loc[dominant_rows, "dominant_pollutant"] = [
            pollutant_order[position] for position in dominant_positions
        ]
    frame["aqi_status"] = np.where(aqi_valid, "valid", "insufficient_data")
    return frame


def calculate_hourly_aqi(hourly_observations: pd.DataFrame) -> pd.DataFrame:
    """Calculate point-in-time hourly sub-indices and AQI for supplied stations.

    Each record uses only its timestamp and prior observations. Twenty-four-hour
    pollutants need at least 16 valid observations in the trailing 24 hours.
    CO and O3 use a trailing eight-hour mean. CPCB's 16-hour sub-index
    completeness threshold is applied over the trailing 24 hours; its published
    guidance does not define a separate eight-sample threshold for that mean.
    """
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(hourly_observations.columns))
    if missing_columns:
        raise ValueError(f"Hourly observations are missing columns: {missing_columns}")
    frame = hourly_observations.copy()
    frame["station_id"] = frame["station_id"].astype("string")
    if frame["station_id"].isna().any():
        raise ValueError("station_id must not be missing.")
    timestamps = pd.to_datetime(frame["timestamp"], errors="coerce")
    if timestamps.dt.tz is None:
        timestamps = timestamps.dt.tz_localize(INDIA_TIMEZONE)
    else:
        timestamps = timestamps.dt.tz_convert(INDIA_TIMEZONE)
    frame["timestamp"] = timestamps
    invalid_timestamp_count = int(frame["timestamp"].isna().sum())
    if invalid_timestamp_count:
        LOGGER.warning("Ignoring %d rows with invalid timestamps.", invalid_timestamp_count)
        frame = frame.loc[frame["timestamp"].notna()].copy()
    if frame.empty:
        raise ValueError("No hourly observations have valid timestamps.")
    duplicate_count = int(frame.duplicated(["station_id", "timestamp"]).sum())
    if duplicate_count:
        raise ValueError(
            f"Found {duplicate_count} duplicate station/timestamp rows; resolve duplicates "
            "before calculating hourly rolling averages."
        )

    frames = [
        _calculate_station_hourly(group)
        for _, group in frame.groupby("station_id", sort=False, dropna=False)
    ]
    result = pd.concat(frames, ignore_index=True)
    result = result.sort_values(
        ["station_id", "timestamp"], kind="stable"
    ).reset_index(drop=True)
    result.attrs["invalid_timestamp_count"] = invalid_timestamp_count
    return result


def calculate_daily_station_aqi(hourly_observations: pd.DataFrame) -> pd.DataFrame:
    """Return one daily AQI row per station using the 23:00 IST cutoff.

    Select the latest available observation at or before 23:00 IST for that
    station and local date. Dates with no observations by the cutoff are omitted.
    """
    hourly = calculate_hourly_aqi(hourly_observations)
    hourly["date"] = hourly["timestamp"].dt.normalize()
    cutoff = hourly["date"] + DAILY_CUTOFF
    eligible = hourly.loc[hourly["timestamp"] <= cutoff].sort_values(
        ["station_id", "timestamp"], kind="stable"
    )
    daily = eligible.groupby(
        ["station_id", "date"], sort=False, as_index=False, group_keys=False
    ).tail(1)
    output_columns = [
        "date",
        "station_id",
        "station_name",
        "agency",
        "timestamp",
        *(SUB_INDEX_COLUMNS[pollutant] for pollutant in POLLUTANTS),
        "aqi",
        "dominant_pollutant",
        "valid_pollutant_count",
        "aqi_status",
    ]
    daily = daily[output_columns].rename(columns={"timestamp": "calculation_timestamp"})
    return daily.sort_values(
        ["station_id", "date"], kind="stable"
    ).reset_index(drop=True)


def _temporary_path(destination: Path) -> Path:
    """Reserve a temporary sibling file for atomic output replacement."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
        delete=False,
    ) as temporary:
        return Path(temporary.name)


def _iter_station_frames(
    parquet_path: Path, batch_size: int
) -> Iterator[pd.DataFrame]:
    """Yield one station's observations at a time from sorted Parquet batches."""
    parquet_file = pq.ParquetFile(parquet_path)
    required = set(REQUIRED_COLUMNS)
    available = set(parquet_file.schema_arrow.names)
    missing = sorted(required - available)
    if missing:
        raise ValueError(f"Hourly Parquet file is missing columns: {missing}")

    current_station: str | None = None
    current_parts: list[pd.DataFrame] = []
    completed_stations: set[str] = set()
    for batch in parquet_file.iter_batches(
        batch_size=batch_size, columns=REQUIRED_COLUMNS
    ):
        frame = batch.to_pandas()
        frame["station_id"] = frame["station_id"].astype("string")
        if frame["station_id"].isna().any():
            raise ValueError("Hourly Parquet file contains a missing station_id.")
        for station_id, group in frame.groupby("station_id", sort=False):
            station_key = str(station_id)
            if current_station != station_key:
                if current_station is not None:
                    completed_stations.add(current_station)
                    yield pd.concat(current_parts, ignore_index=True)
                if station_key in completed_stations:
                    raise ValueError(
                        "Hourly Parquet rows are not contiguous by station_id; "
                        f"station {station_key} appeared more than once."
                    )
                current_station = station_key
                current_parts = []
            current_parts.append(group.copy())
    if current_station is not None:
        yield pd.concat(current_parts, ignore_index=True)


def _quality_counts(
    frame: pd.DataFrame,
) -> tuple[Counter[str], Counter[str], Counter[str], Counter[str]]:
    """Count missing, invalid-numeric, negative, and non-finite values."""
    missing_counts: Counter[str] = Counter()
    invalid_counts: Counter[str] = Counter()
    negative_counts: Counter[str] = Counter()
    non_finite_counts: Counter[str] = Counter()
    for pollutant, definition in POLLUTANTS.items():
        column = str(definition["column"])
        original = frame[column]
        numeric = pd.to_numeric(original, errors="coerce")
        missing_counts[pollutant] += int(original.isna().sum())
        invalid_counts[pollutant] += int((original.notna() & numeric.isna()).sum())
        negative_counts[pollutant] += int((numeric < 0).sum())
        non_finite_counts[pollutant] += int(
            (numeric.notna() & ~np.isfinite(numeric)).sum()
        )
    return missing_counts, invalid_counts, negative_counts, non_finite_counts


def calculate_dataset(
    input_path: Path = DEFAULT_INPUT,
    output_path: Path = DEFAULT_OUTPUT,
    report_path: Path = DEFAULT_REPORT,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, object]:
    """Create the daily Parquet dataset and JSON methodology/quality report."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    report_path = Path(report_path)
    if batch_size < 1:
        raise ValueError("batch_size must be greater than zero.")
    if not input_path.is_file():
        raise FileNotFoundError(f"Hourly dataset not found: {input_path}")

    daily_parts: list[pd.DataFrame] = []
    missing_counts: Counter[str] = Counter()
    invalid_numeric_counts: Counter[str] = Counter()
    negative_counts: Counter[str] = Counter()
    non_finite_counts: Counter[str] = Counter()
    invalid_timestamp_count = 0
    duplicate_count = 0
    input_rows = 0
    station_ids: set[str] = set()
    for station_frame in _iter_station_frames(input_path, batch_size):
        station_ids.update(station_frame["station_id"].dropna().astype(str).unique())
        input_rows += len(station_frame)
        missing, invalid, negative, non_finite = _quality_counts(station_frame)
        missing_counts.update(missing)
        invalid_numeric_counts.update(invalid)
        negative_counts.update(negative)
        non_finite_counts.update(non_finite)
        timestamps = pd.to_datetime(station_frame["timestamp"], errors="coerce")
        invalid_timestamp_count += int(timestamps.isna().sum())
        duplicate_count += int(
            station_frame.assign(timestamp=timestamps).duplicated(
                ["station_id", "timestamp"]
            ).sum()
        )
        if duplicate_count:
            raise ValueError(
                f"Found {duplicate_count} duplicate station/timestamp rows; "
                "resolve duplicates before calculating hourly rolling averages."
            )
        daily_parts.append(calculate_daily_station_aqi(station_frame))
        LOGGER.info(
            "Calculated daily AQI for station %s (%d hourly observations).",
            station_frame["station_id"].iloc[0],
            len(station_frame),
        )

    if not daily_parts:
        raise ValueError("Hourly Parquet file contains no station observations.")
    daily = pd.concat(daily_parts, ignore_index=True).sort_values(
        ["station_id", "date"], kind="stable"
    ).reset_index(drop=True)

    valid_status_counts = Counter(daily["aqi_status"])
    per_year_counts = Counter(daily["date"].dt.year.astype(str))
    per_station_counts = Counter(daily["station_id"].astype(str))
    report: dict[str, object] = {
        "source": str(input_path),
        "output": str(output_path),
        "daily_rows": len(daily),
        "hourly_rows_read": input_rows,
        "unique_station_ids": sorted(station_ids, key=int),
        "unique_stations": len(station_ids),
        "date_range": {
            "start": daily["date"].min().date().isoformat(),
            "end": daily["date"].max().date().isoformat(),
        },
        "valid_aqi_days": valid_status_counts["valid"],
        "insufficient_data_days": valid_status_counts["insufficient_data"],
        "invalid_timestamp_rows": invalid_timestamp_count,
        "duplicate_station_timestamp_rows": duplicate_count,
        "missing_measurement_counts": {
            pollutant: missing_counts[pollutant] for pollutant in POLLUTANTS
        },
        "invalid_numeric_conversion_counts": {
            pollutant: invalid_numeric_counts[pollutant] for pollutant in POLLUTANTS
        },
        "negative_concentration_counts": {
            pollutant: negative_counts[pollutant] for pollutant in POLLUTANTS
        },
        "non_finite_concentration_counts": {
            pollutant: non_finite_counts[pollutant] for pollutant in POLLUTANTS
        },
        "daily_rows_by_year": dict(sorted(per_year_counts.items())),
        "daily_rows_by_station_id": dict(
            sorted(per_station_counts.items(), key=lambda item: int(item[0]))
        ),
        "methodology": {
            "standard": "CPCB National Air Quality Index",
            "breakpoint_reference": {
                "title": "CPCB Final Report on AQI",
                "table": "Table 3.11, Breakpoints for AQI Scale 0-500",
                "page": 35,
                "url": CPCB_REPORT_URL,
            },
            "calculation_reference": {
                "title": "CPCB How is AQI calculated?",
                "url": CPCB_CALCULATION_GUIDE_URL,
                "guidance": [
                    "24-hour average for PM2.5, PM10, NO2, SO2, and NH3.",
                    "8-hour average for CO and O3.",
                    "At least 16 hours of data are necessary for a pollutant sub-index.",
                    "The guidance does not state a separate eight-sample completeness threshold for CO/O3.",
                    "AQI needs at least three pollutant sub-indices, including PM2.5 or PM10.",
                    "AQI is the worst (maximum) valid pollutant sub-index.",
                ],
            },
            "pollutants": {
                pollutant: {
                    "source_column": definition["column"],
                    "averaging_hours": definition["averaging_hours"],
                    "concentration_breakpoints": list(
                        definition["concentration_breakpoints"]  # type: ignore[arg-type]
                    ),
                    "index_breakpoints": list(
                        definition["index_breakpoints"]  # type: ignore[arg-type]
                    ),
                }
                for pollutant, definition in POLLUTANTS.items()
            },
            "index_categories": {
                "Good": [0, 50],
                "Satisfactory": [51, 100],
                "Moderate": [101, 200],
                "Poor": [201, 300],
                "Very Poor": [301, 400],
                "Severe": [401, 500],
            },
            "sub_index_formula": (
                "ILO + ((IHI - ILO) / (BHI - BLO)) * (concentration - BLO)"
            ),
            "completeness_decisions": {
                "rolling_windows": "Trailing, right-closed time windows ending at each timestamp; no future values.",
                "24_hour_pollutants": "At least 16 valid non-negative hourly values in the trailing 24-hour window.",
                "8_hour_pollutants": (
                    "Use the mean of available valid observations in the trailing 8-hour "
                    "window; calculate a sub-index only when at least 16 valid observations "
                    "occur in the trailing 24-hour window. CPCB guidance states the "
                    "16-hour sub-index minimum but no separate 8-of-8 requirement."
                ),
            },
            "open_ended_severe_band": (
                "CPCB Table 3.11 defines a lower severe threshold followed by '+', "
                "without a finite upper concentration breakpoint. Concentrations above "
                "that final breakpoint are assigned the published scale maximum, AQI 500."
            ),
            "daily_rollup": {
                "cutoff_time": "23:00",
                "timezone": INDIA_TIMEZONE,
                "selection": "Latest available hourly AQI at or before the cutoff per station and local date.",
                "missing_cutoff": "Omit a station-date with no observation at or before 23:00 IST.",
                "source_timestamp_handling": (
                    "Interpret timezone-naive source timestamps as Asia/Kolkata; "
                    "convert timezone-aware timestamps to Asia/Kolkata."
                ),
            },
            "dominant_pollutant_ties": (
                "For tied maximum sub-indices, select the first in the documented pollutant order."
            ),
            "pollutant_order": list(POLLUTANTS),
            "negative_or_nonfinite_concentrations": (
                "Excluded from rolling averages and reported as invalid concentration values."
            ),
            "missing_values": "Not imputed.",
            "duplicates": "Duplicate station/timestamp rows cause an explicit error; none are discarded.",
            "outlier_handling": "No automatic outlier removal.",
            "rounding": "Sub-indices and overall AQI are retained as interpolated numeric values without rounding.",
        },
    }

    output_temp = _temporary_path(output_path)
    report_temp = _temporary_path(report_path)
    try:
        daily.to_parquet(output_temp, index=False, engine="pyarrow")
        with report_temp.open("w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        os.replace(output_temp, output_path)
        os.replace(report_temp, report_path)
    finally:
        output_temp.unlink(missing_ok=True)
        report_temp.unlink(missing_ok=True)

    LOGGER.info(
        "Wrote %d daily station rows to %s; methodology report: %s",
        len(daily),
        output_path,
        report_path,
    )
    return report


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Calculate CPCB AQI from hourly station observations."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be greater than zero.")
    return args


def main() -> int:
    """Run the AQI calculation pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args()
    try:
        calculate_dataset(
            input_path=args.input,
            output_path=args.output,
            report_path=args.report,
            batch_size=args.batch_size,
        )
    except (OSError, ValueError, pa.ArrowException) as error:
        LOGGER.error("AQI calculation failed: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
