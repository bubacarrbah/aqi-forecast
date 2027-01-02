"""Validation and request preparation for uploaded hourly CSV observations."""

from __future__ import annotations

import csv
import hashlib
import io
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from src.dashboard.config import (
    INDIA_TIMEZONE,
    MAX_API_OBSERVATIONS,
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_ROWS,
)


METADATA_COLUMNS = ("station_id", "station_name", "agency", "timestamp")
POLLUTANT_COLUMNS = (
    "PM2.5 (µg/m³)",
    "PM10 (µg/m³)",
    "NO2 (µg/m³)",
    "SO2 (µg/m³)",
    "CO (mg/m³)",
    "Ozone (µg/m³)",
    "NH3 (µg/m³)",
)
ENVIRONMENTAL_COLUMNS = ("AT (°C)", "RH (%)", "WS (m/s)")
CSV_REQUIRED_COLUMNS = (*METADATA_COLUMNS, *POLLUTANT_COLUMNS)
API_COLUMNS = (*CSV_REQUIRED_COLUMNS, *ENVIRONMENTAL_COLUMNS)
SOURCE_TIMESTAMP_HEADER = "Timestamp"
KNOWN_UNUSED_CPCB_COLUMNS = frozenset(
    {
        "NO (µg/m³)",
        "NOx (ppb)",
        "Benzene (µg/m³)",
        "Toluene (µg/m³)",
        "Xylene (µg/m³)",
        "O Xylene (µg/m³)",
        "Eth-Benzene (µg/m³)",
        "MP-Xylene (µg/m³)",
        "WD (deg)",
        "RF (mm)",
        "TOT-RF (mm)",
        "SR (W/mt2)",
        "BP (mmHg)",
        "VWS (m/s)",
    }
)


class CSVValidationError(ValueError):
    """A user-correctable error in the uploaded hourly observations."""


@dataclass(frozen=True)
class UploadedDataset:
    frame: pd.DataFrame
    filename: str
    sha256: str
    size_bytes: int
    ignored_columns: tuple[str, ...]


def validate_uploaded_csv(
    content: bytes,
    filename: str,
    *,
    ignore_known_unused_columns: bool = False,
    max_upload_bytes: int = MAX_UPLOAD_BYTES,
    max_rows: int = MAX_UPLOAD_ROWS,
) -> UploadedDataset:
    """Parse and validate project-compatible CSV observations without imputation."""
    if not content or not content.strip():
        raise CSVValidationError("The uploaded CSV is empty.")
    if len(content) > max_upload_bytes:
        limit_mb = max_upload_bytes / (1024 * 1024)
        raise CSVValidationError(f"Upload exceeds the {limit_mb:.0f} MiB file limit.")

    try:
        header_stream = io.TextIOWrapper(
            io.BytesIO(content), encoding="utf-8-sig", newline=""
        )
        headers = next(csv.reader(header_stream), [])
        header_stream.detach()
    except (UnicodeDecodeError, csv.Error) as error:
        raise CSVValidationError("The CSV must be valid UTF-8 text.") from error
    if not headers:
        raise CSVValidationError("The uploaded CSV has no header row.")
    if len(headers) != len(set(headers)):
        raise CSVValidationError("The CSV contains duplicate column names.")

    normalized_headers = ["timestamp" if name == SOURCE_TIMESTAMP_HEADER else name for name in headers]
    if len(normalized_headers) != len(set(normalized_headers)):
        raise CSVValidationError(
            "The CSV contains both 'Timestamp' and 'timestamp'; keep only one."
        )
    if SOURCE_TIMESTAMP_HEADER in headers:
        timestamp_notice = (
            "Mapped the source header 'Timestamp' to the API field 'timestamp'."
        )
    else:
        timestamp_notice = None

    missing_columns = sorted(set(CSV_REQUIRED_COLUMNS) - set(normalized_headers))
    if missing_columns:
        raise CSVValidationError(
            "Missing required columns: " + ", ".join(missing_columns)
        )
    extra_columns = sorted(set(normalized_headers) - set(API_COLUMNS))
    ignored_columns: tuple[str, ...] = ()
    if extra_columns:
        known_unused = set(extra_columns) & KNOWN_UNUSED_CPCB_COLUMNS
        unknown = set(extra_columns) - KNOWN_UNUSED_CPCB_COLUMNS
        if unknown or not ignore_known_unused_columns:
            names = ", ".join(sorted(unknown or known_unused))
            if unknown:
                raise CSVValidationError(
                    "Unsupported measurement or metadata columns: "
                    f"{names}. Use only the documented API columns."
                )
            raise CSVValidationError(
                "The CSV has CPCB source fields not accepted by this model: "
                f"{names}. Explicitly choose to omit these known unused fields."
            )
        ignored_columns = tuple(sorted(known_unused))

    try:
        frame = pd.read_csv(
            io.BytesIO(content),
            encoding="utf-8-sig",
            dtype="string",
            keep_default_na=False,
            nrows=max_rows + 1,
        )
    except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as error:
        raise CSVValidationError(f"Could not read the uploaded CSV: {error}") from error
    if len(frame) > max_rows:
        raise CSVValidationError(
            f"The CSV contains more than {max_rows:,} rows; upload a smaller date range."
        )
    frame = frame.rename(
        columns={SOURCE_TIMESTAMP_HEADER: "timestamp"}
    )
    frame = frame.loc[:, [column for column in normalized_headers if column in API_COLUMNS]]
    if frame.empty:
        raise CSVValidationError("The CSV contains no observation rows.")

    for column in ("station_id", "station_name", "agency"):
        values = frame[column].astype("string")
        blank = values.isna() | values.str.strip().eq("")
        if blank.any():
            raise CSVValidationError(
                f"Column '{column}' contains {int(blank.sum())} blank value(s)."
            )
        frame[column] = values

    timestamps = frame["timestamp"].map(_parse_timestamp_to_ist)
    invalid_timestamps = timestamps.isna()
    if invalid_timestamps.any():
        sample_rows = (timestamps.index[invalid_timestamps][:5] + 2).tolist()
        raise CSVValidationError(
            f"Found {int(invalid_timestamps.sum())} invalid timestamp(s), "
            f"for example CSV row(s) {sample_rows}."
        )
    frame["timestamp"] = pd.Series(
        pd.DatetimeIndex(timestamps.tolist()), index=frame.index
    )

    for column in (*POLLUTANT_COLUMNS, *ENVIRONMENTAL_COLUMNS):
        if column not in frame.columns:
            frame[column] = np.nan
            continue
        raw = frame[column].astype("string")
        missing = raw.isna() | raw.str.strip().eq("")
        numeric = pd.to_numeric(raw.mask(missing), errors="coerce")
        invalid = ~missing & numeric.isna()
        non_finite = numeric.notna() & ~np.isfinite(numeric.astype("float64"))
        if invalid.any() or non_finite.any():
            raise CSVValidationError(
                f"Column '{column}' has {int(invalid.sum())} invalid and "
                f"{int(non_finite.sum())} non-finite numeric value(s)."
            )
        frame[column] = numeric.astype("float64")

    duplicates = frame.duplicated(["station_id", "timestamp"], keep=False)
    if duplicates.any():
        examples = (
            frame.loc[duplicates, ["station_id", "timestamp"]]
            .drop_duplicates()
            .head(3)
            .assign(timestamp=lambda rows: rows["timestamp"].map(lambda value: value.isoformat()))
            .to_dict("records")
        )
        raise CSVValidationError(
            f"Found {int(duplicates.sum())} duplicate station/timestamp rows. "
            f"Examples: {examples}"
        )

    frame = frame.loc[:, list(API_COLUMNS)].sort_values(
        ["station_id", "timestamp"], kind="stable"
    ).reset_index(drop=True)
    frame.attrs["timestamp_header_mapping"] = timestamp_notice
    return UploadedDataset(
        frame=frame,
        filename=filename,
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        ignored_columns=ignored_columns,
    )


def available_forecast_dates(frame: pd.DataFrame) -> list[date]:
    """List local dates with at least one uploaded observation."""
    if frame.empty:
        return []
    return sorted(frame["timestamp"].dt.date.unique().tolist())


def prepare_prediction_payload(
    dataset: UploadedDataset,
    forecast_date: date,
    *,
    max_api_observations: int = MAX_API_OBSERVATIONS,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Select only D-8 23:00 through D 23:00 IST and serialize API request rows.

    The historical window includes the prior-day context needed for the live
    builder's D-7 rolling features and CPCB trailing 24-hour warm-up checks.
    Later dates and post-cutoff observations are excluded before the HTTP call.
    """
    frame = dataset.frame
    day_start = pd.Timestamp(f"{forecast_date.isoformat()} 00:00", tz=INDIA_TIMEZONE)
    cutoff = day_start + pd.Timedelta(hours=23)
    earliest_context = day_start - pd.Timedelta(days=8) + pd.Timedelta(hours=23)
    local_dates = frame["timestamp"].dt.normalize()
    in_range = (frame["timestamp"] >= earliest_context) & (frame["timestamp"] <= cutoff)
    selected = frame.loc[in_range].copy()
    current_day = selected.loc[local_dates.loc[selected.index] == day_start]
    historical = selected.loc[local_dates.loc[selected.index] < day_start]
    excluded_future_or_out_of_window = int((~in_range).sum())

    if current_day.empty:
        raise CSVValidationError(
            "No observations are available by 23:00 IST on the selected forecast date."
        )
    total = len(historical) + len(current_day)
    if total > max_api_observations:
        raise CSVValidationError(
            f"The selected forecast context has {total:,} rows, above the API limit "
            f"of {max_api_observations:,}. Reduce stations or the uploaded interval."
        )

    def records(part: pd.DataFrame) -> list[dict[str, Any]]:
        output = []
        for row in part.to_dict(orient="records"):
            converted = {
                column: _json_scalar(value) for column, value in row.items()
            }
            converted["timestamp"] = row["timestamp"].isoformat()
            output.append(converted)
        return output

    context_days_present = int(
        frame.loc[
            (frame["timestamp"] >= day_start - pd.Timedelta(days=7))
            & (frame["timestamp"] < day_start),
            "timestamp",
        ].dt.normalize().nunique()
    )
    return (
        {
            "forecast_date": forecast_date.isoformat(),
            "historical_hourly_observations": records(historical),
            "latest_hourly_observations": records(current_day),
        },
        {
            "historical_context_dates_present": context_days_present,
            "observations_excluded_outside_request_window": excluded_future_or_out_of_window,
            "observations_submitted": total,
        },
    )


def dataset_quality_summary(frame: pd.DataFrame) -> dict[str, Any]:
    """Summarize measured coverage and missingness for a validated upload."""
    timestamps = frame["timestamp"]
    measurement_columns = (*POLLUTANT_COLUMNS, *ENVIRONMENTAL_COLUMNS)
    missingness = {
        column: int(frame[column].isna().sum()) for column in measurement_columns
    }
    invalid_measurements = {
        column: (
            int((frame[column] < 0).sum())
            if column in POLLUTANT_COLUMNS
            else 0
        )
        for column in measurement_columns
    }
    return {
        "rows": len(frame),
        "station_count": int(frame["station_id"].nunique()),
        "station_ids": sorted(frame["station_id"].unique().tolist()),
        "start": timestamps.min(),
        "end": timestamps.max(),
        "missingness": missingness,
        "invalid_measurements": invalid_measurements,
        "duplicate_rows_rejected": 0,
    }


def _parse_timestamp_to_ist(value: object) -> pd.Timestamp | pd.NaT:
    if value is None or pd.isna(value) or not str(value).strip():
        return pd.NaT
    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError):
        return pd.NaT
    if pd.isna(timestamp):
        return pd.NaT
    if timestamp.tzinfo is None:
        return timestamp.tz_localize(INDIA_TIMEZONE)
    return timestamp.tz_convert(INDIA_TIMEZONE)


def _json_scalar(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value
