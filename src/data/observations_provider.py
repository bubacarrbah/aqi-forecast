"""Cached access to the project's prepared CPCB hourly observations."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.features.build_live_features import INDIA_TIMEZONE


DEFAULT_OBSERVATIONS_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "processed" / "hourly_observations.parquet"
)
REQUIRED_COLUMNS = (
    "station_id",
    "station_name",
    "agency",
    "timestamp",
)


class ObservationsProviderError(RuntimeError):
    """Base error for observations dataset problems."""


class ObservationsDatasetUnavailableError(ObservationsProviderError):
    pass


class ObservationsSchemaError(ObservationsProviderError):
    pass


class ObservationsDataError(ObservationsProviderError):
    pass


@dataclass(frozen=True)
class DataStatus:
    available: bool
    path: str
    format: str
    observation_count: int
    station_count: int
    first_timestamp: str | None
    latest_timestamp: str | None
    freshness: str
    stale_warning: str | None
    missing_required_cells: int


class CPCBObservationsProvider:
    """Load a prepared CPCB file once and invalidate the cache when it changes."""

    def __init__(self, path: str | Path | None = None) -> None:
        configured = os.getenv("AQI_OBSERVATIONS_PATH")
        if path is not None:
            configured = str(path)
        self.path = self._resolve_path(
            Path(configured).expanduser() if configured else DEFAULT_OBSERVATIONS_PATH
        )
        self._frame: pd.DataFrame | None = None
        self._signature: tuple[int, int, int] | None = None
        self._metadata_frame: pd.DataFrame | None = None
        self._station_cache: dict[str, pd.DataFrame] = {}
        self._parquet_summary_cache: dict | None = None
        self._parquet_summary_signature: tuple[int, int, int] | None = None

    @staticmethod
    def _resolve_path(path: Path) -> Path:
        if path.is_dir():
            candidates = (
                path / "hourly_observations.parquet",
                path / "observations.parquet",
            )
            for candidate in candidates:
                if candidate.is_file():
                    return candidate
            csv_candidates = sorted(path.glob("*.csv"))
            if len(csv_candidates) == 1:
                return csv_candidates[0]
        return path

    def _current_signature(self) -> tuple[int, int, int]:
        if not self.path.is_file():
            raise ObservationsDatasetUnavailableError(
                f"Configured observations dataset is missing: {self.path}"
            )
        stat = self.path.stat()
        return (stat.st_mtime_ns, stat.st_size, stat.st_ctime_ns)

    def load(self, *, force: bool = False) -> pd.DataFrame:
        signature = self._current_signature()
        if not force and self._frame is not None and self._signature == signature:
            return self._frame.copy(deep=False)

        suffix = self.path.suffix.casefold()
        try:
            if suffix == ".parquet":
                frame = pd.read_parquet(self.path)
            elif suffix == ".csv":
                frame = pd.read_csv(self.path)
            else:
                raise ObservationsSchemaError(
                    f"Unsupported observations dataset format: {suffix or 'no extension'}"
                )
        except ObservationsProviderError:
            raise
        except (OSError, ValueError, ImportError) as error:
            raise ObservationsDatasetUnavailableError(
                f"Could not read observations dataset: {self.path}"
            ) from error

        if not isinstance(frame, pd.DataFrame):
            raise ObservationsDataError("Observations source did not produce a table.")
        missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
        if missing:
            raise ObservationsSchemaError(
                f"Observations dataset is missing required columns: {missing}"
            )
        if frame.empty:
            raise ObservationsDataError("Observations dataset is empty.")
        frame = frame.copy()
        timestamps = pd.to_datetime(frame["timestamp"], errors="coerce")
        if getattr(timestamps.dt, "tz", None) is None:
            timestamps = timestamps.dt.tz_localize(
                INDIA_TIMEZONE, nonexistent="shift_forward", ambiguous="NaT"
            )
        else:
            timestamps = timestamps.dt.tz_convert(INDIA_TIMEZONE)
        invalid = timestamps.isna()
        if invalid.any():
            raise ObservationsDataError(
                f"Observations dataset contains {int(invalid.sum())} invalid timestamps."
            )
        frame["timestamp"] = timestamps
        for column in ("station_id", "station_name", "agency"):
            frame[column] = frame[column].astype("string")
        invalid_station = frame["station_id"].isna() | frame["station_id"].str.strip().eq("")
        if invalid_station.any():
            raise ObservationsDataError(
                f"Observations dataset contains {int(invalid_station.sum())} blank station IDs."
            )
        frame["station_id"] = frame["station_id"].str.strip()
        duplicates = frame.duplicated(["station_id", "timestamp"], keep=False)
        if duplicates.any():
            raise ObservationsDataError(
                f"Observations dataset contains {int(duplicates.sum())} duplicate station/timestamp rows."
            )
        for column in ("station_name", "agency"):
            frame[column] = frame[column].where(frame[column].str.strip().ne(""), pd.NA)

        self._frame = frame
        self._signature = signature
        return frame.copy(deep=False)

    def _load_metadata(self) -> pd.DataFrame:
        signature = self._current_signature()
        if (
            self._metadata_frame is not None
            and getattr(self, "_metadata_signature", None) == signature
        ):
            return self._metadata_frame.copy(deep=False)
        columns = ["station_id", "station_name", "agency", "timestamp"]
        if self.path.suffix.casefold() == ".parquet":
            frame = pd.read_parquet(self.path, columns=columns)
        else:
            frame = pd.read_csv(self.path, usecols=columns)
        for column in ("station_id", "station_name", "agency"):
            frame[column] = frame[column].astype("string")
        timestamps = pd.to_datetime(frame["timestamp"], errors="coerce")
        if getattr(timestamps.dt, "tz", None) is None:
            timestamps = timestamps.dt.tz_localize(
                INDIA_TIMEZONE, nonexistent="shift_forward", ambiguous="NaT"
            )
        else:
            timestamps = timestamps.dt.tz_convert(INDIA_TIMEZONE)
        frame["timestamp"] = timestamps
        if frame["timestamp"].isna().any():
            raise ObservationsDataError(
                "Observations metadata contains invalid timestamps."
            )
        frame["station_id"] = frame["station_id"].str.strip()
        self._metadata_frame = frame
        self._metadata_signature = signature
        self._station_cache.clear()
        return frame.copy(deep=False)

    def _parquet_summary(self) -> dict | None:
        """Read compact dataset summaries from Parquet row-group statistics."""
        if self.path.suffix.casefold() != ".parquet":
            return None

        signature = self._current_signature()
        if (
            self._parquet_summary_cache is not None
            and self._parquet_summary_signature == signature
        ):
            return self._parquet_summary_cache

        try:
            import pyarrow.parquet as pq

            parquet = pq.ParquetFile(self.path)
            names = parquet.schema.names
            required = ("station_id", "station_name", "agency", "timestamp")

            if not all(name in names for name in required):
                raise ObservationsSchemaError(
                    f"Observations dataset is missing columns: "
                    f"{sorted(set(required) - set(names))}"
                )

            if parquet.metadata.num_rows == 0:
                raise ObservationsDataError("Observations dataset is empty.")

            indexes = {name: names.index(name) for name in required}
            stations = {}
            first_timestamp = None
            latest_timestamp = None
            missing_required_cells = 0

            for group_index in range(parquet.metadata.num_row_groups):
                group = parquet.metadata.row_group(group_index)
                stats = {
                    name: group.column(indexes[name]).statistics
                    for name in required
                }

                if any(value is None for value in stats.values()):
                    return None

                station_stats = stats["station_id"]
                name_stats = stats["station_name"]
                agency_stats = stats["agency"]
                timestamp_stats = stats["timestamp"]

                if (
                    station_stats.min != station_stats.max
                    or name_stats.min != name_stats.max
                    or agency_stats.min != agency_stats.max
                    or timestamp_stats.min is None
                    or timestamp_stats.max is None
                ):
                    return None

                station_id = str(station_stats.min).strip()
                if not station_id:
                    raise ObservationsDataError("Blank station ID in dataset.")

                group_first = pd.Timestamp(timestamp_stats.min)
                group_latest = pd.Timestamp(timestamp_stats.max)

                if group_first.tzinfo is None:
                    group_first = group_first.tz_localize(INDIA_TIMEZONE)
                    group_latest = group_latest.tz_localize(INDIA_TIMEZONE)
                else:
                    group_first = group_first.tz_convert(INDIA_TIMEZONE)
                    group_latest = group_latest.tz_convert(INDIA_TIMEZONE)

                first_timestamp = (
                    group_first if first_timestamp is None
                    else min(first_timestamp, group_first)
                )
                latest_timestamp = (
                    group_latest if latest_timestamp is None
                    else max(latest_timestamp, group_latest)
                )

                item = stations.setdefault(
                    station_id,
                    {
                        "station_id": station_id,
                        "station_name": str(name_stats.min).strip(),
                        "agency": str(agency_stats.min).strip(),
                        "latest": group_latest,
                        "observation_count": 0,
                    },
                )

                item["latest"] = max(item["latest"], group_latest)
                item["observation_count"] += group.num_rows

                missing_required_cells += sum(
                    int(value.null_count or 0) for value in stats.values()
                )

            rows = [
                {
                    "station_id": item["station_id"],
                    "station_name": item["station_name"] or f"Station {item['station_id']}",
                    "agency": item["agency"] or "CPCB",
                    "latest_observation_timestamp": item["latest"].isoformat(),
                    "observation_count": int(item["observation_count"]),
                }
                for item in stations.values()
            ]
            rows.sort(key=lambda row: (row["station_name"], row["station_id"]))

            summary = {
                "stations": rows,
                "observation_count": int(parquet.metadata.num_rows),
                "station_count": len(stations),
                "first_timestamp": first_timestamp.isoformat(),
                "latest_timestamp": latest_timestamp.isoformat(),
                "missing_required_cells": missing_required_cells,
            }

            self._parquet_summary_cache = summary
            self._parquet_summary_signature = signature
            return summary

        except (ImportError, OSError, ValueError):
            return None

    def refresh(self) -> pd.DataFrame:
        return self.load(force=True)

    def available_stations(self) -> list[dict[str, str]]:
        summary = self._parquet_summary()
        if summary is not None:
            return summary["stations"]

        frame = self._load_metadata()
        rows = []
        grouped = frame.groupby("station_id", sort=True)
        for station_id, station_frame in grouped:
            identity = station_frame.drop_duplicates("station_id").iloc[-1]
            latest = station_frame["timestamp"].max()
            rows.append(
                {
                    "station_id": str(station_id),
                    "station_name": (
                        str(identity["station_name"])
                        if pd.notna(identity["station_name"])
                        else f"Station {station_id}"
                    ),
                    "agency": (
                        str(identity["agency"])
                        if pd.notna(identity["agency"])
                        else "CPCB"
                    ),
                    "latest_observation_timestamp": (
                        latest.isoformat()
                        if not pd.isna(latest)
                        else None
                    ),
                    "observation_count": int(len(station_frame)),
                }
            )
        return sorted(rows, key=lambda row: (row["station_name"], row["station_id"]))

    def status(self) -> DataStatus:
        summary = self._parquet_summary()
        if summary is not None:
            latest = pd.Timestamp(summary["latest_timestamp"])
            now = pd.Timestamp.now(tz=INDIA_TIMEZONE)
            age_days = max(0.0, (now - latest).total_seconds() / 86400)
            stale = age_days > 2

            return DataStatus(
                available=True,
                path=str(self.path),
                format=self.path.suffix.lower().lstrip("."),
                observation_count=summary["observation_count"],
                station_count=summary["station_count"],
                first_timestamp=summary["first_timestamp"],
                latest_timestamp=summary["latest_timestamp"],
                freshness="historical" if stale else "recent",
                stale_warning=(
                    "Historical saved dataset: the newest observation is before the current date."
                    if stale else None
                ),
                missing_required_cells=summary["missing_required_cells"],
            )

        frame = self._load_metadata()
        latest = pd.Timestamp(frame["timestamp"].max())
        first = pd.Timestamp(frame["timestamp"].min())
        now = pd.Timestamp(datetime.now(tz=pd.Timestamp.now(tz=INDIA_TIMEZONE).tz))
        age_days = max(0.0, (now - latest).total_seconds() / 86400)
        stale = age_days > 2
        missing = int(frame[list(REQUIRED_COLUMNS)].isna().sum().sum())
        return DataStatus(
            available=True,
            path=str(self.path),
            format=self.path.suffix.lower().lstrip("."),
            observation_count=len(frame),
            station_count=int(frame["station_id"].nunique()),
            first_timestamp=first.isoformat(),
            latest_timestamp=latest.isoformat(),
            freshness="historical" if stale else "recent",
            stale_warning=(
                "Historical saved dataset: the newest observation is before the current date."
                if stale
                else None
            ),
            missing_required_cells=missing,
        )

    def station_observations(
        self,
        station_ids: Iterable[str],
    ) -> pd.DataFrame:
        ids = sorted({str(value).strip() for value in station_ids if str(value).strip()})
        if not ids:
            return pd.DataFrame()
        if len(ids) == 1:
            station_id = ids[0]
            signature = self._current_signature()
            if getattr(self, "_station_signature", None) != signature:
                self._station_cache.clear()
                self._station_signature = signature
            if station_id not in self._station_cache:
                if self.path.suffix.casefold() == ".parquet":
                    requested_columns = [
                        "station_id",
                        "station_name",
                        "agency",
                        "timestamp",
                        "PM2.5 (µg/m³)",
                        "PM10 (µg/m³)",
                        "NO2 (µg/m³)",
                        "SO2 (µg/m³)",
                        "CO (mg/m³)",
                        "Ozone (µg/m³)",
                        "NH3 (µg/m³)",
                        "AT (°C)",
                        "RH (%)",
                        "WS (m/s)",
                    ]
                    try:
                        import pyarrow.parquet as pq

                        available_columns = set(pq.read_schema(self.path).names)
                    except (ImportError, OSError, ValueError):
                        available_columns = set(
                            pd.read_parquet(self.path, columns=["station_id"]).columns
                        )
                    columns = [
                        column
                        for column in requested_columns
                        if column in available_columns
                    ]
                    station_frame = pd.read_parquet(
                        self.path,
                        columns=columns,
                        filters=[("station_id", "==", station_id)],
                    )
                else:
                    station_frame = pd.read_csv(self.path)
                    station_frame = station_frame.loc[
                        station_frame["station_id"].astype(str) == station_id
                    ].copy()
                timestamps = pd.to_datetime(
                    station_frame["timestamp"], errors="coerce"
                )
                if getattr(timestamps.dt, "tz", None) is None:
                    timestamps = timestamps.dt.tz_localize(
                        INDIA_TIMEZONE,
                        nonexistent="shift_forward",
                        ambiguous="NaT",
                    )
                else:
                    timestamps = timestamps.dt.tz_convert(INDIA_TIMEZONE)
                station_frame["timestamp"] = timestamps
                self._station_cache[station_id] = station_frame
            return self._station_cache[station_id].copy(deep=False)
        frame = self._load_metadata()
        return frame.loc[frame["station_id"].astype(str).isin(ids)].copy()

    def forecast_context(
        self,
        station_id: str,
        forecast_date: date | datetime | str | pd.Timestamp,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        day = pd.Timestamp(forecast_date)
        if pd.isna(day):
            raise ObservationsDataError("forecast_date must be valid.")
        if day.tzinfo is None:
            day = day.tz_localize(INDIA_TIMEZONE)
        else:
            day = day.tz_convert(INDIA_TIMEZONE)
        day = day.normalize()
        station = self.station_observations((station_id,))
        if station.empty:
            raise ObservationsDataError(
                f"Station {station_id} has no observations in the configured dataset."
            )
        cutoff = day + pd.Timedelta(hours=23)
        usable = station.loc[station["timestamp"] <= cutoff].copy()
        historical = usable.loc[
            usable["timestamp"].dt.normalize() < day
        ].copy()
        latest = usable.loc[
            usable["timestamp"].dt.normalize() == day
        ].copy()
        return historical, latest

    def data_signature(self) -> str:
        import hashlib

        stat = self.path.stat()
        return hashlib.sha256(
            f"{self.path.resolve()}:{stat.st_mtime_ns}:{stat.st_size}:{stat.st_ctime_ns}".encode()
        ).hexdigest()

    def station_origin_range(self, station_id: str) -> tuple[str, str, str]:
        """Return reconstructable (minimum, maximum, latest) origin dates."""
        station = self.station_observations((station_id,))
        if station.empty:
            raise ObservationsDataError(
                f"Station {station_id} has no observations in the configured dataset."
            )
        local_dates = station["timestamp"].dt.normalize()
        first = pd.Timestamp(local_dates.min()).tz_convert(INDIA_TIMEZONE)
        latest = pd.Timestamp(local_dates.max()).tz_convert(INDIA_TIMEZONE)
        minimum = first + pd.Timedelta(days=7)
        if minimum > latest:
            raise ObservationsDataError(
                f"Station {station_id} does not have enough date coverage "
                "for a 7-day reconstructed forecast origin."
            )
        return (
            minimum.date().isoformat(),
            latest.date().isoformat(),
            latest.date().isoformat(),
        )
