"""SQLite persistence for successful AQI forecasts and operational evaluation."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FORECAST_DB_PATH = PROJECT_ROOT / "data" / "forecast_history.sqlite3"


@dataclass(frozen=True)
class ForecastRecord:
    prediction_id: str
    station_id: str
    forecast_origin_date: str
    target_date: str
    predicted_aqi: float
    model_name: str
    model_version: str
    candidate_id: str
    prediction_timestamp: str
    latest_observation_timestamp: str | None
    data_freshness: str
    prediction_mode: str
    provenance: dict[str, object]
    actual_aqi: float | None
    actual_observation_timestamp: str | None
    absolute_error: float | None
    evaluation_status: str


class ForecastRepository:
    """Store successful forecasts and valid CPCB target-day comparisons."""

    def __init__(self, path: str | Path | None = None) -> None:
        configured = os.getenv("AQI_FORECAST_DB_PATH")
        selected = Path(path or configured or DEFAULT_FORECAST_DB_PATH).expanduser()
        self.path = selected if selected.is_absolute() else PROJECT_ROOT / selected
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS forecasts (
                    prediction_id TEXT PRIMARY KEY,
                    station_id TEXT NOT NULL,
                    forecast_origin_date TEXT NOT NULL,
                    target_date TEXT NOT NULL,
                    predicted_aqi REAL NOT NULL,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    candidate_id TEXT NOT NULL,
                    prediction_timestamp TEXT NOT NULL,
                    latest_observation_timestamp TEXT,
                    data_freshness TEXT NOT NULL,
                    prediction_mode TEXT NOT NULL,
                    provenance_json TEXT NOT NULL,
                    actual_aqi REAL,
                    actual_observation_timestamp TEXT,
                    absolute_error REAL,
                    evaluation_status TEXT NOT NULL,
                    UNIQUE (
                        station_id, forecast_origin_date, target_date,
                        model_name, model_version, candidate_id,
                        prediction_mode, provenance_json
                    )
                )
                """
            )
            connection.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_forecasts_station_target
                    ON forecasts(station_id, target_date)
                    """
            )
            connection.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_forecasts_status_target
                    ON forecasts(evaluation_status, target_date)
                    """
            )

    @staticmethod
    def _row(record: sqlite3.Row) -> ForecastRecord:
        provenance = json.loads(record["provenance_json"])
        return ForecastRecord(
            prediction_id=record["prediction_id"],
            station_id=record["station_id"],
            forecast_origin_date=record["forecast_origin_date"],
            target_date=record["target_date"],
            predicted_aqi=float(record["predicted_aqi"]),
            model_name=record["model_name"],
            model_version=record["model_version"],
            candidate_id=record["candidate_id"],
            prediction_timestamp=record["prediction_timestamp"],
            latest_observation_timestamp=record["latest_observation_timestamp"],
            data_freshness=record["data_freshness"],
            prediction_mode=record["prediction_mode"],
            provenance=provenance,
            actual_aqi=(
                float(record["actual_aqi"])
                if record["actual_aqi"] is not None
                else None
            ),
            actual_observation_timestamp=record["actual_observation_timestamp"],
            absolute_error=(
                float(record["absolute_error"])
                if record["absolute_error"] is not None
                else None
            ),
            evaluation_status=record["evaluation_status"],
        )

    def save(
        self,
        *,
        station_id: str,
        forecast_origin_date: str,
        target_date: str,
        predicted_aqi: float,
        model_name: str,
        model_version: str,
        candidate_id: str,
        latest_observation_timestamp: str | None,
        data_freshness: str,
        prediction_mode: str,
        provenance: dict[str, object],
        prediction_timestamp: str | None = None,
    ) -> tuple[ForecastRecord, bool]:
        """Return (record, created); repeated identical provenance is idempotent."""
        provenance_json = json.dumps(
            provenance,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        payload = "\n".join(
            (
                station_id,
                forecast_origin_date,
                target_date,
                model_name,
                model_version,
                candidate_id,
                prediction_mode,
                provenance_json,
            )
        )
        prediction_id = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        timestamp = (
            prediction_timestamp
            or datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
        )
        with self._connect() as connection:
            existing = connection.execute(
                "SELECT * FROM forecasts WHERE prediction_id = ?",
                (prediction_id,),
            ).fetchone()
            if existing is not None:
                return self._row(existing), False
            connection.execute(
                """
                INSERT INTO forecasts (
                    prediction_id, station_id, forecast_origin_date, target_date,
                    predicted_aqi, model_name, model_version, candidate_id,
                    prediction_timestamp, latest_observation_timestamp,
                    data_freshness, prediction_mode, provenance_json,
                    actual_aqi, actual_observation_timestamp, absolute_error,
                    evaluation_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, 'pending')
                """,
                (
                    prediction_id,
                    station_id,
                    forecast_origin_date,
                    target_date,
                    float(predicted_aqi),
                    model_name,
                    model_version,
                    candidate_id,
                    timestamp,
                    latest_observation_timestamp,
                    data_freshness,
                    prediction_mode,
                    provenance_json,
                ),
            )
            created = connection.execute(
                "SELECT * FROM forecasts WHERE prediction_id = ?",
                (prediction_id,),
            ).fetchone()
            if created is None:
                raise RuntimeError("Forecast insert failed.")
            return self._row(created), True

    def list(
        self,
        *,
        station_id: str | None = None,
        status: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        limit: int = 500,
    ) -> list[ForecastRecord]:
        clauses: list[str] = []
        params: list[object] = []
        if station_id:
            clauses.append("station_id = ?")
            params.append(station_id)
        if status:
            clauses.append("evaluation_status = ?")
            params.append(status)
        if start_date:
            clauses.append("target_date >= ?")
            params.append(start_date)
        if end_date:
            clauses.append("target_date <= ?")
            params.append(end_date)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        params.append(max(1, min(limit, 5000)))
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM forecasts"
                + where
                + " ORDER BY target_date DESC, prediction_timestamp DESC LIMIT ?",
                params,
            ).fetchall()
        return [self._row(row) for row in rows]

    def latest(self) -> ForecastRecord | None:
        records = self.list(limit=1)
        return records[0] if records else None

    def update_actual(
        self,
        prediction_id: str,
        *,
        actual_aqi: float | None,
        actual_observation_timestamp: str | None,
    ) -> ForecastRecord:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM forecasts WHERE prediction_id = ?",
                (prediction_id,),
            ).fetchone()
            if row is None:
                raise KeyError(prediction_id)
            if actual_aqi is None:
                status = "unavailable"
                absolute_error = None
            else:
                status = "evaluated"
                absolute_error = abs(float(actual_aqi) - float(row["predicted_aqi"]))
            connection.execute(
                """
                UPDATE forecasts
                SET actual_aqi = ?, actual_observation_timestamp = ?,
                    absolute_error = ?, evaluation_status = ?
                WHERE prediction_id = ?
                """,
                (
                    None if actual_aqi is None else float(actual_aqi),
                    actual_observation_timestamp,
                    absolute_error,
                    status,
                    prediction_id,
                ),
            )
            updated = connection.execute(
                "SELECT * FROM forecasts WHERE prediction_id = ?",
                (prediction_id,),
            ).fetchone()
            return self._row(updated)

    def update_pending(self, prediction_id: str) -> ForecastRecord:
        """Restore a retryable forecast to pending without changing its provenance."""
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE forecasts
                SET actual_aqi = NULL,
                    actual_observation_timestamp = NULL,
                    absolute_error = NULL,
                    evaluation_status = 'pending'
                WHERE prediction_id = ?
                """,
                (prediction_id,),
            )
            updated = connection.execute(
                "SELECT * FROM forecasts WHERE prediction_id = ?",
                (prediction_id,),
            ).fetchone()
            if updated is None:
                raise KeyError(prediction_id)
            return self._row(updated)

    def metrics(self) -> dict[str, object]:
        records = self.list(limit=5000)
        evaluated = [record for record in records if record.evaluation_status == "evaluated"]
        pending = [record for record in records if record.evaluation_status == "pending"]
        unavailable = [
            record for record in records if record.evaluation_status == "unavailable"
        ]
        errors = [
            float(record.predicted_aqi) - float(record.actual_aqi)
            for record in evaluated
            if record.actual_aqi is not None
        ]
        absolute_errors = [abs(error) for error in errors]
        if absolute_errors:
            mae = sum(absolute_errors) / len(absolute_errors)
            rmse = (sum(error * error for error in errors) / len(errors)) ** 0.5
            bias = sum(errors) / len(errors)
        else:
            mae = rmse = bias = None
        by_station: dict[str, dict[str, object]] = {}
        for record in evaluated:
            station = by_station.setdefault(
                record.station_id,
                {"count": 0, "absolute_error_sum": 0.0, "signed_error_sum": 0.0},
            )
            station["count"] = int(station["count"]) + 1
            station["absolute_error_sum"] = float(station["absolute_error_sum"]) + float(
                record.absolute_error or 0.0
            )
            if record.actual_aqi is not None:
                station["signed_error_sum"] = float(station["signed_error_sum"]) + (
                    float(record.predicted_aqi) - float(record.actual_aqi)
                )
        station_metrics = [
            {
                "station_id": station_id,
                "evaluated_count": values["count"],
                "mae": float(values["absolute_error_sum"]) / int(values["count"]),
                "bias": float(values["signed_error_sum"]) / int(values["count"]),
            }
            for station_id, values in sorted(by_station.items())
        ]
        return {
            "mae": mae,
            "rmse": rmse,
            "bias": bias,
            "evaluated_count": len(evaluated),
            "pending_count": len(pending),
            "unavailable_count": len(unavailable),
            "station_metrics": station_metrics,
        }
