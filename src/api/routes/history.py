"""Forecast history, actual-AQI matching, and operational metrics."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, Query

from src.api.dependencies import (
    get_forecast_repository,
    get_observations_provider,
)
from src.api.schemas import ForecastHistoryItem, ForecastHistoryResponse
from src.data.observations_provider import CPCBObservationsProvider
from src.features.aqi import calculate_daily_station_aqi
from src.forecasting.forecast_repository import ForecastRepository


router = APIRouter(tags=["forecast history"])


def target_is_due(target_date: str, now: datetime) -> bool:
    """A target is evaluable only after its 23:00 IST target-day cutoff."""
    import pandas as pd

    target = pd.Timestamp(target_date)
    if target.tzinfo is None:
        target = target.tz_localize("Asia/Kolkata")
    else:
        target = target.tz_convert("Asia/Kolkata")
    cutoff = target.normalize() + pd.Timedelta(hours=23)
    if now.tzinfo is None:
        now = now.replace(tzinfo=ZoneInfo("Asia/Kolkata"))
    else:
        now = now.astimezone(ZoneInfo("Asia/Kolkata"))
    return pd.Timestamp(now) >= cutoff


@router.get("/forecast-history", response_model=ForecastHistoryResponse)
def forecast_history(
    station_id: str | None = None,
    status: str | None = Query(default=None, pattern="^(pending|evaluated|unavailable)$"),
    start_date: str | None = None,
    end_date: str | None = None,
    repository: ForecastRepository = Depends(get_forecast_repository),
) -> ForecastHistoryResponse:
    records = repository.list(
        station_id=station_id,
        status=status,
        start_date=start_date,
        end_date=end_date,
    )
    items = []
    for record in records:
        items.append(
            ForecastHistoryItem(
                prediction_id=record.prediction_id,
                station_id=record.station_id,
                forecast_origin_date=record.forecast_origin_date,
                target_date=record.target_date,
                predicted_aqi=record.predicted_aqi,
                model_name=record.model_name,
                model_version=record.model_version,
                candidate_id=record.candidate_id,
                prediction_timestamp=record.prediction_timestamp,
                latest_observation_timestamp=record.latest_observation_timestamp,
                data_freshness=record.data_freshness,
                prediction_mode=record.prediction_mode,
                actual_aqi=record.actual_aqi,
                actual_observation_timestamp=record.actual_observation_timestamp,
                absolute_error=record.absolute_error,
                evaluation_status=record.evaluation_status,
            )
        )
    return ForecastHistoryResponse(
        forecasts=items,
        metrics=repository.metrics(),
    )


@router.post("/forecast-history/refresh-actuals")
def refresh_actuals(
    repository: ForecastRepository = Depends(get_forecast_repository),
    provider: CPCBObservationsProvider = Depends(get_observations_provider),
) -> dict[str, object]:
    """Match pending forecasts to valid CPCB target-day AQI only."""
    import pandas as pd

    now_ist = datetime.now(ZoneInfo("Asia/Kolkata"))
    retryable = [
        record
        for record in repository.list(limit=5000)
        if record.evaluation_status in {"pending", "unavailable"}
    ]
    refreshed = 0
    evaluated = 0
    unavailable = 0
    frame = provider.load()
    dataset_latest = pd.Timestamp(provider.status().latest_timestamp)
    if dataset_latest.tzinfo is None:
        dataset_latest = dataset_latest.tz_localize("Asia/Kolkata")
    else:
        dataset_latest = dataset_latest.tz_convert("Asia/Kolkata")
    for record in retryable:
        if not target_is_due(record.target_date, now_ist):
            if record.evaluation_status == "unavailable":
                repository.update_pending(record.prediction_id)
            continue
        target = pd.Timestamp(record.target_date)
        if target.tzinfo is None:
            target = target.tz_localize("Asia/Kolkata")
        else:
            target = target.tz_convert("Asia/Kolkata")
        if target.normalize() > dataset_latest.normalize():
            repository.update_pending(record.prediction_id)
            continue
        station = frame.loc[frame["station_id"].astype(str) == record.station_id].copy()
        if station.empty:
            repository.update_actual(
                record.prediction_id,
                actual_aqi=None,
                actual_observation_timestamp=None,
            )
            unavailable += 1
            continue
        target = pd.Timestamp(record.target_date)
        if target.tzinfo is None:
            target = target.tz_localize("Asia/Kolkata")
        else:
            target = target.tz_convert("Asia/Kolkata")
        cutoff = target.normalize() + pd.Timedelta(hours=23)
        usable = station.loc[station["timestamp"] <= cutoff].copy()
        if usable.empty:
            repository.update_actual(
                record.prediction_id,
                actual_aqi=None,
                actual_observation_timestamp=None,
            )
            unavailable += 1
            continue
        daily = calculate_daily_station_aqi(usable)
        matching = daily.loc[
            (daily["station_id"].astype(str) == record.station_id)
            & (daily["date"] == target.normalize())
        ]
        if matching.empty:
            repository.update_actual(
                record.prediction_id,
                actual_aqi=None,
                actual_observation_timestamp=None,
            )
            unavailable += 1
            continue
        row = matching.iloc[0]
        actual = None if pd.isna(row["aqi"]) else float(row["aqi"])
        status = str(row["aqi_status"])
        if actual is None or status != "valid":
            repository.update_actual(
                record.prediction_id,
                actual_aqi=None,
                actual_observation_timestamp=None,
            )
            unavailable += 1
            continue
        timestamp = row["calculation_timestamp"]
        repository.update_actual(
            record.prediction_id,
            actual_aqi=actual,
            actual_observation_timestamp=(
                None
                if pd.isna(timestamp)
                else pd.Timestamp(timestamp).isoformat()
            ),
        )
        evaluated += 1
        refreshed += 1
    return {
        "pending_checked": len(retryable),
        "evaluated": evaluated,
        "unavailable": unavailable,
    }
