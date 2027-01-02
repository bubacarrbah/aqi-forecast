"""Automatic forecasts from the configured saved CPCB dataset."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from fastapi import APIRouter, Depends, HTTPException, Request

from src.api.dependencies import (
    PredictionService,
    get_observations_provider,
    get_prediction_service,
    get_forecast_repository,
)
from src.api.schemas import (
    AutomaticForecastRequest,
    AutomaticForecastResponse,
    DatasetStatusResponse,
    ForecastMetadata,
    ForecastModelSummary,
    PredictionResponse,
    PredictionSummary,
    StationInfo,
    StationsResponse,
    OriginDateRange,
    EligibleStationsResponse,
    StationObservationSummary,
)
from src.api.routes.predictions import _eligibility_items, _observation_frame, _prediction_items
from src.data.observations_provider import CPCBObservationsProvider
from src.data.observations_provider import ObservationsDataError
from src.models.candidate_03 import CANDIDATE_ID, MODEL_NAME, MODEL_VERSION
from src.forecasting.forecast_repository import ForecastRepository
from src.features.build_live_features import INDIA_TIMEZONE


router = APIRouter(tags=["automatic forecasts"])


@router.get("/stations", response_model=StationsResponse)
def stations(provider: CPCBObservationsProvider = Depends(get_observations_provider)) -> StationsResponse:
    stations = []
    for station in provider.available_stations():
        stations.append(
            StationInfo(
                station_id=station["station_id"],
                station_name=station["station_name"],
                agency=station["agency"],
                latest_observation_timestamp=pd_timestamp(
                    station["latest_observation_timestamp"]
                ),
                observation_count=int(station["observation_count"]),
            )
        )
    return StationsResponse(stations=stations)


def pd_timestamp(value):
    import pandas as pd
    return None if pd.isna(value) else pd.Timestamp(value).to_pydatetime()


@router.get("/forecasts/dates/{station_id}", response_model=OriginDateRange)
def forecast_origin_range(
    station_id: str,
    provider: CPCBObservationsProvider = Depends(get_observations_provider),
) -> OriginDateRange:
    from src.data.observations_provider import ObservationsDataError

    try:
        minimum, latest, _ = provider.station_origin_range(station_id)
        frame = provider.station_observations((station_id,))
        latest_timestamp = frame["timestamp"].max()
    except ObservationsDataError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    return OriginDateRange(
        station_id=station_id,
        earliest_origin_date=minimum,
        latest_origin_date=latest,
        latest_observation_timestamp=pd_timestamp(latest_timestamp),
    )


@router.get("/data/status", response_model=DatasetStatusResponse)
def data_status(provider: CPCBObservationsProvider = Depends(get_observations_provider)) -> DatasetStatusResponse:
    status = provider.status()
    import pandas as pd
    return DatasetStatusResponse(
        available=status.available,
        path=status.path,
        format=status.format,
        observation_count=status.observation_count,
        station_count=status.station_count,
        first_timestamp=pd.Timestamp(status.first_timestamp).to_pydatetime() if status.first_timestamp else None,
        latest_timestamp=pd.Timestamp(status.latest_timestamp).to_pydatetime() if status.latest_timestamp else None,
        freshness=status.freshness,
        stale_warning=status.stale_warning,
        missing_required_cells=status.missing_required_cells,
    )


@router.get("/stations/eligibility", response_model=EligibleStationsResponse)
def station_eligibility(
    forecast_date: date,
    station_id: str | None = None,
    provider: CPCBObservationsProvider = Depends(get_observations_provider),
    service: PredictionService = Depends(get_prediction_service),
) -> EligibleStationsResponse:
    day = forecast_date
    eligible: list[str] = []
    ineligible: list[str] = []
    reasons: dict[str, list[str]] = {}
    missing_predictors: dict[str, list[str]] = {}
    stations = provider.available_stations()
    if station_id is not None:
        stations = [
            station
            for station in stations
            if str(station["station_id"]) == station_id
        ]
        if not stations:
            raise HTTPException(
                status_code=404,
                detail=f"Station {station_id} is not in the configured dataset.",
            )
    for station in stations:
        current_station_id = str(station["station_id"])
        try:
            historical, latest = provider.forecast_context(current_station_id, day)
        except ObservationsDataError:
            ineligible.append(current_station_id)
            reasons[current_station_id] = ["no_observations_by_cutoff"]
            missing_predictors[current_station_id] = []
            continue
        result = service.predict(
            historical_hourly_observations=historical,
            latest_hourly_observations=latest,
            forecast_date=day,
        )
        station_report = result.eligibility.loc[
            result.eligibility["station_id"].astype(str) == current_station_id
        ]
        if station_report.empty:
            ineligible.append(current_station_id)
            reasons[current_station_id] = ["current_day_feature_row_unavailable"]
            missing_predictors[current_station_id] = []
            continue
        report = station_report.iloc[0]
        missing_predictors[current_station_id] = list(
            report.get("missing_predictors", [])
        )
        if bool(report["eligible"]):
            eligible.append(current_station_id)
            if station_id is None:
                break
        else:
            ineligible.append(current_station_id)
            reasons[current_station_id] = list(report["eligibility_reasons"])
    return EligibleStationsResponse(
        forecast_date=day,
        eligible_station_ids=sorted(eligible),
        ineligible_station_ids=sorted(ineligible),
        ineligible_reasons=reasons,
        missing_predictors=missing_predictors,
    )


@router.get(
    "/stations/{station_id}/observations",
    response_model=StationObservationSummary,
)
def station_observations(
    station_id: str,
    start_date: str | None = None,
    end_date: str | None = None,
    provider: CPCBObservationsProvider = Depends(get_observations_provider),
) -> StationObservationSummary:
    import pandas as pd

    from src.features.aqi import calculate_daily_station_aqi

    try:
        start = pd.Timestamp(start_date).tz_localize("Asia/Kolkata") if start_date else None
        end = pd.Timestamp(end_date).tz_localize("Asia/Kolkata") if end_date else None
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=422, detail="start_date and end_date must be YYYY-MM-DD.") from error
    frame = provider.station_observations((station_id,))
    if frame.empty:
        raise HTTPException(status_code=404, detail=f"Station {station_id} has no observations.")
    if start is not None:
        frame = frame.loc[frame["timestamp"].dt.normalize() >= start.normalize()]
    if end is not None:
        frame = frame.loc[frame["timestamp"].dt.normalize() <= end.normalize()]
    if frame.empty:
        raise HTTPException(status_code=422, detail="No observations exist in the selected date range.")
    identity = frame.drop_duplicates("station_id").iloc[-1]
    pollutant_columns = [
        "PM2.5 (µg/m³)",
        "PM10 (µg/m³)",
        "NO2 (µg/m³)",
        "SO2 (µg/m³)",
        "CO (mg/m³)",
        "Ozone (µg/m³)",
        "NH3 (µg/m³)",
    ]
    available = [
        name for name in pollutant_columns
        if name in frame.columns and frame[name].notna().any()
    ]
    missing_required = int(frame[list(set(["station_id", "station_name", "agency", "timestamp"]) & set(frame.columns))].isna().sum().sum())
    negative = int(
        sum(
            int((frame[name].dropna() < 0).sum())
            for name in pollutant_columns
            if name in frame.columns
        )
    )
    daily_rows = []
    daily = calculate_daily_station_aqi(frame)
    for row in daily.to_dict(orient="records"):
        daily_rows.append(
            {
                "date": pd.Timestamp(row["date"]).date().isoformat(),
                "aqi": None if pd.isna(row["aqi"]) else float(row["aqi"]),
                "aqi_status": str(row["aqi_status"]),
            }
        )
    return StationObservationSummary(
        station_id=station_id,
        station_name=str(identity["station_name"]),
        agency=str(identity["agency"]),
        location="not_verified",
        first_timestamp=pd.Timestamp(frame["timestamp"].min()).to_pydatetime(),
        latest_timestamp=pd.Timestamp(frame["timestamp"].max()).to_pydatetime(),
        observation_count=len(frame),
        available_pollutants=available,
        missing_required_cells=missing_required,
        invalid_negative_pollutant_cells=negative,
        daily_aqi=daily_rows,
    )


@router.post("/forecasts", response_model=AutomaticForecastResponse)
def automatic_forecast(
    payload: AutomaticForecastRequest,
    request: Request,
    provider: CPCBObservationsProvider = Depends(get_observations_provider),
    service: PredictionService = Depends(get_prediction_service),
    repository: ForecastRepository = Depends(get_forecast_repository),
) -> AutomaticForecastResponse:
    try:
        historical, latest = provider.forecast_context(
            payload.station_id,
            payload.forecast_date,
        )
    except ObservationsDataError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    result = service.predict(
        historical_hourly_observations=historical,
        latest_hourly_observations=latest,
        forecast_date=payload.forecast_date,
    )
    predictions = _prediction_items(result.predictions)
    eligibility = _eligibility_items(result.eligibility)
    eligible_count = sum(item.eligible for item in eligibility)
    status = provider.status()
    import pandas as pd
    artifact_sha256 = getattr(
        service,
        "model_artifact_sha256",
        "unknown",
    )
    provenance = {
        "dataset_path": status.path,
        "dataset_signature": provider.data_signature(),
        "model_artifact_sha256": artifact_sha256,
        "forecast_origin_cutoff": "23:00 Asia/Kolkata",
        "regenerated": bool(payload.regenerate),
    }
    if payload.regenerate:
        import uuid
        provenance["regeneration_id"] = str(uuid.uuid4())
    for prediction in predictions:
        report = next(
            (
                item
                for item in eligibility
                if item.station_id == prediction.station_id
            ),
            None,
        )
        repository.save(
            station_id=prediction.station_id,
            forecast_origin_date=prediction.forecast_origin_date.isoformat(),
            target_date=prediction.target_date.isoformat(),
            predicted_aqi=float(prediction.predicted_aqi),
            model_name=MODEL_NAME,
            model_version=MODEL_VERSION,
            candidate_id=CANDIDATE_ID,
            latest_observation_timestamp=(
                report.latest_observation_timestamp.isoformat()
                if report is not None
                and report.latest_observation_timestamp is not None
                else None
            ),
            data_freshness=status.freshness,
            prediction_mode="automatic_station_forecast",
            provenance=provenance,
        )
    return AutomaticForecastResponse(
        prediction_mode="automatic_station_forecast",
        forecast=ForecastMetadata(
            forecast_origin_date=payload.forecast_date,
            target_date=payload.forecast_date + timedelta(days=1),
        ),
        model=ForecastModelSummary(
            model_name=MODEL_NAME,
            model_version=MODEL_VERSION,
            candidate_id=CANDIDATE_ID,
        ),
        dataset=DatasetStatusResponse(
            available=status.available,
            path=status.path,
            format=status.format,
            observation_count=status.observation_count,
            station_count=status.station_count,
            first_timestamp=pd.Timestamp(status.first_timestamp).to_pydatetime() if status.first_timestamp else None,
            latest_timestamp=pd.Timestamp(status.latest_timestamp).to_pydatetime() if status.latest_timestamp else None,
            freshness=status.freshness,
            stale_warning=status.stale_warning,
            missing_required_cells=status.missing_required_cells,
        ),
        summary=PredictionSummary(
            eligible_station_count=eligible_count,
            ineligible_station_count=len(eligibility) - eligible_count,
            prediction_count=len(predictions),
        ),
        predictions=predictions,
        eligibility=eligibility,
    )
