"""Dedicated manual what-if prediction route."""

from __future__ import annotations

from datetime import date

from fastapi import APIRouter, Depends

from src.api.dependencies import PredictionService, get_prediction_service
from src.api.schemas import (
    ErrorResponse,
    ForecastModelSummary,
    ManualPredictionRequest,
    ManualPredictionResponse,
)
from src.models.candidate_03 import (
    CANDIDATE_ID,
    FEATURE_NAMES,
    MODEL_NAME,
    MODEL_VERSION,
)
from src.api.dependencies import (
    get_observations_provider,
)
from src.data.observations_provider import CPCBObservationsProvider
from src.data.observations_provider import ObservationsDataError
from src.api.schemas import (
    ScenarioModification,
    ScenarioPredictionResponse,
    ScenarioExampleResponse,
)
from src.features.build_live_features import build_live_features
from src.features.build_live_features import EligibilityPolicy
import pandas as pd
import numpy as np


router = APIRouter(tags=["manual prediction"])


def aqi_category(value: float) -> str:
    if value <= 50:
        return "Good"
    if value <= 100:
        return "Satisfactory"
    if value <= 200:
        return "Moderate"
    if value <= 300:
        return "Poor"
    if value <= 400:
        return "Very Poor"
    return "Severe"


@router.post(
    "/predictions/manual",
    response_model=ManualPredictionResponse,
    responses={
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
def predict_manual(
    payload: ManualPredictionRequest,
    service: PredictionService = Depends(get_prediction_service),
) -> ManualPredictionResponse:
    predict_manual_method = getattr(service, "predict_manual", None)
    if not callable(predict_manual_method):
        raise RuntimeError("The initialized prediction service lacks manual inference.")
    value = float(
        predict_manual_method(
            {name: float(payload.forecast_inputs[name]) for name in FEATURE_NAMES}
        )
    )
    ordered = {name: payload.forecast_inputs[name] for name in FEATURE_NAMES}
    return ManualPredictionResponse(
        prediction_mode="manual_what_if",
        model=ForecastModelSummary(
            model_name=MODEL_NAME,
            model_version=MODEL_VERSION,
            candidate_id=CANDIDATE_ID,
        ),
        submitted_feature_count=len(ordered),
        ordered_feature_names=list(FEATURE_NAMES),
        forecast_inputs=ordered,
        predicted_aqi=value,
        category=aqi_category(value),
    )


@router.get(
    "/predictions/manual/scenario/example",
    response_model=ScenarioExampleResponse,
)
def scenario_example(
    station_id: str,
    forecast_origin_date: date,
    provider: CPCBObservationsProvider = Depends(get_observations_provider),
    service: PredictionService = Depends(get_prediction_service),
) -> ScenarioExampleResponse:
    from fastapi import HTTPException

    try:
        historical, latest = provider.forecast_context(station_id, forecast_origin_date)
    except ObservationsDataError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    if latest.empty:
        raise HTTPException(
            status_code=422,
            detail=(
                f"No origin-day observations are available for station {station_id} "
                f"on {forecast_origin_date.isoformat()}."
            ),
        )
    supported = (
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
    )
    supported_columns = [column for column in supported if column in latest.columns]
    has_supported_measurement = latest[supported_columns].apply(
        lambda column: pd.to_numeric(column, errors="coerce").map(
            lambda value: pd.notna(value) and np.isfinite(float(value))
        )
    ).any(axis=1)
    source_rows = latest.loc[has_supported_measurement].sort_values(
        "timestamp", kind="stable"
    )
    if source_rows.empty:
        raise HTTPException(
            status_code=422,
            detail=(
                f"No finite supported pollutant or weather measurements are available "
                f"for station {station_id} on {forecast_origin_date.isoformat()}; "
                "scenario example inputs cannot be loaded."
            ),
        )
    source_row = source_rows.iloc[-1]
    values = {}
    for column in supported_columns:
        value = source_row[column]
        if pd.notna(value) and np.isfinite(float(value)):
            values[column] = float(value)
    station_name = (
        str(source_row["station_name"])
        if "station_name" in source_row.index and pd.notna(source_row["station_name"])
        else f"Station {station_id}"
    )
    latest_timestamp = latest["timestamp"].max()
    engineered = None
    eligible = None
    eligibility_reasons: list[str] = []
    missing_predictors: list[str] = []
    policy = getattr(service, "eligibility_policy", None)
    if isinstance(policy, EligibilityPolicy):
        features, eligibility = build_live_features(
            historical,
            latest,
            forecast_origin_date,
            policy,
        )
        report = eligibility.loc[
            eligibility["station_id"].astype(str) == station_id
        ]
        if not report.empty:
            eligible = bool(report.iloc[0]["eligible"])
            eligibility_reasons = list(report.iloc[0]["eligibility_reasons"])
            missing_predictors = list(report.iloc[0]["missing_predictors"])
        row = features.loc[
            features["station_id"].astype(str) == station_id
        ]
        if not row.empty:
            candidate = {
                name: float(row.iloc[0][name])
                for name in FEATURE_NAMES
            }
            if all(pd.notna(value) and np.isfinite(value) for value in candidate.values()):
                engineered = candidate
    return ScenarioExampleResponse(
        station_id=station_id,
        station_name=station_name,
        forecast_origin_date=forecast_origin_date,
        target_date=forecast_origin_date.fromordinal(
            forecast_origin_date.toordinal() + 1
        ),
        source="project_prepared_cpcb_observations",
        latest_observation_timestamp=pd.Timestamp(latest_timestamp).to_pydatetime(),
        source_measurement_timestamp=pd.Timestamp(
            source_row["timestamp"]
        ).to_pydatetime(),
        actual_input_values=values,
        engineered_feature_vector=engineered,
        eligible=eligible,
        eligibility_reasons=eligibility_reasons,
        missing_predictors=missing_predictors,
    )


@router.post("/predictions/manual/scenario", response_model=ScenarioPredictionResponse)
def predict_manual_scenario(
    payload: ScenarioModification,
    provider: CPCBObservationsProvider = Depends(get_observations_provider),
    service: PredictionService = Depends(get_prediction_service),
) -> ScenarioPredictionResponse:
    from fastapi import HTTPException

    try:
        historical, latest = provider.forecast_context(
            payload.station_id,
            payload.forecast_origin_date,
        )
    except ObservationsDataError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error

    baseline_result = service.predict(
        historical_hourly_observations=historical,
        latest_hourly_observations=latest,
        forecast_date=payload.forecast_origin_date,
    )
    baseline_rows = baseline_result.predictions
    baseline_row = baseline_rows.loc[
        baseline_rows["station_id"].astype(str) == payload.station_id
    ]
    if baseline_row.empty:
        reasons = baseline_result.eligibility.loc[
            baseline_result.eligibility["station_id"].astype(str)
            == payload.station_id,
            "eligibility_reasons",
        ]
        detail = (
            "; ".join(reasons.iloc[0])
            if not reasons.empty
            else "The selected historical origin is ineligible."
        )
        raise HTTPException(
            status_code=422,
            detail=f"Baseline scenario cannot be reconstructed: {detail}",
        )

    scenario_latest = latest.copy()
    local_dates = scenario_latest["timestamp"].dt.normalize()
    origin = pd.Timestamp(payload.forecast_origin_date)
    if origin.tzinfo is None:
        origin = origin.tz_localize("Asia/Kolkata")
    else:
        origin = origin.tz_convert("Asia/Kolkata")
    scenario_latest = scenario_latest.loc[
        local_dates == origin.normalize()
    ].copy()
    if scenario_latest.empty:
        raise HTTPException(
            status_code=422,
            detail="No origin-day observations are available for a coherent scenario.",
        )
    for column, value in payload.modifications.items():
        scenario_latest[column] = float(value)

    policy = getattr(service, "eligibility_policy", None)
    if not isinstance(policy, EligibilityPolicy):
        raise HTTPException(
            status_code=500,
            detail="The prediction service has no accessible eligibility policy.",
        )
    scenario_features, scenario_eligibility = build_live_features(
        historical,
        scenario_latest,
        payload.forecast_origin_date,
        policy,
    )
    eligible = scenario_eligibility.loc[
        (scenario_eligibility["station_id"].astype(str) == payload.station_id)
        & (scenario_eligibility["eligible"].eq(True))
    ]
    if eligible.empty:
        reasons = scenario_eligibility.loc[
            scenario_eligibility["station_id"].astype(str) == payload.station_id,
            "eligibility_reasons",
        ]
        detail = "; ".join(reasons.iloc[0]) if not reasons.empty else "ineligible"
        raise HTTPException(
            status_code=422,
            detail=f"The transformed scenario is ineligible: {detail}",
        )
    station_features = scenario_features.loc[
        scenario_features["station_id"].astype(str) == payload.station_id
    ]
    if station_features.empty:
        raise HTTPException(
            status_code=422,
            detail="The transformed scenario produced no valid feature row.",
        )
    feature_values = {
        name: float(station_features.iloc[0][name])
        for name in FEATURE_NAMES
    }
    invalid_features = [
        name
        for name, value in feature_values.items()
        if not np.isfinite(value)
    ]
    if invalid_features:
        raise HTTPException(
            status_code=422,
            detail=(
                "The transformed scenario contains missing or non-finite engineered "
                f"features: {invalid_features}"
            ),
        )
    predict_manual_method = getattr(service, "predict_manual", None)
    if not callable(predict_manual_method):
        raise HTTPException(
            status_code=500,
            detail="The initialized service does not support scenario inference.",
        )
    scenario_value = float(predict_manual_method(feature_values))
    baseline_value = float(baseline_row.iloc[0]["predicted_aqi"])
    return ScenarioPredictionResponse(
        prediction_mode="manual_scenario",
        station_id=payload.station_id,
        forecast_origin_date=payload.forecast_origin_date,
        target_date=payload.forecast_origin_date.fromordinal(
            payload.forecast_origin_date.toordinal() + 1
        ),
        baseline_predicted_aqi=baseline_value,
        scenario_predicted_aqi=scenario_value,
        delta_aqi=scenario_value - baseline_value,
        baseline_category=aqi_category(baseline_value),
        scenario_category=aqi_category(scenario_value),
        modifications=payload.modifications,
        submitted_feature_count=len(feature_values),
        ordered_feature_names=list(FEATURE_NAMES),
        scenario_feature_vector=feature_values,
    )
