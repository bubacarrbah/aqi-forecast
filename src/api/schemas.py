"""Validated request and response schemas for the AQI Forecast API."""

from __future__ import annotations

from datetime import date, datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator, model_validator


MAX_OBSERVATIONS_PER_GROUP = 10_000
MAX_TOTAL_OBSERVATIONS = 10_000
INDIA_TIMEZONE = "Asia/Kolkata"
FiniteMeasurement = Annotated[float, Field(strict=True, allow_inf_nan=False)]


class APIModel(BaseModel):
    """Base schema: reject unknown fields rather than silently ignore typos."""

    model_config = ConfigDict(extra="forbid")


class HourlyObservation(APIModel):
    """One CPCB hourly observation using the exact project source-column names."""

    station_id: Annotated[StrictStr, Field(min_length=1, max_length=128)]
    station_name: Annotated[StrictStr, Field(min_length=1, max_length=256)]
    agency: Annotated[StrictStr, Field(min_length=1, max_length=128)]
    timestamp: datetime

    pm25: FiniteMeasurement | None = Field(default=None, alias="PM2.5 (µg/m³)")
    pm10: FiniteMeasurement | None = Field(default=None, alias="PM10 (µg/m³)")
    no2: FiniteMeasurement | None = Field(default=None, alias="NO2 (µg/m³)")
    so2: FiniteMeasurement | None = Field(default=None, alias="SO2 (µg/m³)")
    co: FiniteMeasurement | None = Field(default=None, alias="CO (mg/m³)")
    ozone: FiniteMeasurement | None = Field(default=None, alias="Ozone (µg/m³)")
    nh3: FiniteMeasurement | None = Field(default=None, alias="NH3 (µg/m³)")

    temperature: FiniteMeasurement | None = Field(default=None, alias="AT (°C)")
    humidity: FiniteMeasurement | None = Field(default=None, alias="RH (%)")
    wind_speed: FiniteMeasurement | None = Field(default=None, alias="WS (m/s)")

    @field_validator("station_id", "station_name", "agency")
    @classmethod
    def reject_blank_metadata(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value


class PredictionRequest(APIModel):
    """Forecast request; at most 10,000 hourly rows across both groups."""

    forecast_date: date
    historical_hourly_observations: list[HourlyObservation] = Field(
        max_length=MAX_OBSERVATIONS_PER_GROUP
    )
    latest_hourly_observations: list[HourlyObservation] = Field(
        max_length=MAX_OBSERVATIONS_PER_GROUP
    )

    @model_validator(mode="after")
    def enforce_total_observation_limit(self) -> PredictionRequest:
        total = (
            len(self.historical_hourly_observations)
            + len(self.latest_hourly_observations)
        )
        if total > MAX_TOTAL_OBSERVATIONS:
            raise ValueError(
                f"At most {MAX_TOTAL_OBSERVATIONS} observations are allowed per request."
            )
        return self


class ValidationIssue(APIModel):
    location: list[str | int]
    message: str
    code: str


class ErrorDetail(APIModel):
    code: str
    message: str
    details: list[ValidationIssue] | None = None


class ErrorResponse(APIModel):
    error: ErrorDetail


class HealthResponse(APIModel):
    status: Literal["ok"]
    application: str
    version: str


class ReadinessResponse(APIModel):
    ready: bool
    model_initialized: bool


class TrainingDateRange(APIModel):
    origin_start: date
    origin_end: date
    target_start: date
    target_end: date


class ModelInfoResponse(APIModel):
    model_name: str
    model_version: str
    candidate_id: str
    target_column: str
    feature_count: int
    ordered_feature_names: list[str]
    estimator_configuration: dict[str, int | float | str]
    training_date_range: TrainingDateRange | None = None


class ForecastModelSummary(APIModel):
    model_name: str
    model_version: str
    candidate_id: str


class ForecastMetadata(APIModel):
    forecast_origin_date: date
    target_date: date
    timezone: Literal["Asia/Kolkata"] = INDIA_TIMEZONE


class PredictionItem(APIModel):
    station_id: str
    forecast_origin_date: date
    target_date: date
    predicted_aqi: FiniteMeasurement


class StationEligibility(APIModel):
    station_id: str
    forecast_date: date
    eligible: bool
    eligibility_reasons: list[str]
    latest_observation_timestamp: datetime | None
    latest_observation_age_minutes: FiniteMeasurement | None
    current_day_hourly_bins: int
    current_day_missing_hourly_bins: int
    current_day_aqi: FiniteMeasurement | None
    current_day_aqi_status: str | None
    valid_current_day_pollutant_count: int | None
    historical_context_days_observed: int
    historical_context_missing_dates: list[str]
    cpcb_warmup_available: bool
    cpcb_warmup_dates_checked: list[str]
    cpcb_warmup_incomplete_dates: list[str]
    cpcb_warmup_worst_gap_window_start: datetime | None
    cpcb_warmup_worst_gap_window_end: datetime | None
    cpcb_warmup_max_observation_gap_minutes: FiniteMeasurement | None
    cpcb_warmup_max_allowed_gap_minutes: FiniteMeasurement
    rows_excluded_after_forecast_cutoff: int
    missing_predictor_count: int
    missing_predictors: list[str] = Field(default_factory=list)


class PredictionSummary(APIModel):
    eligible_station_count: int
    ineligible_station_count: int
    prediction_count: int


class PredictionResponse(APIModel):
    forecast: ForecastMetadata
    model: ForecastModelSummary
    summary: PredictionSummary
    predictions: list[PredictionItem]
    eligibility: list[StationEligibility]


class ManualPredictionRequest(APIModel):
    """One bounded what-if feature vector using the exact Candidate 03 order."""

    forecast_inputs: dict[str, FiniteMeasurement]

    @model_validator(mode="after")
    def validate_exact_features(self) -> ManualPredictionRequest:
        from src.models.candidate_03 import FEATURE_NAMES

        expected = set(FEATURE_NAMES)
        actual = set(self.forecast_inputs)
        if actual != expected:
            missing = sorted(expected - actual)
            unexpected = sorted(actual - expected)
            raise ValueError(
                f"Manual feature vector must contain exactly 41 Candidate 03 features; "
                f"missing={missing}, unexpected={unexpected}"
            )
        return self


class ManualPredictionResponse(APIModel):
    prediction_mode: Literal["manual_what_if"]
    model: ForecastModelSummary
    submitted_feature_count: int
    ordered_feature_names: list[str]
    forecast_inputs: dict[str, FiniteMeasurement]
    predicted_aqi: FiniteMeasurement
    category: str


class AutomaticForecastRequest(APIModel):
    station_id: Annotated[StrictStr, Field(min_length=1, max_length=128)]
    forecast_date: date
    regenerate: bool = False


class DatasetStatusResponse(APIModel):
    available: bool
    path: str
    format: str
    observation_count: int
    station_count: int
    first_timestamp: datetime | None
    latest_timestamp: datetime | None
    freshness: Literal["historical", "recent"]
    stale_warning: str | None
    missing_required_cells: int


class StationInfo(APIModel):
    station_id: str
    station_name: str
    agency: str
    latest_observation_timestamp: datetime | None = None
    observation_count: int | None = None


class StationsResponse(APIModel):
    stations: list[StationInfo]


class AutomaticForecastResponse(APIModel):
    prediction_mode: Literal["automatic_station_forecast"]
    forecast: ForecastMetadata
    model: ForecastModelSummary
    dataset: DatasetStatusResponse
    summary: PredictionSummary
    predictions: list[PredictionItem]
    eligibility: list[StationEligibility]


class OriginDateRange(APIModel):
    station_id: str
    earliest_origin_date: date
    latest_origin_date: date
    latest_observation_timestamp: datetime


class ScenarioModification(APIModel):
    station_id: Annotated[StrictStr, Field(min_length=1, max_length=128)]
    forecast_origin_date: date
    modifications: dict[str, FiniteMeasurement]

    @model_validator(mode="after")
    def validate_supported_modifications(self) -> ScenarioModification:
        supported = {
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
        }
        unexpected = sorted(set(self.modifications) - supported)
        if unexpected:
            raise ValueError(f"Unsupported scenario modifications: {unexpected}")
        if not self.modifications:
            raise ValueError("At least one coherent observation modification is required.")
        return self


class ScenarioPredictionResponse(APIModel):
    prediction_mode: Literal["manual_scenario"]
    station_id: str
    forecast_origin_date: date
    target_date: date
    baseline_predicted_aqi: FiniteMeasurement
    scenario_predicted_aqi: FiniteMeasurement
    delta_aqi: FiniteMeasurement
    baseline_category: str
    scenario_category: str
    modifications: dict[str, FiniteMeasurement]
    submitted_feature_count: int
    ordered_feature_names: list[str]
    scenario_feature_vector: dict[str, FiniteMeasurement]


class ScenarioExampleResponse(APIModel):
    station_id: str
    station_name: str
    forecast_origin_date: date
    target_date: date
    source: Literal["project_prepared_cpcb_observations"]
    latest_observation_timestamp: datetime
    source_measurement_timestamp: datetime | None = None
    actual_input_values: dict[str, FiniteMeasurement]
    engineered_feature_vector: dict[str, FiniteMeasurement] | None = None
    eligible: bool | None = None
    eligibility_reasons: list[str] = Field(default_factory=list)
    missing_predictors: list[str] = Field(default_factory=list)


class ForecastHistoryItem(APIModel):
    prediction_id: str
    station_id: str
    forecast_origin_date: date
    target_date: date
    predicted_aqi: FiniteMeasurement
    model_name: str
    model_version: str
    candidate_id: str
    prediction_timestamp: datetime
    latest_observation_timestamp: datetime | None
    data_freshness: str
    prediction_mode: str
    actual_aqi: FiniteMeasurement | None
    actual_observation_timestamp: datetime | None
    absolute_error: FiniteMeasurement | None
    evaluation_status: Literal["pending", "evaluated", "unavailable"]


class ForecastHistoryResponse(APIModel):
    forecasts: list[ForecastHistoryItem]
    metrics: dict[str, object]


class EligibleStationsResponse(APIModel):
    forecast_date: date
    eligible_station_ids: list[str]
    ineligible_station_ids: list[str]
    ineligible_reasons: dict[str, list[str]]
    missing_predictors: dict[str, list[str]] = Field(default_factory=dict)


class StationObservationSummary(APIModel):
    station_id: str
    station_name: str
    agency: str
    location: Literal["not_verified"] = "not_verified"
    first_timestamp: datetime
    latest_timestamp: datetime
    observation_count: int
    available_pollutants: list[str]
    missing_required_cells: int
    invalid_negative_pollutant_cells: int
    daily_aqi: list[dict[str, FiniteMeasurement | str | None]]
