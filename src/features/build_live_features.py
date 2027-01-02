"""Prepare target-independent live features for Candidate 03 at 23:00 IST."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from src.features.aqi import REQUIRED_COLUMNS, calculate_daily_station_aqi
from src.features.build_features import (
    DAILY_CUTOFF,
    INDIA_TIMEZONE,
    _as_ist_timestamps,
    build_predictor_features,
)
from src.features.experimental_features import build_experimental_predictors
from src.models.candidate_03 import FEATURE_NAMES, validate_feature_order


HISTORICAL_AQI_DAYS = 7
CPCB_TRAILING_WINDOW = pd.Timedelta(hours=24)
HOURLY_BINS_PER_DAY = 24
LIVE_FEATURE_COLUMNS = ("station_id", "date", *FEATURE_NAMES)


@dataclass(frozen=True)
class EligibilityPolicy:
    """Explicit operational gates; these do not change CPCB AQI requirements.

    ``minimum_current_day_hourly_observations`` counts distinct local-hour bins
    from 00:00 through 23:00 IST. ``minimum_historical_context_days`` counts
    dates with at least one observation among D-7 through D-1.
    ``max_cpcb_warmup_observation_gap`` is an operational feed-coverage rule:
    for each available daily AQI row from D-7 through D, no gap in its trailing
    24-hour input window may exceed this duration. Its default of two hours
    tolerates irregular sampling and one absent hourly record; it is not a
    CPCB-mandated percentage or sampling cadence. CPCB independently applies
    its pollutant-specific validity rules.
    """

    max_latest_observation_age: timedelta | pd.Timedelta
    minimum_current_day_hourly_observations: int
    require_valid_current_day_aqi: bool
    minimum_historical_context_days: int
    max_cpcb_warmup_observation_gap: timedelta | pd.Timedelta = timedelta(hours=2)

    def __post_init__(self) -> None:
        try:
            maximum_age = pd.Timedelta(self.max_latest_observation_age)
        except (TypeError, ValueError) as error:
            raise ValueError("max_latest_observation_age must be a duration.") from error
        if pd.isna(maximum_age) or maximum_age < pd.Timedelta(0):
            raise ValueError("max_latest_observation_age must be non-negative.")
        object.__setattr__(self, "max_latest_observation_age", maximum_age)

        if (
            isinstance(self.minimum_current_day_hourly_observations, bool)
            or not isinstance(self.minimum_current_day_hourly_observations, int)
            or not 0 <= self.minimum_current_day_hourly_observations
            <= HOURLY_BINS_PER_DAY
        ):
            raise ValueError(
                "minimum_current_day_hourly_observations must be between 0 and 24."
            )
        if not isinstance(self.require_valid_current_day_aqi, bool):
            raise ValueError("require_valid_current_day_aqi must be a bool.")
        if (
            isinstance(self.minimum_historical_context_days, bool)
            or not isinstance(self.minimum_historical_context_days, int)
            or not 0 <= self.minimum_historical_context_days <= HISTORICAL_AQI_DAYS
        ):
            raise ValueError(
                "minimum_historical_context_days must be between 0 and 7."
            )
        try:
            maximum_gap = pd.Timedelta(self.max_cpcb_warmup_observation_gap)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "max_cpcb_warmup_observation_gap must be a duration."
            ) from error
        if pd.isna(maximum_gap) or maximum_gap <= pd.Timedelta(0):
            raise ValueError(
                "max_cpcb_warmup_observation_gap must be greater than zero."
            )
        object.__setattr__(self, "max_cpcb_warmup_observation_gap", maximum_gap)


def _normalize_forecast_date(
    value: date | datetime | str | pd.Timestamp,
) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        raise ValueError("forecast_date must be a valid calendar date.")
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize(INDIA_TIMEZONE)
    else:
        timestamp = timestamp.tz_convert(INDIA_TIMEZONE)
    normalized = timestamp.normalize()
    if timestamp != normalized:
        raise ValueError("forecast_date must identify a local calendar date.")
    return normalized


def _normalize_hourly_inputs(
    historical_hourly_observations: pd.DataFrame,
    latest_hourly_observations: pd.DataFrame,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for label, observations in (
        ("historical_hourly_observations", historical_hourly_observations),
        ("latest_hourly_observations", latest_hourly_observations),
    ):
        if not isinstance(observations, pd.DataFrame):
            raise TypeError(f"{label} must be a pandas DataFrame.")
        if observations.columns.has_duplicates:
            duplicates = observations.columns[
                observations.columns.duplicated()
            ].tolist()
            raise ValueError(f"{label} has duplicate column names: {duplicates}")
        missing = sorted(set(REQUIRED_COLUMNS) - set(observations.columns))
        if missing and not observations.empty:
            raise ValueError(f"{label} is missing required columns: {missing}")
        frames.append(observations.copy())

    combined = pd.concat(frames, ignore_index=True, sort=False)
    for column in REQUIRED_COLUMNS:
        if column not in combined.columns:
            combined[column] = pd.Series(dtype="object")
    combined["station_id"] = combined["station_id"].astype("string")
    invalid_station = combined["station_id"].isna() | combined[
        "station_id"
    ].str.strip().eq("")
    if invalid_station.any():
        raise ValueError(
            f"Hourly observations contain {int(invalid_station.sum())} invalid "
            "station_id value(s)."
        )

    timestamps = _as_ist_timestamps(combined["timestamp"], errors="coerce")
    invalid_timestamp = timestamps.isna()
    if invalid_timestamp.any():
        raise ValueError(
            f"Hourly observations contain {int(invalid_timestamp.sum())} invalid "
            "timestamp value(s)."
        )
    combined["timestamp"] = timestamps

    duplicates = combined.duplicated(["station_id", "timestamp"], keep=False)
    if duplicates.any():
        examples = (
            combined.loc[duplicates, ["station_id", "timestamp"]]
            .drop_duplicates()
            .head(5)
            .to_dict("records")
        )
        raise ValueError(
            "Hourly observations contain duplicate station/timestamp keys: "
            f"{examples}"
        )
    return combined


def _empty_feature_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "station_id": pd.Series(dtype="string"),
            "date": pd.Series(dtype=f"datetime64[ns, {INDIA_TIMEZONE}]"),
            **{name: pd.Series(dtype="float64") for name in FEATURE_NAMES},
        }
    )


def _warmup_coverage(
    station_observations: pd.DataFrame,
    *,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
) -> pd.Timedelta:
    """Measure the largest timestamp gap, including both window boundaries."""
    timestamps = station_observations.loc[
        (station_observations["timestamp"] >= window_start)
        & (station_observations["timestamp"] <= window_end),
        "timestamp",
    ]
    points = pd.DatetimeIndex(
        [window_start, *timestamps.tolist(), window_end]
    ).drop_duplicates().sort_values()
    return points.to_series().diff().max()


def build_live_features(
    historical_hourly_observations: pd.DataFrame,
    latest_hourly_observations: pd.DataFrame,
    forecast_date: date | datetime | str | pd.Timestamp,
    eligibility_policy: EligibilityPolicy,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build eligible station features for date D using data no later than 23:00 IST.

    Naive observation timestamps are interpreted as Asia/Kolkata, matching the
    existing CPCB and offline feature pipeline. Timezone-aware timestamps are
    converted to Asia/Kolkata before dates and the cutoff are applied. The
    hourly input schema must include the CPCB ``REQUIRED_COLUMNS``; environmental
    feature source columns may be absent and will remain missing as in training.

    For each available daily AQI row from D-7 through D, the builder checks
    the selected calculation timestamp (latest observation at or before 23:00
    IST) and its preceding 24-hour CPCB window. The largest gap between
    observations, including the window boundaries, must be no more than the
    policy's operational maximum gap. This guards against truncated warm-up
    data without asserting a CPCB hourly-coverage percentage. CPCB's own
    per-pollutant reading rules still determine whether an AQI is valid. A
    missing station-day remains missing and is reported as missing context;
    historical input should cover D-7 through D-1 and latest input supplies D.
    The first return value includes only eligible rows; the second gives
    eligibility and data-quality details for every station in either input.
    """
    if not isinstance(eligibility_policy, EligibilityPolicy):
        raise TypeError("eligibility_policy must be an EligibilityPolicy.")
    day = _normalize_forecast_date(forecast_date)
    cutoff = day + DAILY_CUTOFF
    context_start = day - pd.Timedelta(days=HISTORICAL_AQI_DAYS)
    context_end = day - pd.Timedelta(days=1)

    combined = _normalize_hourly_inputs(
        historical_hourly_observations, latest_hourly_observations
    )
    station_ids = sorted(combined["station_id"].astype(str).unique().tolist())
    combined["local_date"] = combined["timestamp"].dt.normalize()
    after_cutoff = combined["timestamp"] > cutoff
    excluded_counts = (
        combined.loc[after_cutoff].groupby("station_id", sort=False).size().to_dict()
    )
    usable = combined.loc[~after_cutoff].copy()

    current_day = usable.loc[usable["local_date"] == day]
    hourly_bins = current_day["timestamp"].dt.floor("h")
    coverage_by_station = hourly_bins.groupby(current_day["station_id"]).nunique()
    latest_by_station = usable.groupby("station_id", sort=False)["timestamp"].max()
    history = usable.loc[
        (usable["local_date"] >= context_start)
        & (usable["local_date"] <= context_end)
    ]
    history_dates_by_station = {
        station_id: set(group["local_date"].dt.date)
        for station_id, group in history.groupby("station_id", sort=False)
    }
    daily_aqi = pd.DataFrame()
    predictor_rows = pd.DataFrame()
    if not usable.empty:
        daily_aqi = calculate_daily_station_aqi(usable)
        daily_aqi = daily_aqi.rename(columns={"calculation_timestamp": "timestamp"})
        daily_input = daily_aqi.loc[
            :, ["station_id", "station_name", "agency", "date", "aqi"]
        ]
        baseline_predictors = build_predictor_features(daily_input, usable)
        all_predictors = build_experimental_predictors(
            baseline_predictors, usable
        )
        predictor_rows = all_predictors.loc[
            all_predictors["date"] == day,
            ["station_id", "date", *FEATURE_NAMES],
        ].copy()

    current_aqi_by_station: dict[
        str, tuple[float | None, str | None, int | None]
    ] = {}
    if not daily_aqi.empty:
        current_daily = daily_aqi.loc[daily_aqi["date"] == day]
        for row in current_daily.itertuples(index=False):
            value = None if pd.isna(row.aqi) else float(row.aqi)
            count = (
                None
                if pd.isna(row.valid_pollutant_count)
                else int(row.valid_pollutant_count)
            )
            current_aqi_by_station[str(row.station_id)] = (
                value,
                str(row.aqi_status),
                count,
            )

    predictor_by_station = {
        str(row.station_id): row
        for row in predictor_rows.itertuples(index=False)
    }
    report_rows: list[dict[str, Any]] = []
    eligible_ids: set[str] = set()
    expected_history_dates = {
        (context_start + pd.Timedelta(days=offset)).date()
        for offset in range(HISTORICAL_AQI_DAYS)
    }
    for station_id in station_ids:
        reasons: list[str] = []
        latest_timestamp = latest_by_station.get(station_id, pd.NaT)
        latest_age = (
            cutoff - latest_timestamp if not pd.isna(latest_timestamp) else pd.NaT
        )
        current_hour_count = int(coverage_by_station.get(station_id, 0))
        observed_history_dates = history_dates_by_station.get(station_id, set())
        missing_history_dates = sorted(
            value.isoformat()
            for value in expected_history_dates - observed_history_dates
        )
        history_day_count = len(observed_history_dates)
        context_daily_rows = daily_aqi.loc[
            (daily_aqi["station_id"] == station_id)
            & (daily_aqi["date"] >= context_start)
            & (daily_aqi["date"] <= day)
        ]
        station_observations = usable.loc[usable["station_id"] == station_id]
        warmup_windows: list[dict[str, Any]] = []
        for daily_row in context_daily_rows.itertuples(index=False):
            window_end = daily_row.timestamp
            window_start = window_end - CPCB_TRAILING_WINDOW
            maximum_gap = _warmup_coverage(
                station_observations,
                window_start=window_start,
                window_end=window_end,
            )
            warmup_windows.append(
                {
                    "date": daily_row.date,
                    "window_start": window_start,
                    "window_end": window_end,
                    "maximum_gap": maximum_gap,
                }
            )
        warmup_max_gap = (
            max(window["maximum_gap"] for window in warmup_windows)
            if warmup_windows
            else pd.NaT
        )
        incomplete_warmup_dates = [
            window["date"].date().isoformat()
            for window in warmup_windows
            if window["maximum_gap"]
            > eligibility_policy.max_cpcb_warmup_observation_gap
        ]
        worst_warmup_window = (
            max(warmup_windows, key=lambda window: window["maximum_gap"])
            if warmup_windows
            else None
        )
        has_cpcb_warmup = bool(warmup_windows) and not incomplete_warmup_dates
        current_aqi, aqi_status, valid_pollutant_count = current_aqi_by_station.get(
            station_id, (None, None, None)
        )

        if pd.isna(latest_timestamp):
            reasons.append("no_observations_by_cutoff")
        elif latest_age > eligibility_policy.max_latest_observation_age:
            reasons.append("latest_observation_stale")
        if current_hour_count == 0:
            reasons.append("no_current_day_observations")
        if (
            current_hour_count
            < eligibility_policy.minimum_current_day_hourly_observations
        ):
            reasons.append("insufficient_current_day_hourly_coverage")
        if (
            eligibility_policy.require_valid_current_day_aqi
            and current_aqi is None
        ):
            reasons.append("invalid_current_day_aqi")
        if (
            history_day_count
            < eligibility_policy.minimum_historical_context_days
        ):
            reasons.append("insufficient_historical_context")
        if not warmup_windows:
            reasons.append("cpcb_warmup_windows_unavailable")
        elif not has_cpcb_warmup:
            reasons.append("insufficient_cpcb_warmup_coverage")
        if station_id not in predictor_by_station:
            reasons.append("current_day_feature_row_unavailable")
        else:
            row_features = np.asarray(
                [
                    getattr(predictor_by_station[station_id], name)
                    for name in FEATURE_NAMES
                ],
                dtype="float64",
            )
            if np.isinf(row_features).any():
                infinite_names = [
                    name
                    for name, value in zip(FEATURE_NAMES, row_features, strict=True)
                    if np.isinf(value)
                ]
                raise ValueError(
                    f"Live features contain infinite values for station "
                    f"{station_id}: {infinite_names}"
                )
            missing_predictors = [
                name
                for name, value in zip(FEATURE_NAMES, row_features, strict=True)
                if np.isnan(value)
            ]
            missing_predictor_count = len(missing_predictors)
        if station_id not in predictor_by_station:
            missing_predictors = list(FEATURE_NAMES)
            missing_predictor_count = len(FEATURE_NAMES)

        if not reasons:
            eligible_ids.add(station_id)
        report_rows.append(
            {
                "station_id": station_id,
                "forecast_date": day,
                "eligible": not reasons,
                "eligibility_reasons": reasons,
                "latest_observation_timestamp": latest_timestamp,
                "latest_observation_age_minutes": (
                    float(latest_age.total_seconds() / 60)
                    if not pd.isna(latest_age)
                    else np.nan
                ),
                "current_day_hourly_bins": current_hour_count,
                "current_day_missing_hourly_bins": (
                    HOURLY_BINS_PER_DAY - current_hour_count
                ),
                "current_day_aqi": current_aqi,
                "current_day_aqi_status": aqi_status,
                "valid_current_day_pollutant_count": valid_pollutant_count,
                "historical_context_days_observed": history_day_count,
                "historical_context_missing_dates": missing_history_dates,
                "cpcb_warmup_available": bool(has_cpcb_warmup),
                "cpcb_warmup_dates_checked": [
                    window["date"].date().isoformat()
                    for window in warmup_windows
                ],
                "cpcb_warmup_incomplete_dates": incomplete_warmup_dates,
                "cpcb_warmup_worst_gap_window_start": (
                    worst_warmup_window["window_start"]
                    if worst_warmup_window
                    else pd.NaT
                ),
                "cpcb_warmup_worst_gap_window_end": (
                    worst_warmup_window["window_end"]
                    if worst_warmup_window
                    else pd.NaT
                ),
                "cpcb_warmup_max_observation_gap_minutes": (
                    float(warmup_max_gap.total_seconds() / 60)
                    if not pd.isna(warmup_max_gap)
                    else np.nan
                ),
                "cpcb_warmup_max_allowed_gap_minutes": float(
                    eligibility_policy.max_cpcb_warmup_observation_gap.total_seconds()
                    / 60
                ),
                "rows_excluded_after_forecast_cutoff": int(
                    excluded_counts.get(station_id, 0)
                ),
                "missing_predictor_count": missing_predictor_count,
                "missing_predictors": missing_predictors,
            }
        )

    if predictor_rows.empty or not eligible_ids:
        features = _empty_feature_frame()
    else:
        features = predictor_rows.loc[
            predictor_rows["station_id"].astype(str).isin(eligible_ids),
            list(LIVE_FEATURE_COLUMNS),
        ].copy()
        validate_feature_order(list(features.columns[2:]))
        features = features.sort_values(
            ["station_id", "date"], kind="stable"
        ).reset_index(drop=True)

    eligibility_report = pd.DataFrame(report_rows)
    return features, eligibility_report
