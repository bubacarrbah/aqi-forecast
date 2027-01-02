"""Historical reconstruction workspace with leakage-safe origin-date selection."""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from src.dashboard.api_client import APIClient, APIClientError
from src.dashboard.components.alerts import render_eligibility_details
from src.dashboard.config import DashboardConfig
from src.dashboard.cached_api import (
    cached_eligible_stations,
    cached_origin_range,
    cached_stations,
)
from src.dashboard.utils.aqi_display import aqi_category


def default_historical_station_id(
    stations: list[dict[str, Any]],
    eligibility: dict[str, Any],
) -> str | None:
    """Choose the first listed station the API confirms eligible for the origin."""
    eligible_ids = set(eligibility.get("eligible_station_ids", []))
    return next(
        (
            str(station["station_id"])
            for station in stations
            if str(station["station_id"]) in eligible_ids
        ),
        None,
    )


def render(config: DashboardConfig, api_status: dict[str, Any]) -> None:
    st.info(
        "Historical reconstructions use observations at or before 23:00 IST on "
        "the selected origin date only."
    )
    if not api_status.get("api_available") or api_status.get("model_ready") is not True:
        st.error("Historical forecasting requires a reachable, ready API.")
        return
    client = APIClient(
        config.api_base_url,
        connect_timeout_seconds=config.connect_timeout_seconds,
        read_timeout_seconds=config.read_timeout_seconds,
    )
    try:
        station_payload = cached_stations(
            config.api_base_url,
            config.connect_timeout_seconds,
            config.read_timeout_seconds,
        )
    except APIClientError as error:
        st.error(f"Could not load stations: {error}")
        return
    stations = station_payload["stations"]
    if not stations:
        st.error("No stations are available in the configured observations dataset.")
        return
    latest_dates = [
        pd.Timestamp(row["latest_observation_timestamp"]).date()
        for row in stations
        if row.get("latest_observation_timestamp")
    ]
    if not latest_dates:
        st.error("The configured dataset has no usable station observation dates.")
        return
    default_origin = max(latest_dates)
    try:
        latest_eligibility = cached_eligible_stations(
            config.api_base_url,
            config.connect_timeout_seconds,
            config.read_timeout_seconds,
            default_origin.isoformat(),
        )
    except APIClientError as error:
        st.error(f"Could not determine an eligible historical default: {error}")
        return
    eligible_default = default_historical_station_id(stations, latest_eligibility)
    labels = {
        row["station_id"]: f"{row['station_name']} · {row['station_id']}"
        for row in stations
    }
    station_ids = [row["station_id"] for row in stations]
    default_station = eligible_default or station_ids[0]
    station_id = st.selectbox(
        "Historical station",
        station_ids,
        index=station_ids.index(default_station),
        format_func=lambda value: labels[value],
        key="historical_station",
    )
    try:
        range_info = cached_origin_range(
            config.api_base_url,
            config.connect_timeout_seconds,
            config.read_timeout_seconds,
            station_id,
        )
    except APIClientError as error:
        st.error(f"Could not determine safe origin dates: {error}")
        return
    earliest = date.fromisoformat(range_info["earliest_origin_date"])
    latest = date.fromisoformat(range_info["latest_origin_date"])
    stored_origin = st.session_state.get("historical_origin")
    clamped_origin = False
    if isinstance(stored_origin, date):
        if stored_origin < earliest or stored_origin > latest:
            st.session_state["historical_origin"] = latest
            clamped_origin = True
            stored_origin = latest
    origin_default = (
        stored_origin
        if isinstance(stored_origin, date)
        else min(default_origin, latest)
    )
    origin_default = max(earliest, origin_default)
    origin = st.date_input(
        "Forecast origin date",
        value=origin_default,
        min_value=earliest,
        max_value=latest,
        key="historical_origin",
    )
    if clamped_origin:
        st.info(
            "The previous origin was outside this station's observation range, "
            f"so its latest available date ({latest.isoformat()}) is selected."
        )
    try:
        selected_eligibility = cached_eligible_stations(
            config.api_base_url,
            config.connect_timeout_seconds,
            config.read_timeout_seconds,
            origin.isoformat(),
            station_id,
        )
    except APIClientError as error:
        st.error(f"Could not validate this station and origin: {error}")
        return
    is_eligible = station_id in selected_eligibility.get("eligible_station_ids", [])
    if not is_eligible:
        reasons = selected_eligibility.get("ineligible_reasons", {}).get(
            station_id, ["no_valid_historical_forecast"]
        )
        st.error(
            f"{labels[station_id]} cannot produce a valid historical forecast "
            f"for {origin.isoformat()}: {', '.join(reasons)}."
        )
        if (
            origin == default_origin
            and not latest_eligibility.get("eligible_station_ids")
        ):
            st.info(
                "No station is eligible at the latest dataset origin. Choose an "
                "earlier origin date or another station; ineligible stations remain "
                "available for inspection."
            )
    target = date.fromordinal(origin.toordinal() + 1)
    st.caption(
        f"Target date: {target.isoformat()} · "
        f"Latest station observation: {range_info['latest_observation_timestamp']}"
    )
    if st.button(
        "Reconstruct historical forecast",
        type="primary",
        disabled=not is_eligible,
    ):
        try:
            result = client.forecast_station(
                station_id,
                origin.isoformat(),
                regenerate=True,
            )
        except APIClientError as error:
            st.error(f"Historical reconstruction failed: {error}")
            return
        st.session_state["historical_reconstruction"] = result

    result = st.session_state.get("historical_reconstruction")
    if not result:
        return
    predictions = pd.DataFrame(result.get("predictions", []))
    eligibility = pd.DataFrame(result.get("eligibility", []))
    if predictions.empty:
        st.error("No prediction was reconstructed.")
        if not eligibility.empty:
            row = eligibility.loc[eligibility["station_id"] == station_id]
            if not row.empty:
                render_eligibility_details(row.iloc[0].to_dict())
        return
    row = predictions.iloc[0]
    left, middle, right = st.columns(3)
    left.metric("Predicted AQI", f"{float(row['predicted_aqi']):.1f}")
    middle.metric("CPCB category", aqi_category(float(row["predicted_aqi"])))
    right.metric("Target date", str(row["target_date"]))
    st.caption(
        "Historical reconstruction: this result is not a current forecast and "
        "was generated only from observations available through the origin cutoff."
    )
