"""Automatic station forecast workspace."""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
import streamlit as st

from src.dashboard.api_client import APIClient, APIClientError
from src.dashboard.components.alerts import render_eligibility_details
from src.dashboard.config import DashboardConfig
from src.dashboard.cached_api import (
    cached_data_status,
    cached_eligible_stations,
    cached_origin_range,
    cached_stations,
)
from src.dashboard.utils.aqi_display import aqi_category


def ordered_station_ids(
    stations: list[dict[str, Any]],
    eligible_station_ids: list[str],
) -> list[str]:
    available = [str(row["station_id"]) for row in stations]
    eligible = [
        station_id
        for station_id in eligible_station_ids
        if station_id in available
    ]
    return eligible + [
        station_id
        for station_id in available
        if station_id not in eligible
    ]


def render(config: DashboardConfig, api_status: dict[str, Any]) -> None:
    st.info("Automatic forecasts use saved CPCB observations from the project dataset.")
    if not api_status.get("api_available"):
        st.error(api_status.get("message", "The API is unavailable."))
        return
    if api_status.get("model_ready") is not True:
        st.warning("Candidate 03 is not ready. Automatic forecasts are unavailable.")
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
        status = cached_data_status(
            config.api_base_url,
            config.connect_timeout_seconds,
            config.read_timeout_seconds,
        )
    except APIClientError as error:
        st.error(f"Could not load project observations: {error}")
        return
    if not status.get("available"):
        st.error("The configured observations dataset is unavailable.")
        return
    st.warning(
        "Historical dataset — the newest observation is "
        f"{status.get('latest_timestamp', 'unavailable')}. "
        "This is not a live or current forecast."
    )

    stations = station_payload["stations"]
    if not stations:
        st.info("No stations are available in the configured dataset.")
        return
    labels = {
        row["station_id"]: f"{row['station_name']} · {row['station_id']}"
        for row in stations
    }
    latest_dataset_date = str(status["latest_timestamp"])[:10]
    try:
        eligibility = cached_eligible_stations(
            config.api_base_url,
            config.connect_timeout_seconds,
            config.read_timeout_seconds,
            latest_dataset_date,
        )
    except APIClientError as error:
        st.error(f"Could not determine eligible default stations: {error}")
        return
    eligible_ids = eligibility.get("eligible_station_ids", [])
    if not eligible_ids:
        st.warning(
            "No station is eligible for the latest available forecast date. "
            "Use Historical Forecast Explorer for a different eligible origin."
        )
        return
    ordered_ids = ordered_station_ids(stations, eligible_ids)
    station_id = st.selectbox(
        "Monitoring station",
        ordered_ids,
        index=0,
        format_func=lambda value: labels[value],
    )
    station = next(row for row in stations if row["station_id"] == station_id)
    latest = station.get("latest_observation_timestamp")
    if latest:
        latest_date = date.fromisoformat(str(latest)[:10])
    else:
        latest_date = date.fromisoformat(str(status["latest_timestamp"])[:10])
    st.caption(
        f"Latest available observation for this station: {latest or 'unavailable'}"
    )
    try:
        origin_range = cached_origin_range(
            config.api_base_url,
            config.connect_timeout_seconds,
            config.read_timeout_seconds,
            station_id,
        )
    except APIClientError as error:
        st.error(f"Could not determine safe origin dates: {error}")
        return
    earliest = date.fromisoformat(origin_range["earliest_origin_date"])
    latest_origin = date.fromisoformat(origin_range["latest_origin_date"])
    forecast_date = st.date_input(
        "Forecast origin date",
        value=latest_origin,
        min_value=earliest,
        max_value=latest_origin,
        help="Only dates with at least seven prior context days are offered.",
    )
    st.caption(
        f"Forecast target date: {date.fromordinal(forecast_date.toordinal() + 1).isoformat()}"
    )
    regenerate = st.checkbox(
        "Deliberately regenerate this forecast",
        value=False,
        help="Unchecked requests return or reuse an identical persistent forecast.",
    )
    if st.button("Generate automatic station forecast", type="primary"):
        with st.spinner("Validating observations and generating the station forecast..."):
            try:
                result = client.forecast_station(
                    station_id,
                    forecast_date.isoformat(),
                    regenerate=regenerate,
                )
            except APIClientError as error:
                st.error(f"Forecast request failed: {error}")
            else:
                st.session_state["automatic_forecast_result"] = result

    result = st.session_state.get("automatic_forecast_result")
    if not result:
        return
    predictions = pd.DataFrame(result.get("predictions", []))
    eligibility = pd.DataFrame(result.get("eligibility", []))
    if predictions.empty:
        st.error("No prediction was returned.")
        if not eligibility.empty:
            row = eligibility.loc[eligibility["station_id"] == station_id]
            if not row.empty:
                render_eligibility_details(row.iloc[0].to_dict())
        return
    row = predictions.iloc[0]
    left, middle, right = st.columns(3)
    left.metric("Predicted AQI", f"{float(row['predicted_aqi']):.1f}")
    middle.metric("CPCB display category", aqi_category(float(row["predicted_aqi"])))
    right.metric("Forecast target", str(row["target_date"]))
    st.caption(
        "Automatic station forecast based on saved project observations; "
        "not a current CPCB forecast."
    )
