"""Dataset-level quality and automatic forecast eligibility diagnostics."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.dashboard.api_client import APIClient, APIClientError
from src.dashboard.config import DashboardConfig
from src.dashboard.cached_api import cached_data_status, cached_stations


def render(config: DashboardConfig, api_status: dict[str, Any]) -> None:
    if not api_status.get("api_available"):
        st.error("Data quality is unavailable because the API is unreachable.")
        return
    client = APIClient(
        config.api_base_url,
        connect_timeout_seconds=config.connect_timeout_seconds,
        read_timeout_seconds=config.read_timeout_seconds,
    )
    try:
        status = cached_data_status(
            config.api_base_url,
            config.connect_timeout_seconds,
            config.read_timeout_seconds,
        )
        stations = cached_stations(
            config.api_base_url,
            config.connect_timeout_seconds,
            config.read_timeout_seconds,
        )
    except APIClientError as error:
        st.error(f"Could not retrieve dataset quality: {error}")
        return
    if not status["available"]:
        st.error("The configured observations dataset is unavailable.")
        return
    cards = st.columns(4)
    cards[0].metric("Observation rows", f"{status['observation_count']:,}")
    cards[1].metric("Available stations", status["station_count"])
    cards[2].metric("First timestamp", str(status.get("first_timestamp", "—"))[:16])
    cards[3].metric("Latest timestamp", str(status.get("latest_timestamp", "—"))[:16])
    st.warning(
        status.get("stale_warning")
        or "The dataset freshness status is not marked stale."
    )
    st.caption(
        f"Missing required metadata cells: {status.get('missing_required_cells', 0):,}. "
        f"Source format: {status['format']}. "
        f"Freshness: {status['freshness']}."
    )

    table = pd.DataFrame(stations["stations"])
    st.subheader("Station availability")
    if not table.empty:
        st.dataframe(
            table.rename(
                columns={
                    "station_id": "Station ID",
                    "station_name": "Station",
                    "agency": "Agency",
                    "observation_count": "Observation rows",
                    "latest_observation_timestamp": "Latest observation",
                }
            ),
            hide_index=True,
        )

    st.subheader("Station forecast eligibility")
    result = st.session_state.get("automatic_forecast_result")
    if not result:
        st.info("Generate an automatic forecast to see the backend eligibility report.")
        return
    eligibility = pd.DataFrame(result.get("eligibility", []))
    if eligibility.empty:
        st.info("The API returned no station eligibility records.")
        return
    eligible = int(eligibility["eligible"].sum())
    left, right = st.columns(2)
    left.metric("Eligible", eligible)
    right.metric("Ineligible", len(eligibility) - eligible)
    st.dataframe(
        eligibility[
            [
                "station_id",
                "eligible",
                "eligibility_reasons",
                "latest_observation_timestamp",
                "current_day_hourly_bins",
                "historical_context_days_observed",
                "missing_predictor_count",
            ]
        ].rename(
            columns={
                "station_id": "Station ID",
                "eligible": "Eligible",
                "eligibility_reasons": "Backend reasons",
                "latest_observation_timestamp": "Latest observation",
                "current_day_hourly_bins": "Forecast-day hourly bins",
                "historical_context_days_observed": "Historical context days",
                "missing_predictor_count": "Missing predictors",
            }
        ),
        hide_index=True,
    )
