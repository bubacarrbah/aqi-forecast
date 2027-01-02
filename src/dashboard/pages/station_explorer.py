"""Environmental station exploration using verified project metadata."""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from src.dashboard.api_client import APIClient, APIClientError
from src.dashboard.cached_api import (
    cached_data_status,
    cached_station_observations,
    cached_stations,
)
from src.dashboard.config import DashboardConfig
from src.dashboard.utils.visualization import apply_chart_theme


def render(config: DashboardConfig, api_status: dict[str, Any]) -> None:
    if not api_status.get("api_available"):
        st.error("Station information is unavailable because the API is unreachable.")
        return
    try:
        payload = cached_stations(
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
        st.error(f"Could not retrieve station information: {error}")
        return

    rows = payload["stations"]
    if not rows:
        st.info("No stations are available in the configured dataset.")
        return

    st.warning(
        "Historical saved dataset: station observations and AQI are not live measurements."
    )
    search = st.text_input("Search stations", placeholder="Name or station ID")
    filtered = [
        row
        for row in rows
        if not search
        or search.casefold() in row["station_name"].casefold()
        or search.casefold() in row["station_id"].casefold()
    ]

    labels = {
        row["station_id"]: f"{row['station_name']} · {row['station_id']}"
        for row in filtered
    }
    if not filtered:
        st.info("No station matches the current search.")
        return

    station_id = st.selectbox(
        "Monitoring station",
        [row["station_id"] for row in filtered],
        format_func=lambda value: labels[value],
        key="station_explorer_selected",
    )
    station = next(row for row in rows if row["station_id"] == station_id)
    first_allowed = date(2010, 1, 1)
    latest_allowed = date.fromisoformat(str(station["latest_observation_timestamp"])[:10])
    date_range = st.date_input(
        "Historical date range",
        value=(latest_allowed, latest_allowed),
        min_value=first_allowed,
        max_value=latest_allowed,
        key="station_explorer_dates",
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date = end_date = date_range

    try:
        summary = cached_station_observations(
            config.api_base_url,
            config.connect_timeout_seconds,
            config.read_timeout_seconds,
            station_id,
            start_date.isoformat(),
            end_date.isoformat(),
        )
    except APIClientError as error:
        st.error(f"Could not retrieve station observations: {error}")
        return

    cards = st.columns(4)
    cards[0].metric("Station", summary["station_name"])
    cards[1].metric("Observation rows", f"{summary['observation_count']:,}")
    cards[2].metric(
        "Coverage",
        f"{str(summary['first_timestamp'])[:10]} – "
        f"{str(summary['latest_timestamp'])[:10]}",
    )
    cards[3].metric(
        "Coordinates",
        "Not verified",
        help="No verified latitude or longitude metadata exists in the project.",
    )

    st.caption(
        f"Station ID {station_id} · Agency {summary['agency']} · "
        f"Dataset ends {status.get('latest_timestamp', 'unavailable')}."
    )

    daily = pd.DataFrame(summary["daily_aqi"])
    if not daily.empty:
        daily["date"] = pd.to_datetime(daily["date"])
        valid = daily.loc[daily["aqi"].notna()].copy()
        if not valid.empty:
            figure = px.line(
                valid,
                x="date",
                y="aqi",
                title=f"Historical CPCB AQI · {summary['station_name']}",
                labels={"date": "Date (IST)", "aqi": "CPCB AQI"},
                color_discrete_sequence=["#167D83"],
            )
            figure.update_traces(connectgaps=False)
            st.plotly_chart(
                apply_chart_theme(figure),
                key="station_explorer_aqi",
            )
        else:
            st.info("No valid CPCB daily AQI values exist in this date range.")

    available = summary["available_pollutants"]
    left, right = st.columns(2)
    left.metric(
        "Available pollutants",
        f"{len(available)} / 7",
    )
    right.metric(
        "Negative pollutant readings",
        f"{summary['invalid_negative_pollutant_cells']:,}",
    )
    if available:
        st.subheader("Available pollutant measurements")
        st.markdown("\n".join(f"- {name}" for name in available))

    st.subheader("Station comparison")
    comparison_ids = st.multiselect(
        "Compare stations",
        [row["station_id"] for row in rows],
        default=[station_id],
        max_selections=4,
        key="station_comparison_ids",
    )
    comparison = []
    for compare_id in comparison_ids:
        try:
            compare = cached_station_observations(
                config.api_base_url,
                config.connect_timeout_seconds,
                config.read_timeout_seconds,
                compare_id,
                start_date.isoformat(),
                end_date.isoformat(),
            )
        except APIClientError:
            continue
        station_name = compare["station_name"]
        for row in compare["daily_aqi"]:
            if row["aqi"] is not None:
                comparison.append(
                    {
                        "Date": row["date"],
                        "Station": station_name,
                        "AQI": row["aqi"],
                    }
                )
    comparison_frame = pd.DataFrame(comparison)
    if not comparison_frame.empty:
        comparison_frame["Date"] = pd.to_datetime(comparison_frame["Date"])
        figure = px.line(
            comparison_frame,
            x="Date",
            y="AQI",
            color="Station",
            title="Historical station AQI comparison",
            labels={"Date": "Date (IST)", "AQI": "CPCB AQI"},
        )
        st.plotly_chart(apply_chart_theme(figure), key="station_comparison_aqi")
    else:
        st.info(
            "No valid overlapping daily AQI values are available for comparison."
        )
