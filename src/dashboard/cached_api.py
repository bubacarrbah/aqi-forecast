"""Short-lived, immutable dashboard API payload caches."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.dashboard.api_client import APIClient


@st.cache_data(ttl=300, show_spinner=False)
def cached_stations(
    base_url: str,
    connect_timeout: float,
    read_timeout: float,
) -> dict[str, Any]:
    client = APIClient(
        base_url,
        connect_timeout_seconds=connect_timeout,
        read_timeout_seconds=read_timeout,
    )
    return client.stations()


@st.cache_data(ttl=300, show_spinner=False)
def cached_data_status(
    base_url: str,
    connect_timeout: float,
    read_timeout: float,
) -> dict[str, Any]:
    client = APIClient(
        base_url,
        connect_timeout_seconds=connect_timeout,
        read_timeout_seconds=read_timeout,
    )
    return client.data_status()


@st.cache_data(ttl=300, show_spinner=False)
def cached_origin_range(
    base_url: str,
    connect_timeout: float,
    read_timeout: float,
    station_id: str,
) -> dict[str, Any]:
    client = APIClient(
        base_url,
        connect_timeout_seconds=connect_timeout,
        read_timeout_seconds=read_timeout,
    )
    return client.forecast_origin_range(station_id)


@st.cache_data(ttl=30, show_spinner=False)
def cached_forecast_history(
    base_url: str,
    connect_timeout: float,
    read_timeout: float,
    station_id: str | None,
    status: str | None,
) -> dict[str, Any]:
    client = APIClient(
        base_url,
        connect_timeout_seconds=connect_timeout,
        read_timeout_seconds=read_timeout,
    )
    return client.forecast_history(station_id=station_id, status=status)


@st.cache_data(ttl=300, show_spinner=False)
def cached_eligible_stations(
    base_url: str,
    connect_timeout: float,
    read_timeout: float,
    forecast_date: str,
    station_id: str | None = None,
) -> dict[str, Any]:
    client = APIClient(
        base_url,
        connect_timeout_seconds=connect_timeout,
        read_timeout_seconds=read_timeout,
    )
    return client.eligible_stations(forecast_date, station_id)


@st.cache_data(ttl=300, show_spinner=False)
def cached_station_observations(
    base_url: str,
    connect_timeout: float,
    read_timeout: float,
    station_id: str,
    start_date: str | None,
    end_date: str | None,
) -> dict[str, Any]:
    client = APIClient(
        base_url,
        connect_timeout_seconds=connect_timeout,
        read_timeout_seconds=read_timeout,
    )
    return client.station_observations(station_id, start_date, end_date)
