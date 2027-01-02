"""Shared product and page header."""

from __future__ import annotations

import html
from datetime import datetime
from typing import Any

import streamlit as st

from src.dashboard.components.status_badges import render_status
from src.dashboard.state import DATASET_INFO_KEY, PREDICTION_META_KEY
from src.dashboard.utils.formatting import format_date


def render_header(
    page_title: str,
    page_description: str,
    api_status: dict[str, Any],
) -> None:
    source_label = "Configured project dataset"
    last_forecast = api_status.get("last_forecast")
    last_request = "No successful forecast yet"
    if isinstance(last_forecast, dict):
        timestamp = last_forecast.get("prediction_timestamp")
        station = last_forecast.get("station_id")
        target = last_forecast.get("target_date")
        last_request = f"Station {station} · target {target}"
        if timestamp:
            last_request += f" · logged {str(timestamp)[:16]} UTC"

    st.markdown(
        """
        <div class="aqi-brand">
          <div class="aqi-brand-mark">AQ</div>
          <div>
            <div class="aqi-brand-name">AQI Forecast</div>
            <div class="aqi-brand-descriptor">DELHI AIR INTELLIGENCE</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(f"## {html.escape(page_title)}")
    st.markdown(
        f'<p class="aqi-page-description">{html.escape(page_description)}</p>',
        unsafe_allow_html=True,
    )
    api_col, model_col, source_col, prediction_col = st.columns(4)
    with api_col:
        render_status(
            "API process",
            "available" if api_status.get("api_available") else "unavailable",
        )
    with model_col:
        render_status(
            "Model",
            (
                "ready"
                if api_status.get("model_ready") is True
                else "not_ready"
                if api_status.get("model_ready") is False
                else "unknown"
            ),
        )
    with source_col:
        render_status(
            "Data source",
            "project_dataset",
            source_label,
        )
    with prediction_col:
        st.caption("Last successful prediction")
        st.markdown(
            f"**{html.escape(last_request)}**"
        )
    st.divider()
