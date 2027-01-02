"""Navigation and API/data source status."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.dashboard.components.status_badges import render_status
from src.dashboard.config import DashboardConfig
PAGES = (
    "Overview",
    "Forecasts",
    "Historical Forecast Explorer",
    "Forecast History",
    "Station Explorer",
    "Data Quality",
    "Model Insights",
    "Manual Prediction",
    "About & Methodology",
)
def render_sidebar(
    config: DashboardConfig, api_status: dict[str, Any]
) -> str:
    with st.sidebar:
        st.markdown("### AQI Forecast")
        st.caption("Delhi Air Intelligence")
        page = st.radio(
            "Navigate",
            PAGES,
            label_visibility="collapsed",
            key="dashboard_page",
        )
        st.divider()
        st.markdown("#### Service status")
        render_status(
            "API process",
            "available" if api_status.get("api_available") else "unavailable",
        )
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
        st.caption(api_status.get("message", ""))
        st.divider()
        st.markdown("#### Data source")
        st.caption(
            "Automatic forecasts read the configured prepared CPCB dataset. "
            "No upload is required."
        )
        render_status("Active data", "project_dataset")
        st.divider()
        st.caption(
            "Predictions are requested from FastAPI. The API decides station "
            "eligibility and runs Candidate 03."
        )
    return page
