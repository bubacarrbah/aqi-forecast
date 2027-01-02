"""Streamlit entry point for the AQI Forecast dashboard."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dashboard.api_client import (
    APIClient,
    APIClientError,
)
from src.dashboard.components.header import render_header
from src.dashboard.components.sidebar import render_sidebar
from src.dashboard.config import DashboardConfig
from src.dashboard.pages import (
    about,
    data_quality,
    forecasts,
    forecast_history,
    historical_forecasts,
    manual_prediction,
    model_insights,
    overview,
    station_explorer,
)


@st.cache_data(ttl=15, show_spinner=False)
def _cached_api_status(
    base_url: str, connect_timeout: float, read_timeout: float
) -> dict[str, Any]:
    client = APIClient(
        base_url,
        connect_timeout_seconds=connect_timeout,
        read_timeout_seconds=read_timeout,
    )
    try:
        health = client.health()
    except APIClientError as error:
        return {
            "api_available": False,
            "model_ready": None,
            "message": str(error),
        }
    try:
        readiness = client.readiness()
    except APIClientError as error:
        return {
            "api_available": True,
            "model_ready": None,
            "message": f"API process responds; readiness check failed: {error}",
            "application": health["application"],
        }
    return {
        "api_available": True,
        "model_ready": bool(readiness["ready"] and readiness["model_initialized"]),
        "message": (
            "The API process is reachable; this does not imply a new prediction."
        ),
        "application": health["application"],
        "version": health["version"],
        "last_forecast": _latest_forecast(client),
    }


def _latest_forecast(client: APIClient) -> dict[str, Any] | None:
    try:
        history = client.forecast_history()
        forecasts = history.get("forecasts", [])
        if not forecasts:
            return None
        return max(
            forecasts,
            key=lambda record: str(record.get("prediction_timestamp", "")),
        )
    except APIClientError:
        return None


def _load_theme() -> None:
    theme_path = Path(__file__).parent / "styles" / "theme.css"
    try:
        css = theme_path.read_text(encoding="utf-8")
    except OSError:
        st.warning("The dashboard theme could not be loaded; using standard styling.")
        return
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(
        page_title="AQI Forecast · Delhi Air Intelligence",
        page_icon="AQ",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _load_theme()
    try:
        config = DashboardConfig.from_environment()
    except ValueError as error:
        st.error(f"Dashboard configuration error: {error}")
        st.stop()

    api_status = _cached_api_status(
        config.api_base_url,
        config.connect_timeout_seconds,
        config.read_timeout_seconds,
    )
    client = APIClient(
        config.api_base_url,
        connect_timeout_seconds=config.connect_timeout_seconds,
        read_timeout_seconds=config.read_timeout_seconds,
    )
    page = render_sidebar(config, api_status)
    page_details = {
        "Overview": (
            "Understand today's air. Anticipate tomorrow's conditions.",
            lambda: overview.render(config, api_status),
        ),
        "Forecasts": (
            "Request a station forecast from the configured CPCB dataset.",
            lambda: forecasts.render(config, api_status),
        ),
        "Historical Forecast Explorer": (
            "Reconstruct eligible one-day-ahead forecasts without target-date leakage.",
            lambda: historical_forecasts.render(config, api_status),
        ),
        "Forecast History": (
            "Review persistent forecasts and valid operational actual-AQI evaluations.",
            lambda: forecast_history.render(config, api_status),
        ),
        "Station Explorer": (
            "Explore real station observations in the configured dataset.",
            lambda: station_explorer.render(config, api_status),
        ),
        "Data Quality": (
            "Review missing measurements and backend eligibility without hiding data limitations.",
            lambda: data_quality.render(config, api_status),
        ),
        "Model Insights": (
            "Inspect served Candidate 03 metadata and verified historical evaluation context.",
            lambda: model_insights.render(config, api_status),
        ),
        "Manual Prediction": (
            "Enter engineered Candidate 03 inputs for a clearly labeled what-if prediction.",
            lambda: manual_prediction.render(config, api_status),
        ),
        "About & Methodology": (
            "Understand the source, CPCB methodology, forecasting approach, and limits.",
            about.render,
        ),
    }
    description, renderer = page_details[page]
    render_header(page, description, api_status)
    renderer()
    st.divider()
    st.caption("Built by Bubacarr Bah | AI/ML Engineer")


if __name__ == "__main__":
    st.navigation(
        [st.Page(main, title="AQI Forecast", default=True)]
    ).run()
