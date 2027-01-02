"""City-wide forecast overview."""

from __future__ import annotations

import streamlit as st

from src.dashboard.components import charts
from src.dashboard.components.empty_states import no_predictions, no_results, no_upload
from src.dashboard.components.metric_cards import render_overview_metrics
from src.dashboard.pages.common import current_prediction, prediction_frames
from src.dashboard.state import uploaded_frame
from src.dashboard.utils.aqi_display import aqi_category


def render(config, api_status) -> None:
    from src.dashboard.api_client import APIClient, APIClientError
    from src.dashboard.cached_api import cached_data_status, cached_forecast_history, cached_stations

    cards = st.columns(4)
    cards[0].metric(
        "API process",
        "Available" if api_status.get("api_available") else "Unavailable",
    )
    cards[1].metric(
        "Candidate 03",
        "Ready" if api_status.get("model_ready") is True else "Not ready",
    )
    if api_status.get("api_available"):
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
            st.error(f"Could not retrieve project data status: {error}")
            cards[2].metric("Dataset", "Unavailable")
            cards[3].metric("Stations", "—")
        else:
            cards[2].metric(
                "Dataset",
                "Available" if status["available"] else "Unavailable",
            )
            cards[3].metric("Available stations", status["station_count"])
            st.warning(
                "Historical data warning: the latest saved observation is "
                f"{status.get('latest_timestamp', 'unavailable')}. "
                "No live CPCB update has been implemented."
            )
            st.caption(
                f"Observation rows: {status['observation_count']:,} · "
                f"Dataset format: {status['format']} · "
                f"Freshness: {status['freshness']}."
            )
            try:
                history = cached_forecast_history(
                    config.api_base_url,
                    config.connect_timeout_seconds,
                    config.read_timeout_seconds,
                    None,
                    None,
                )
            except APIClientError:
                history = {"forecasts": [], "metrics": {}}
            st.subheader("Recent forecast activity")
            records = history.get("forecasts", [])
            metrics = history.get("metrics", {})
            left, middle, right = st.columns(3)
            left.metric("Persisted forecasts", len(records))
            middle.metric(
                "Evaluated",
                metrics.get("evaluated_count", 0),
            )
            right.metric(
                "Pending",
                metrics.get("pending_count", 0),
            )
            if records:
                import pandas as pd
                preview = pd.DataFrame(records).head(5)[
                    [
                        "station_id",
                        "target_date",
                        "predicted_aqi",
                        "actual_aqi",
                        "evaluation_status",
                    ]
                ].rename(
                    columns={
                        "station_id": "Station",
                        "target_date": "Target",
                        "predicted_aqi": "Predicted AQI",
                        "actual_aqi": "Actual AQI",
                        "evaluation_status": "Status",
                    }
                )
                st.dataframe(
                    preview,
                    hide_index=True,
                    alt="Most recent persisted AQI forecasts",
                )
            else:
                st.info(
                    "No successful forecasts have been persisted yet. "
                    "Generate an automatic station forecast to start the history."
                )
    else:
        cards[2].metric("Dataset", "Unknown")
        cards[3].metric("Stations", "—")
    _interpretation()


def _interpretation() -> None:
    st.subheader("Understanding the forecast")
    st.markdown(
        "Candidate 03 estimates each eligible station's AQI for the next calendar "
        "day from information available at the selected forecast origin. It is a "
        "model output, not an observation or a guaranteed outcome. Actual air "
        "quality can change with weather, emissions, and monitoring coverage; "
        "do not use this forecast as an individual health diagnosis."
    )
