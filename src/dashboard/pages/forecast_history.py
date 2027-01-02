"""Persistent forecast history and operational evaluation."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from src.dashboard.api_client import APIClient, APIClientError
from src.dashboard.config import DashboardConfig
from src.dashboard.cached_api import cached_forecast_history


def render(config: DashboardConfig, api_status: dict[str, Any]) -> None:
    if not api_status.get("api_available"):
        st.error("Forecast history is unavailable because the API is unreachable.")
        return
    client = APIClient(
        config.api_base_url,
        connect_timeout_seconds=config.connect_timeout_seconds,
        read_timeout_seconds=config.read_timeout_seconds,
    )
    try:
        payload = cached_forecast_history(
            config.api_base_url,
            config.connect_timeout_seconds,
            config.read_timeout_seconds,
            None,
            None,
        )
    except APIClientError as error:
        st.error(f"Could not retrieve forecast history: {error}")
        return
    records = payload["forecasts"]
    metrics = payload["metrics"]
    cards = st.columns(4)
    cards[0].metric(
        "Evaluated",
        metrics["evaluated_count"],
        help="Completed valid forecast-observation pairs.",
    )
    cards[1].metric("Pending", metrics["pending_count"])
    cards[2].metric(
        "MAE",
        f"{metrics['mae']:.2f}" if metrics["mae"] is not None else "—",
        help="Operational MAE from evaluated saved forecasts only.",
    )
    cards[3].metric(
        "Mean bias",
        f"{metrics['bias']:.2f}" if metrics["bias"] is not None else "—",
        help="Predicted minus actual AQI; positive means overprediction.",
    )

    if st.button("Refresh actuals", icon=":material/refresh:"):
        try:
            summary = client.refresh_actuals()
        except APIClientError as error:
            st.error(f"Could not refresh actual AQI: {error}")
        else:
            st.success(
                f"Checked {summary['pending_checked']} pending forecast(s); "
                f"{summary['evaluated']} evaluated and "
                f"{summary['unavailable']} unavailable."
            )
            payload = client.forecast_history()
            records = payload["forecasts"]
            metrics = payload["metrics"]

    if not records:
        st.info("No successful forecasts have been persisted yet.")
        return

    frame = pd.DataFrame(records)
    stations = ["All", *sorted(frame["station_id"].astype(str).unique())]
    station = st.selectbox("Station filter", stations)
    status = st.segmented_control(
        "Evaluation status",
        ["All", "pending", "evaluated", "unavailable"],
        default="All",
    )
    filtered = frame.copy()
    if station != "All":
        filtered = filtered.loc[filtered["station_id"].astype(str) == station]
    if status != "All":
        filtered = filtered.loc[filtered["evaluation_status"] == status]

    display = filtered[
        [
            "station_id",
            "forecast_origin_date",
            "target_date",
            "predicted_aqi",
            "actual_aqi",
            "absolute_error",
            "evaluation_status",
            "prediction_timestamp",
        ]
    ].rename(
        columns={
            "station_id": "Station",
            "forecast_origin_date": "Origin",
            "target_date": "Target",
            "predicted_aqi": "Predicted AQI",
            "actual_aqi": "Actual AQI",
            "absolute_error": "Absolute error",
            "evaluation_status": "Status",
            "prediction_timestamp": "Logged at",
        }
    )
    st.dataframe(display, hide_index=True, alt="Saved forecasts and their operational evaluation status")
    st.download_button(
        "Export forecast history",
        display.to_csv(index=False).encode("utf-8"),
        "forecast_history.csv",
        "text/csv",
        width="stretch",
    )

    evaluated = filtered.loc[
        filtered["evaluation_status"].eq("evaluated")
        & filtered["actual_aqi"].notna()
    ].copy()
    if evaluated.empty:
        st.info("No valid forecast-observation pairs are available for charts.")
        return
    evaluated["target_date"] = pd.to_datetime(evaluated["target_date"])
    evaluated = evaluated.sort_values("target_date")
    scatter = evaluated[["target_date", "predicted_aqi", "actual_aqi"]]
    st.subheader("Predicted versus actual AQI")
    st.echarts_chart(
        {
            "dataset": {"source": scatter},
            "tooltip": {"trigger": "axis"},
            "xAxis": {"type": "time"},
            "yAxis": {"type": "value", "name": "AQI"},
            "legend": {},
            "series": [
                {"type": "line", "name": "Predicted", "encode": {"x": "target_date", "y": "predicted_aqi"}},
                {"type": "line", "name": "Actual", "encode": {"x": "target_date", "y": "actual_aqi"}},
            ],
            "dataZoom": [{"type": "inside"}, {"type": "slider"}],
        },
        alt="Saved predicted and valid actual AQI values over target dates",
    )
    errors = evaluated.assign(
        signed_error=evaluated["actual_aqi"] - evaluated["predicted_aqi"]
    )
    st.subheader("Absolute prediction error")
    st.echarts_chart(
        {
            "dataset": {"source": errors[["target_date", "absolute_error"]]},
            "tooltip": {"trigger": "axis"},
            "xAxis": {"type": "time"},
            "yAxis": {"type": "value", "name": "Absolute error (AQI points)"},
            "series": [{"type": "line", "encode": {"x": "target_date", "y": "absolute_error"}}],
            "dataZoom": [{"type": "inside"}, {"type": "slider"}],
        },
        alt="Absolute errors for valid operational forecast evaluations over time",
    )
    station_metrics = pd.DataFrame(metrics["station_metrics"])
    if not station_metrics.empty:
        st.subheader("Station-level MAE")
        st.echarts_chart(
            {
                "dataset": {"source": station_metrics},
                "tooltip": {"trigger": "axis"},
                "xAxis": {"type": "category", "axisLabel": {"rotate": 45}},
                "yAxis": {"type": "value", "name": "MAE (AQI points)"},
                "series": [{"type": "bar", "encode": {"x": "station_id", "y": "mae"}}],
            },
            alt="MAE by station for evaluated saved forecasts",
        )
