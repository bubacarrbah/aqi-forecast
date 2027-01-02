"""Compact metric presentation using Streamlit's native metric component."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.dashboard.utils.formatting import format_aqi, format_date, format_number


def render_overview_metrics(result: dict[str, Any] | None) -> None:
    if result is None:
        st.info(
            "Forecast metrics will appear after a successful prediction request "
            "using a validated observation upload."
        )
        return

    predictions = result.get("predictions", [])
    eligibility = result.get("eligibility", [])
    eligible = sum(bool(row.get("eligible")) for row in eligibility)
    values = [float(row["predicted_aqi"]) for row in predictions]
    target_date = result.get("forecast", {}).get("target_date", "—")
    cards = st.columns(3)
    cards[0].metric("Stations submitted", format_number(len(eligibility)))
    cards[1].metric("Eligible stations", format_number(eligible))
    cards[2].metric("Forecasts returned", format_number(len(predictions)))
    forecast_cards = st.columns(3)
    forecast_cards[0].metric(
        "Mean predicted AQI",
        format_aqi(sum(values) / len(values)) if values else "—",
        help="Mean of station point forecasts; not an observed AQI.",
    )
    forecast_cards[1].metric(
        "Highest predicted AQI",
        format_aqi(max(values)) if values else "—",
        help="Highest station point forecast returned by Candidate 03.",
    )
    forecast_cards[2].metric("Target date", format_date(target_date))
