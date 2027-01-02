"""Human-readable eligibility and data-quality explanations."""

from __future__ import annotations

from typing import Any

import streamlit as st


REASON_TEXT = {
    "no_observations_by_cutoff": "No observations were available by the 23:00 IST forecast cutoff.",
    "latest_observation_stale": "The latest reading was too old relative to the selected forecast cutoff.",
    "no_current_day_observations": "No forecast-day readings were supplied.",
    "insufficient_current_day_hourly_coverage": "The station had fewer hourly readings than the configured eligibility threshold.",
    "invalid_current_day_aqi": "Available readings were insufficient to establish valid current-day CPCB AQI.",
    "insufficient_historical_context": "The uploaded observations do not cover enough recent dates for the configured historical context.",
    "cpcb_warmup_windows_unavailable": "The recent observation windows needed to calculate AQI were unavailable.",
    "insufficient_cpcb_warmup_coverage": "Gaps in the recent observations exceeded the configured data-quality limit.",
    "current_day_feature_row_unavailable": "The current-day feature row could not be prepared.",
}


def explain_reason(reason: str) -> str:
    return REASON_TEXT.get(reason, "The backend marked this station ineligible.")


def render_eligibility_details(row: dict[str, Any]) -> None:
    reasons = row.get("eligibility_reasons", [])
    if row.get("eligible"):
        st.success("This station met the backend's eligibility checks.")
    else:
        st.warning(
            "This station could not be forecast because the available observations "
            "did not meet the backend's requirements."
        )
    for reason in reasons:
        st.markdown(f"- {explain_reason(reason)}")
    if "invalid_current_day_aqi" in reasons:
        st.caption(
            f"Current-day hourly bins: {row.get('current_day_hourly_bins', '—')} · "
            f"valid pollutant sub-indices: "
            f"{row.get('valid_current_day_pollutant_count', '—')} · "
            f"latest observation: "
            f"{row.get('latest_observation_timestamp', '—')}"
        )
    with st.expander("Technical eligibility details"):
        st.json(row, expanded=False)
