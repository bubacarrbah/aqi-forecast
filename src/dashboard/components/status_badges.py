"""Accessible status indicators for API, model, and data-source state."""

from __future__ import annotations

import html

import streamlit as st


def render_status(label: str, state: str, detail: str = "") -> None:
    colors = {
        "available": ("#E7F3ED", "#286447"),
        "ready": ("#E7F3ED", "#286447"),
        "unavailable": ("#FBECEA", "#943D36"),
        "not_ready": ("#FBF2E0", "#805B18"),
        "unknown": ("#EEF1F4", "#566575"),
        "uploaded": ("#E9F3F4", "#126C72"),
        "project_dataset": ("#E9F3F4", "#126C72"),
        "none": ("#EEF1F4", "#566575"),
    }
    background, foreground = colors.get(state, colors["unknown"])
    safe_label = html.escape(label)
    safe_detail = html.escape(detail)
    st.markdown(
        f"""
        <div class="aqi-status-row">
          <span class="aqi-status-dot" style="background:{foreground}"></span>
          <span class="aqi-status-label">{safe_label}</span>
          <span class="aqi-status-pill" style="background:{background};color:{foreground}">
            {html.escape(state.replace("_", " ").title())}
          </span>
          <span class="aqi-status-detail">{safe_detail}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
