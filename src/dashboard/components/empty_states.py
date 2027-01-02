"""Purposeful empty and unavailable states."""

import streamlit as st


def no_upload() -> None:
    st.info(
        "No observation upload is required. Automatic forecasts use the "
        "configured prepared CPCB dataset."
    )


def api_unavailable(message: str = "") -> None:
    st.error(
        message
        or "The prediction API could not be reached. Start the FastAPI backend "
        "and check its configured URL before requesting a forecast."
    )


def model_not_ready() -> None:
    st.warning(
        "The API process is responding, but the Candidate 03 model is not ready. "
        "Check model startup and artifact validation before forecasting."
    )


def no_predictions() -> None:
    st.info(
        "No station was eligible for this forecast. Review the station-specific "
        "eligibility reasons and provide the missing observations if available."
    )


def no_results() -> None:
    st.info(
        "No forecast has been requested for the active upload yet. Open Forecasts "
        "to choose an origin date and submit the observation context."
    )
