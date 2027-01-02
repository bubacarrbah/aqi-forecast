"""Product, data provenance, and methodology overview."""

from __future__ import annotations

import streamlit as st


def render() -> None:
    st.subheader("Delhi Air Intelligence")
    st.markdown(
        "AQI Forecast turns historical CPCB hourly station observations into "
        "next-calendar-day station forecasts. It is designed to make the "
        "forecasting process inspectable: source data, data-quality checks, "
        "eligibility, model metadata, and known limitations stay visible."
    )

    st.subheader("How a forecast is produced")
    stages = [
        ("01", "CPCB hourly observations", "Historical station measurements"),
        ("02", "Data validation", "Upload checks; no imputation"),
        ("03", "Feature engineering", "Backend builds origin-safe features"),
        ("04", "Candidate 03", "Frozen XGBoost next-day AQI model"),
        ("05", "Prediction service", "Eligibility and inference"),
        ("06", "FastAPI", "Validated HTTP request and response"),
        ("07", "Streamlit", "Transparent forecast and quality views"),
    ]
    st.caption(
        "CPCB hourly observations → data validation → feature engineering → "
        "Candidate 03 → prediction service → FastAPI → Streamlit dashboard"
    )
    flow_parts = [
        '<div class="aqi-architecture-step">'
        f"<span>{number}</span><strong>{title}</strong><small>{detail}</small>"
        "</div>"
        for number, title, detail in stages
    ]
    st.markdown(
        '<div class="aqi-flow" aria-label="Forecast serving architecture">'
        + "".join(flow_parts)
        + "</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        "The Streamlit dashboard communicates with FastAPI over HTTP. It does not "
        "load the model or reproduce its live feature-generation and eligibility logic."
    )

    st.subheader("Dataset provenance")
    st.markdown(
        "The project dataset is based on CPCB hourly air-quality measurements "
        "for Delhi monitoring stations. The API reads the prepared project dataset "
        "at `data/processed/hourly_observations.parquet` by default. The source "
        "archive remains untouched and normal dashboard use does not require an upload."
    )
    st.warning(
        "This application does not establish a live CPCB feed or promise that an "
        "uploaded file is current. The source documentation leaves timestamp "
        "timezone interpretation ambiguous; this project operationally interprets "
        "timezone-naive timestamps as Asia/Kolkata, matching the API's documented "
        "serving convention."
    )

    st.subheader("CPCB AQI methodology")
    st.markdown(
        "For historical station exploration, AQI is calculated with the project's "
        "existing CPCB implementation. It uses pollutant-specific CPCB breakpoints "
        "and rolling 24-hour or 8-hour averages; 24-hour pollutants require at "
        "least 16 valid hourly observations in the trailing window. A daily value "
        "uses the latest available calculated AQI at or before 23:00 IST. At least "
        "three pollutant sub-indices, including PM2.5 or PM10, are required. "
        "Insufficient data remains missing rather than being imputed."
    )
    st.markdown(
        "**CPCB display categories:** Good (0–50), Satisfactory (51–100), "
        "Moderate (101–200), Poor (201–300), Very Poor (301–400), and "
        "Severe (401–500). Prediction labels use these boundaries for display; "
        "the point forecast itself is not rounded."
    )

    st.subheader("Forecasting objective and model")
    st.markdown(
        "Candidate 03 predicts the next calendar day's station AQI from "
        "information available at the forecast origin. Its 41 ordered predictors "
        "combine current and lagged AQI, rolling AQI summaries, origin-day "
        "pollutant and environmental averages, calendar fields, trend features, "
        "and hourly variability. Training origins span 2018–2023. Evaluation "
        "uses chronological periods; the 2024 validation results shown under "
        "Model Insights are historical and do not guarantee future performance."
    )
    st.markdown(
        "The service applies its configured station eligibility policy before "
        "prediction. Those thresholds are operational safeguards, not regulatory "
        "CPCB criteria. Stations that fail a check are returned with reasons "
        "rather than receiving fabricated predictions."
    )

    st.subheader("Current limitations")
    st.markdown(
        "- Historical training data may not represent future atmospheric or "
        "monitoring conditions.\n"
        "- Incomplete observations affect both historical AQI calculation and "
        "forecast eligibility.\n"
        "- Severe AQI events can be difficult to forecast accurately.\n"
        "- Point forecasts do not provide confidence intervals.\n"
        "- There is no live CPCB ingestion service, user authentication, or "
        "public-deployment hardening in this local application."
    )
