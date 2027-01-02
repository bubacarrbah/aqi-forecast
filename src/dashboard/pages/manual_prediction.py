"""Dedicated manual Candidate 03 what-if input form."""

from __future__ import annotations

import math
from typing import Any

import streamlit as st

from src.dashboard.api_client import APIClient, APIClientError
from src.dashboard.config import DashboardConfig
from src.dashboard.cached_api import (
    cached_eligible_stations,
    cached_origin_range,
    cached_stations,
)


FEATURE_NAMES = (
    "aqi_current_day",
    "aqi_lag_1d",
    "aqi_lag_2d",
    "aqi_lag_3d",
    "aqi_lag_7d",
    "aqi_rolling_mean_3d",
    "aqi_rolling_mean_7d",
    "pm25_mean_origin_day",
    "pm10_mean_origin_day",
    "no2_mean_origin_day",
    "so2_mean_origin_day",
    "co_mean_origin_day",
    "ozone_mean_origin_day",
    "nh3_mean_origin_day",
    "temperature_mean_origin_day",
    "humidity_mean_origin_day",
    "wind_speed_mean_origin_day",
    "month",
    "day_of_week",
    "day_of_year",
    "aqi_change_1d",
    "aqi_change_from_rolling_mean_3d",
    "aqi_relative_change_1d",
    "pm25_change_1d",
    "pm25_change_from_rolling_mean_3d",
    "pm10_change_1d",
    "pm10_change_from_rolling_mean_3d",
    "no2_change_1d",
    "no2_change_from_rolling_mean_3d",
    "so2_change_1d",
    "so2_change_from_rolling_mean_3d",
    "co_change_1d",
    "co_change_from_rolling_mean_3d",
    "ozone_change_1d",
    "ozone_change_from_rolling_mean_3d",
    "pm25_std_origin_day",
    "pm10_std_origin_day",
    "no2_std_origin_day",
    "so2_std_origin_day",
    "co_std_origin_day",
    "ozone_std_origin_day",
)


def _label(name: str) -> tuple[str, str]:
    labels = {
        "aqi_current_day": ("Current-day AQI", "AQI points"),
        "aqi_lag_1d": ("AQI 1 day earlier", "AQI points"),
        "aqi_lag_2d": ("AQI 2 days earlier", "AQI points"),
        "aqi_lag_3d": ("AQI 3 days earlier", "AQI points"),
        "aqi_lag_7d": ("AQI 7 days earlier", "AQI points"),
        "aqi_rolling_mean_3d": ("AQI 3-day rolling mean", "AQI points"),
        "aqi_rolling_mean_7d": ("AQI 7-day rolling mean", "AQI points"),
        "pm25_mean_origin_day": ("Origin-day PM2.5 mean", "µg/m³"),
        "pm10_mean_origin_day": ("Origin-day PM10 mean", "µg/m³"),
        "no2_mean_origin_day": ("Origin-day NO2 mean", "µg/m³"),
        "so2_mean_origin_day": ("Origin-day SO2 mean", "µg/m³"),
        "co_mean_origin_day": ("Origin-day CO mean", "mg/m³"),
        "ozone_mean_origin_day": ("Origin-day ozone mean", "µg/m³"),
        "nh3_mean_origin_day": ("Origin-day NH3 mean", "µg/m³"),
        "temperature_mean_origin_day": ("Origin-day temperature mean", "°C"),
        "humidity_mean_origin_day": ("Origin-day humidity mean", "%"),
        "wind_speed_mean_origin_day": ("Origin-day wind speed mean", "m/s"),
        "month": ("Month", "1–12"),
        "day_of_week": ("Day of week", "0–6"),
        "day_of_year": ("Day of year", "1–366"),
        "aqi_change_1d": ("1-day AQI change", "AQI points"),
        "aqi_change_from_rolling_mean_3d": ("AQI change from 3-day mean", "AQI points"),
        "aqi_relative_change_1d": ("Relative 1-day AQI change", "ratio"),
        "pm25_change_1d": ("1-day PM2.5 change", "µg/m³"),
        "pm25_change_from_rolling_mean_3d": ("PM2.5 change from 3-day mean", "µg/m³"),
        "pm10_change_1d": ("1-day PM10 change", "µg/m³"),
        "pm10_change_from_rolling_mean_3d": ("PM10 change from 3-day mean", "µg/m³"),
        "no2_change_1d": ("1-day NO2 change", "µg/m³"),
        "no2_change_from_rolling_mean_3d": ("NO2 change from 3-day mean", "µg/m³"),
        "so2_change_1d": ("1-day SO2 change", "µg/m³"),
        "so2_change_from_rolling_mean_3d": ("SO2 change from 3-day mean", "µg/m³"),
        "co_change_1d": ("1-day CO change", "mg/m³"),
        "co_change_from_rolling_mean_3d": ("CO change from 3-day mean", "mg/m³"),
        "ozone_change_1d": ("1-day ozone change", "µg/m³"),
        "ozone_change_from_rolling_mean_3d": ("Ozone change from 3-day mean", "µg/m³"),
        "pm25_std_origin_day": ("Origin-day PM2.5 standard deviation", "µg/m³"),
        "pm10_std_origin_day": ("Origin-day PM10 standard deviation", "µg/m³"),
        "no2_std_origin_day": ("Origin-day NO2 standard deviation", "µg/m³"),
        "so2_std_origin_day": ("Origin-day SO2 standard deviation", "µg/m³"),
        "co_std_origin_day": ("Origin-day CO standard deviation", "mg/m³"),
        "ozone_std_origin_day": ("Origin-day ozone standard deviation", "µg/m³"),
    }
    return labels[name]


def changed_scenario_modifications(
    values: dict[str, float],
    source_values: dict[str, float],
) -> dict[str, float]:
    """Keep only measurements changed from the loaded source example."""
    return {
        name: value
        for name, value in values.items()
        if name not in source_values
        or not math.isclose(value, float(source_values[name]), rel_tol=0, abs_tol=1e-9)
    }


def render(config: DashboardConfig, api_status: dict[str, Any]) -> None:
    st.warning(
        "Manual what-if: every value is a model input supplied by you. These inputs "
        "are not verified CPCB measurements and this is not an official station forecast."
    )
    if not api_status.get("api_available") or api_status.get("model_ready") is not True:
        st.error("Manual prediction requires a reachable API with a ready Candidate 03 model.")
        return

    st.subheader("Scenario Explorer")
    st.caption(
        "Start from an actual project observation context. Changed measurements "
        "are recombined with the existing feature builder; dependent 41 features "
        "are rebuilt by FastAPI. A scenario value replaces that measurement across "
        "all available hourly bins on the selected origin day. This is a model-based "
        "scenario estimate, not a causal intervention estimate."
    )
    client = APIClient(
        config.api_base_url,
        connect_timeout_seconds=config.connect_timeout_seconds,
        read_timeout_seconds=config.read_timeout_seconds,
    )
    try:
        stations = cached_stations(
            config.api_base_url,
            config.connect_timeout_seconds,
            config.read_timeout_seconds,
        )["stations"]
    except APIClientError as error:
        st.error(f"Could not load scenario stations: {error}")
        return
    labels = {
        row["station_id"]: f"{row['station_name']} · {row['station_id']}"
        for row in stations
    }
    station_id = st.selectbox(
        "Scenario station",
        [row["station_id"] for row in stations],
        format_func=lambda value: labels[value],
        key="scenario_station",
    )
    try:
        origin_range = cached_origin_range(
            config.api_base_url,
            config.connect_timeout_seconds,
            config.read_timeout_seconds,
            station_id,
        )
    except APIClientError as error:
        st.error(f"Could not determine a valid scenario origin: {error}")
        return
    earliest = __import__("datetime").date.fromisoformat(origin_range["earliest_origin_date"])
    latest = __import__("datetime").date.fromisoformat(origin_range["latest_origin_date"])
    origin = st.date_input(
        "Scenario forecast origin",
        value=latest,
        min_value=earliest,
        max_value=latest,
        key="scenario_origin",
    )
    current_context = (station_id, origin.isoformat())
    loaded_feature_context = st.session_state.get("manual_example_context")
    if loaded_feature_context is not None and loaded_feature_context != current_context:
        for name in FEATURE_NAMES:
            st.session_state.pop(f"manual_{name}", None)
        st.session_state.pop("manual_prediction_result", None)
        st.session_state.pop("manual_example_context", None)
    scenario_input_names = (
        "PM2.5 (µg/m³)",
        "PM10 (µg/m³)",
        "NO2 (µg/m³)",
        "CO (mg/m³)",
        "AT (°C)",
        "RH (%)",
        "WS (m/s)",
    )
    previous_context = st.session_state.get("scenario_context")
    if previous_context is not None and previous_context != current_context:
        for feature in scenario_input_names:
            st.session_state.pop(f"scenario_{feature}", None)
        st.session_state.pop("scenario_example", None)
        st.session_state.pop("scenario_result", None)
        st.info(
            "The station or origin changed. Previous example measurements and "
            "scenario results were cleared; load the source observations again. "
            "Any feature vector loaded from the old example was also cleared."
        )
    st.session_state["scenario_context"] = current_context
    stored_example = st.session_state.get("scenario_example")
    if stored_example and (
        stored_example.get("station_id") != station_id
        or stored_example.get("forecast_origin_date") != origin.isoformat()
    ):
        for feature in scenario_input_names:
            st.session_state.pop(f"scenario_{feature}", None)
        st.session_state.pop("scenario_example", None)
        st.session_state.pop("scenario_result", None)
    try:
        scenario_eligibility = cached_eligible_stations(
            config.api_base_url,
            config.connect_timeout_seconds,
            config.read_timeout_seconds,
            origin.isoformat(),
            station_id,
        )
    except APIClientError as error:
        st.error(f"Could not validate this scenario origin: {error}")
        return
    scenario_is_eligible = station_id in scenario_eligibility.get(
        "eligible_station_ids", []
    )
    if not scenario_is_eligible:
        reasons = scenario_eligibility.get("ineligible_reasons", {}).get(
            station_id, ["no_valid_historical_forecast"]
        )
        st.warning(
            "This station/origin cannot produce a baseline forecast: "
            f"{', '.join(reasons)}. You can still load any available source "
            "measurements, but scenario comparison is unavailable."
        )
    missing_predictors = scenario_eligibility.get("missing_predictors", {}).get(
        station_id, []
    )
    if missing_predictors:
        st.warning(
            "The backend reports missing predictors for this origin: "
            + ", ".join(missing_predictors)
            + ". No values are imputed. The scenario API requires every resulting "
            "predictor to be finite and will reject a scenario if these fields "
            "remain missing; the advanced real-feature example is also unavailable."
        )
    example = st.session_state.get("scenario_example")
    if st.button("Load example scenario", icon=":material/database:", key="load_scenario_example"):
        try:
            example = client.scenario_example(station_id, origin.isoformat())
        except APIClientError as error:
            st.error(f"Could not load example observations: {error}")
        else:
            st.session_state["scenario_example"] = example
            source_values = example.get("actual_input_values", {})
            for feature in scenario_input_names:
                state_key = f"scenario_{feature}"
                if feature in source_values:
                    st.session_state[state_key] = float(source_values[feature])
                else:
                    st.session_state.pop(state_key, None)
            st.session_state.pop("scenario_result", None)
    if example:
        st.caption(
            f"Actual example: {example['station_name']} · "
            f"{example['forecast_origin_date']} · "
            f"{example['source']} · latest observation "
            f"{example['latest_observation_timestamp']} · source measurements "
            f"{example.get('source_measurement_timestamp', 'timestamp unavailable')}"
        )
        st.caption(
            "Source example values are reference values; only measurements you "
            "change are applied to the scenario."
        )
        source_values = example.get("actual_input_values", {})
        if source_values:
            st.dataframe(
                [
                    {"Source measurement": name, "Observed value": value}
                    for name, value in source_values.items()
                ],
                hide_index=True,
                alt="Finite measurements from the selected station's origin-day source observation.",
            )
        if example.get("eligible") is False:
            st.warning(
                "The source measurements loaded, but this origin is ineligible: "
                + ", ".join(example.get("eligibility_reasons", []))
            )
        elif example.get("missing_predictors"):
            st.warning(
                "The source measurements loaded, but the backend could not form "
                "a complete 41-feature example. Missing: "
                + ", ".join(example["missing_predictors"])
            )
    supported_modifications = {
        "PM2.5 (µg/m³)": ("PM2.5", "µg/m³"),
        "PM10 (µg/m³)": ("PM10", "µg/m³"),
        "NO2 (µg/m³)": ("NO2", "µg/m³"),
        "CO (mg/m³)": ("CO", "mg/m³"),
        "AT (°C)": ("Temperature", "°C"),
        "RH (%)": ("Humidity", "%"),
        "WS (m/s)": ("Wind speed", "m/s"),
    }
    modifications: dict[str, float] = {}
    columns = st.columns(2)
    for index, (feature, (label, unit)) in enumerate(supported_modifications.items()):
        default = (
            float(example["actual_input_values"].get(feature, 0.0))
            if example
            and feature in example.get("actual_input_values", {})
            else None
        )
        input_key = f"scenario_{feature}"
        input_options: dict[str, Any] = {
            "min_value": 0.0 if unit != "°C" else None,
            "step": 0.1,
            "key": input_key,
        }
        if input_key not in st.session_state:
            input_options["value"] = default
        value = columns[index % 2].number_input(
            f"{label} ({unit})",
            **input_options,
        )
        if value is not None:
            modifications[feature] = float(value)
    if st.button(
        "Compare baseline and scenario",
        type="primary",
        key="run_scenario",
        disabled=not scenario_is_eligible,
    ):
        changed_modifications = changed_scenario_modifications(
            modifications,
            example.get("actual_input_values", {}) if example else {},
        )
        if not changed_modifications:
            st.error("Change at least one scenario measurement from its source value.")
        else:
            try:
                result = client.predict_scenario(
                    station_id,
                    origin.isoformat(),
                    changed_modifications,
                )
            except APIClientError as error:
                st.error(f"Scenario prediction failed: {error}")
            else:
                st.session_state["scenario_result"] = result
    scenario_result = st.session_state.get("scenario_result")
    if scenario_result:
        left, middle, right = st.columns(3)
        left.metric("Baseline AQI", f"{scenario_result['baseline_predicted_aqi']:.1f}")
        middle.metric("Scenario AQI", f"{scenario_result['scenario_predicted_aqi']:.1f}")
        right.metric(
            "Difference",
            f"{scenario_result['delta_aqi']:+.1f} AQI points",
        )
        st.caption(
            f"{scenario_result['baseline_category']} baseline · "
            f"{scenario_result['scenario_category']} scenario. "
            "This is a manual what-if scenario, not an official CPCB forecast."
        )
    st.divider()
    st.subheader("Advanced model input")
    st.caption(
        "Engineereds predictors below are not raw CPCB measurements. "
        "All 41 values are required and must be finite."
    )
    example = st.session_state.get("scenario_example")
    if st.button(
        "Load real 41-feature example",
        icon=":material/database:",
        key="load_advanced_example",
    ):
        vector = example.get("engineered_feature_vector") if example else None
        if vector and len(vector) == len(FEATURE_NAMES):
            for name, value in vector.items():
                st.session_state[f"manual_{name}"] = str(value)
            st.session_state["manual_example_context"] = current_context
            st.rerun()
        elif example and example.get("missing_predictors"):
            st.warning(
                "This origin does not produce a complete 41-feature vector. "
                "Missing: " + ", ".join(example["missing_predictors"])
            )
        elif example and example.get("eligibility_reasons"):
            st.warning(
                "This origin is not eligible for a real feature example: "
                + ", ".join(example["eligibility_reasons"])
            )
        else:
            st.info(
                "Load source observations for the selected station and origin "
                "before requesting a real 41-feature example."
            )

    groups = {
        "Historical AQI": FEATURE_NAMES[0:7],
        "Origin-day measurements": FEATURE_NAMES[7:17],
        "Calendar and historical trends": FEATURE_NAMES[17:23],
        "Pollutant trends": FEATURE_NAMES[23:35],
        "Origin-day variability": FEATURE_NAMES[35:41],
    }
    values: dict[str, float] = {}
    with st.form("manual_prediction_form"):
        for group, names in groups.items():
            st.subheader(group)
            columns = st.columns(2)
            for index, name in enumerate(names):
                label, unit = _label(name)
                with columns[index % 2]:
                    input_key = f"manual_{name}"
                    input_options: dict[str, Any] = {"key": input_key}
                    if input_key not in st.session_state:
                        input_options["value"] = ""
                    raw = st.text_input(
                        f"{label} ({unit})",
                        **input_options,
                        help=f"Required Candidate 03 predictor: `{name}`",
                    )
                    if raw.strip():
                        try:
                            value = float(raw)
                            if value != value or value in (float("inf"), float("-inf")):
                                st.error(f"{label}: enter a finite number.")
                            else:
                                values[name] = value
                        except ValueError:
                            st.error(f"{label}: enter a numeric value.")
                    else:
                        st.caption("Required")
        submitted = st.form_submit_button("Calculate manual what-if prediction", type="primary")

    if st.button("Reset all inputs"):
        for name in FEATURE_NAMES:
            st.session_state.pop(f"manual_{name}", None)
        st.session_state.pop("manual_prediction_result", None)
        st.rerun()

    if submitted:
        missing = [name for name in FEATURE_NAMES if name not in values]
        if missing:
            st.error(f"Complete all 41 required fields. Missing: {len(missing)}.")
            return
        client = APIClient(
            config.api_base_url,
            connect_timeout_seconds=config.connect_timeout_seconds,
            read_timeout_seconds=config.read_timeout_seconds,
        )
        with st.spinner("Sending the feature vector to FastAPI…"):
            try:
                result = client.predict_manual(values)
            except APIClientError as error:
                st.error(f"Manual prediction failed: {error}")
            else:
                st.session_state["manual_prediction_result"] = result

    result = st.session_state.get("manual_prediction_result")
    if result:
        st.subheader("Manual what-if result")
        left, right = st.columns(2)
        left.metric("Predicted AQI", f"{float(result['predicted_aqi']):.1f}")
        right.metric("CPCB display category", result["category"])
        st.caption(
            "This is a manual model scenario. It is not based on newly observed or "
            "verified station measurements."
        )
        with st.expander("Submitted 41-feature confirmation"):
            st.dataframe(
                [
                    {"Feature": name, "Value": value}
                    for name, value in result["forecast_inputs"].items()
                ],
                hide_index=True,
            )
