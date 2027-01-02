"""Common page-level API and session data helpers."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.dashboard.state import active_prediction


def current_prediction() -> dict[str, Any] | None:
    return active_prediction(st.session_state)


def prediction_frames(
    result: dict[str, Any],
    observations: pd.DataFrame | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    forecasts = pd.DataFrame(result.get("predictions", []))
    eligibility = pd.DataFrame(result.get("eligibility", []))
    if not eligibility.empty and observations is not None:
        station_names = (
            observations.drop_duplicates("station_id")
            .set_index("station_id")["station_name"]
            .to_dict()
        )
        eligibility["station_name"] = eligibility["station_id"].map(
            station_names
        ).fillna("Unknown station")
    if not forecasts.empty and observations is not None:
        station_names = (
            observations.drop_duplicates("station_id")
            .set_index("station_id")["station_name"]
            .to_dict()
        )
        forecasts["station_name"] = forecasts["station_id"].map(
            station_names
        ).fillna("Unknown station")
    return forecasts, eligibility


def eligibility_row(
    eligibility: pd.DataFrame, station_id: str
) -> dict[str, Any] | None:
    if eligibility.empty:
        return None
    matching = eligibility.loc[eligibility["station_id"] == station_id]
    return matching.iloc[0].to_dict() if not matching.empty else None
