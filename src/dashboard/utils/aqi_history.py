"""Historical AQI display using the repository's verified CPCB implementation."""

from __future__ import annotations

import pandas as pd

from src.features.aqi import calculate_daily_station_aqi


def calculate_uploaded_history(frame: pd.DataFrame) -> pd.DataFrame:
    """Calculate daily AQI only for supplied station observations."""
    daily = calculate_daily_station_aqi(frame)
    valid = daily.loc[daily["aqi_status"] == "valid"].copy()
    valid["date"] = valid["date"].dt.date
    return valid
