"""CPCB AQI category display helpers."""

from __future__ import annotations

import math


AQI_CATEGORIES = (
    ("Good", 50.0, "#2E7655"),
    ("Satisfactory", 100.0, "#4E8D76"),
    ("Moderate", 200.0, "#B77D20"),
    ("Poor", 300.0, "#C76835"),
    ("Very Poor", 400.0, "#B74B4B"),
    ("Severe", 500.0, "#76528A"),
)
OUT_OF_RANGE_LABEL = "Outside CPCB AQI scale"


def aqi_category(value: object) -> str:
    """Classify a finite AQI using CPCB upper bounds without rounding it."""
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return "Unavailable"
    if not math.isfinite(numeric):
        return "Unavailable"
    if numeric < 0 or numeric > 500:
        return OUT_OF_RANGE_LABEL
    for label, upper_bound, _color in AQI_CATEGORIES:
        if numeric <= upper_bound:
            return label
    return OUT_OF_RANGE_LABEL


def aqi_color(value: object) -> str:
    """Return the restrained category color for a valid CPCB AQI."""
    label = aqi_category(value)
    for category, _upper_bound, color in AQI_CATEGORIES:
        if label == category:
            return color
    return "#6D7885"


def category_color_map() -> dict[str, str]:
    return {label: color for label, _upper_bound, color in AQI_CATEGORIES}
