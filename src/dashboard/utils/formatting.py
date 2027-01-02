"""Consistent, human-readable formatting helpers."""

from __future__ import annotations

import math
from datetime import date, datetime
from typing import Any


def format_aqi(value: Any) -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return "—"
    return f"{numeric:,.1f}" if math.isfinite(numeric) else "—"


def format_date(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    text = str(value)
    return text[:10] if len(text) >= 10 else text


def format_number(value: Any, *, digits: int = 0) -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return "—"
    if not math.isfinite(numeric):
        return "—"
    return f"{numeric:,.{digits}f}"


def format_bytes(size: int) -> str:
    if size < 1024 * 1024:
        return f"{size / 1024:,.0f} KiB"
    return f"{size / (1024 * 1024):,.1f} MiB"
