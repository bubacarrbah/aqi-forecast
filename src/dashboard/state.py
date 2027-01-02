"""Small helpers for Streamlit session-state lifecycle."""

from __future__ import annotations

from datetime import datetime
from typing import Any, MutableMapping

import pandas as pd


DATASET_KEY = "uploaded_dataset"
DATASET_INFO_KEY = "uploaded_dataset_info"
PREDICTION_KEY = "prediction_result"
PREDICTION_META_KEY = "prediction_metadata"


def store_dataset(
    state: MutableMapping[str, Any],
    dataset: Any,
    *,
    filename: str,
    sha256: str,
    size_bytes: int,
    ignored_columns: tuple[str, ...] = (),
) -> bool:
    """Store a validated upload; invalidate results when its bytes change."""
    previous_info = state.get(DATASET_INFO_KEY, {})
    changed = previous_info.get("sha256") != sha256
    state[DATASET_KEY] = dataset
    state[DATASET_INFO_KEY] = {
        "filename": filename,
        "sha256": sha256,
        "size_bytes": size_bytes,
        "ignored_columns": ignored_columns,
    }
    if changed:
        state.pop(PREDICTION_KEY, None)
        state.pop(PREDICTION_META_KEY, None)
    return changed


def store_prediction(
    state: MutableMapping[str, Any],
    result: dict[str, Any],
    *,
    dataset_sha256: str,
    forecast_date: str,
    completed_at: datetime,
    request_stats: dict[str, int],
) -> None:
    """Persist only the latest result and source identity for the active session."""
    state[PREDICTION_KEY] = result
    state[PREDICTION_META_KEY] = {
        "dataset_sha256": dataset_sha256,
        "forecast_date": forecast_date,
        "completed_at": completed_at,
        "request_stats": request_stats,
    }


def active_prediction(state: MutableMapping[str, Any]) -> dict[str, Any] | None:
    """Return a result only when it belongs to the currently loaded upload."""
    result = state.get(PREDICTION_KEY)
    metadata = state.get(PREDICTION_META_KEY, {})
    dataset_info = state.get(DATASET_INFO_KEY, {})
    if (
        result is None
        or metadata.get("dataset_sha256") != dataset_info.get("sha256")
    ):
        return None
    return result


def uploaded_frame(state: MutableMapping[str, Any]) -> pd.DataFrame | None:
    """Return the validated user-provided observation DataFrame, if present."""
    dataset = state.get(DATASET_KEY)
    return dataset.frame if dataset is not None else None
