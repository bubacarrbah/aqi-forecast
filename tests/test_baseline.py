"""Tests for the AQI persistence benchmark."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from src.models.baseline import evaluate_persistence


def _partition(
    actual: list[float | None], current: list[float | None]
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "station_id": [f"station-{index}" for index in range(len(actual))],
            "date": pd.date_range("2024-01-01", periods=len(actual), freq="D"),
            "aqi_next_day": actual,
            "aqi_current_day": current,
        }
    )


def test_persistence_metrics_are_calculated_from_eligible_rows() -> None:
    partition = _partition([10, 20, 30], [12, 18, 33])

    _, summary = evaluate_persistence(partition)

    assert summary["metrics"]["mae"] == pytest.approx(7 / 3)
    assert summary["metrics"]["rmse"] == pytest.approx(math.sqrt(17 / 3))
    assert summary["metrics"]["r2"] == pytest.approx(0.915)


def test_missing_current_aqi_is_excluded_and_coverage_is_reported() -> None:
    partition = _partition([10, 20, None, 40], [12, None, None, 40])

    predictions, summary = evaluate_persistence(partition)

    assert summary["total_valid_target_rows"] == 3
    assert summary["rows_eligible_for_persistence_evaluation"] == 2
    assert summary["rows_excluded_because_current_day_aqi_is_missing"] == 1
    assert summary["evaluation_coverage_percent"] == pytest.approx(200 / 3)
    assert predictions["station_id"].tolist() == ["station-0", "station-3"]


def test_predictions_equal_current_aqi_and_keep_station_dates() -> None:
    partition = _partition([100, 200], [90, 210])

    predictions, _ = evaluate_persistence(partition)

    assert predictions["prediction"].tolist() == [90, 210]
    assert predictions["aqi_current_day"].tolist() == [90, 210]
    assert predictions["aqi_next_day"].tolist() == [100, 200]
    assert predictions["station_id"].tolist() == partition["station_id"].tolist()
    assert predictions["date"].tolist() == partition["date"].tolist()


def test_empty_evaluation_set_returns_empty_predictions_and_undefined_metrics() -> None:
    partition = _partition([10, 20], [None, None])

    predictions, summary = evaluate_persistence(partition)

    assert predictions.empty
    assert summary["total_valid_target_rows"] == 2
    assert summary["rows_eligible_for_persistence_evaluation"] == 0
    assert summary["rows_excluded_because_current_day_aqi_is_missing"] == 2
    assert summary["evaluation_coverage_percent"] == 0
    assert summary["metrics"] == {"mae": None, "rmse": None, "r2": None}
