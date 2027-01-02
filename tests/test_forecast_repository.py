"""Tests for persistent forecast logging and operational evaluation."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.forecasting.forecast_repository import ForecastRepository


def _save(repository: ForecastRepository, **overrides):
    payload = {
        "station_id": "103",
        "forecast_origin_date": "2026-09-29",
        "target_date": "2026-09-30",
        "predicted_aqi": 123.4,
        "model_name": "aqi_forecast_candidate_03",
        "model_version": "1.0.0",
        "candidate_id": "candidate_03",
        "latest_observation_timestamp": "2026-09-29T23:00:00+05:30",
        "data_freshness": "historical",
        "prediction_mode": "automatic_station_forecast",
        "provenance": {
            "dataset_signature": "abc",
            "forecast_origin_cutoff": "23:00 Asia/Kolkata",
        },
    }
    payload.update(overrides)
    return repository.save(**payload)


def test_successful_forecast_persists_and_duplicate_is_idempotent(tmp_path: Path) -> None:
    repository = ForecastRepository(tmp_path / "history.sqlite3")
    first, created = _save(repository)
    repeated, repeated_created = _save(repository)

    assert created is True
    assert repeated_created is False
    assert first.prediction_id == repeated.prediction_id
    assert repository.latest() is not None
    assert repository.latest().station_id == "103"


def test_different_model_version_creates_distinct_forecast(tmp_path: Path) -> None:
    repository = ForecastRepository(tmp_path / "history.sqlite3")
    first, _ = _save(repository)
    second, created = _save(repository, model_version="1.1.0")
    assert created is True
    assert first.prediction_id != second.prediction_id


def test_actual_matching_evaluates_only_valid_values(tmp_path: Path) -> None:
    repository = ForecastRepository(tmp_path / "history.sqlite3")
    record, _ = _save(repository)
    updated = repository.update_actual(
        record.prediction_id,
        actual_aqi=120.0,
        actual_observation_timestamp="2026-09-30T23:00:00+05:30",
    )
    assert updated.evaluation_status == "evaluated"
    assert updated.absolute_error == pytest.approx(3.4)

    unavailable = repository.update_actual(
        record.prediction_id,
        actual_aqi=None,
        actual_observation_timestamp=None,
    )
    assert unavailable.evaluation_status == "unavailable"


def test_operational_metrics_are_calculated_only_from_evaluated(tmp_path: Path) -> None:
    repository = ForecastRepository(tmp_path / "history.sqlite3")
    first, _ = _save(repository)
    repository.update_actual(
        first.prediction_id,
        actual_aqi=100.0,
        actual_observation_timestamp="2026-09-30T23:00:00+05:30",
    )
    _save(
        repository,
        station_id="104",
        target_date="2026-10-01",
        forecast_origin_date="2026-09-30",
    )

    metrics = repository.metrics()
    assert metrics["evaluated_count"] == 1
    assert metrics["pending_count"] == 1
    assert metrics["mae"] == pytest.approx(23.4)
    assert metrics["bias"] == pytest.approx(23.4)


def test_unavailable_record_can_be_restored_to_pending(tmp_path: Path) -> None:
    repository = ForecastRepository(tmp_path / "history.sqlite3")
    record, _ = _save(repository)
    unavailable = repository.update_actual(
        record.prediction_id,
        actual_aqi=None,
        actual_observation_timestamp=None,
    )
    assert unavailable.evaluation_status == "unavailable"
    pending = repository.update_pending(record.prediction_id)
    assert pending.evaluation_status == "pending"
    assert pending.actual_aqi is None
