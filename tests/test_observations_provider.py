"""Tests for the modular saved-observations provider."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from src.data.observations_provider import (
    CPCBObservationsProvider,
    ObservationsDataError,
    ObservationsDatasetUnavailableError,
    ObservationsSchemaError,
)


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "station_id": ["A", "A", "B"],
            "station_name": ["Station A", "Station A", "Station B"],
            "agency": ["CPCB", "CPCB", "CPCB"],
            "timestamp": [
                "2026-09-29T23:00:00+05:30",
                "2026-09-30T23:00:00+05:30",
                "2026-09-30T23:00:00+05:30",
            ],
            "PM2.5 (µg/m³)": [20.0, 21.0, 30.0],
        }
    )


def test_valid_parquet_loading_station_filter_and_latest_timestamp(tmp_path) -> None:
    path = tmp_path / "observations.parquet"
    _frame().to_parquet(path)
    provider = CPCBObservationsProvider(path)

    status = provider.status()
    stations = provider.available_stations()
    station = provider.station_observations(["A"])
    historical, latest = provider.forecast_context("A", date(2026, 9, 30))

    assert status.observation_count == 3
    assert status.station_count == 2
    assert status.latest_timestamp.startswith("2026-09-30")
    assert [row["station_id"] for row in stations] == ["A", "B"]
    assert set(station["station_id"]) == {"A"}
    assert len(historical) == 1
    assert len(latest) == 1


def test_missing_configured_dataset(tmp_path) -> None:
    provider = CPCBObservationsProvider(tmp_path / "missing.parquet")
    with pytest.raises(ObservationsDatasetUnavailableError):
        provider.load()


def test_invalid_schema_and_empty_dataset(tmp_path) -> None:
    bad = tmp_path / "bad.parquet"
    pd.DataFrame({"station_id": ["A"]}).to_parquet(bad)
    with pytest.raises(ObservationsSchemaError):
        CPCBObservationsProvider(bad).load()

    empty = tmp_path / "empty.parquet"
    pd.DataFrame(
        columns=["station_id", "station_name", "agency", "timestamp"]
    ).to_parquet(empty)
    with pytest.raises(ObservationsDataError):
        CPCBObservationsProvider(empty).load()


def test_missing_station_and_invalid_timestamp(tmp_path) -> None:
    provider_path = tmp_path / "observations.parquet"
    _frame().to_parquet(provider_path)
    provider = CPCBObservationsProvider(provider_path)
    with pytest.raises(ObservationsDataError):
        provider.forecast_context("missing", date(2026, 9, 30))

    bad = tmp_path / "bad_timestamp.parquet"
    frame = _frame()
    frame.loc[0, "timestamp"] = "not-a-timestamp"
    frame.to_parquet(bad)
    with pytest.raises(ObservationsDataError):
        CPCBObservationsProvider(bad).load()


def test_single_station_read_is_cached(tmp_path) -> None:
    provider_path = tmp_path / "observations.parquet"
    _frame().to_parquet(provider_path)
    provider = CPCBObservationsProvider(provider_path)

    first = provider.station_observations(["A"])
    second = provider.station_observations(["A"])

    assert len(first) == 2
    assert len(second) == 2
    assert provider._station_signature == provider._current_signature()
