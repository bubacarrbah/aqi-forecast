"""Tests for chronological model-data partitioning and audit summaries."""

from __future__ import annotations

import pandas as pd

from src.features.build_features import get_feature_names
from src.models.prepare_data import partition_dataset


def _dataset(dates: list[str], targets: list[float | None]) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "station_id": [f"station-{index % 2}" for index in range(len(dates))],
            "date": pd.to_datetime(dates),
            "aqi_next_day": targets,
        }
    )
    for feature in get_feature_names():
        frame[feature] = 50.0
    return frame


def test_partitions_respect_date_boundaries_and_keep_rows_chronological() -> None:
    dataset = _dataset(
        [
            "2026-09-30",
            "2017-12-31",
            "2025-12-31",
            "2024-01-01",
            "2018-01-01",
            "2026-10-01",
            "2023-12-31",
            "2025-01-01",
            "2024-12-31",
            "2026-01-01",
        ],
        [100, 1, 90, 60, 10, 1000, 50, 70, 65, 95],
    )

    partitions, _ = partition_dataset(dataset)

    assert partitions["training"]["date"].dt.year.isin(range(2018, 2024)).all()
    assert partitions["validation"]["date"].dt.year.eq(2024).all()
    assert partitions["testing"]["date"].dt.year.eq(2025).all()
    assert partitions["forward_evaluation"]["date"].between(
        pd.Timestamp("2026-01-01"), pd.Timestamp("2026-09-30")
    ).all()
    for partition in partitions.values():
        assert partition["date"].is_monotonic_increasing
        assert {"station_id", "date"}.issubset(partition.columns)
    assert len(partitions["training"]) == 2
    assert len(partitions["validation"]) == 2
    assert len(partitions["testing"]) == 2
    assert len(partitions["forward_evaluation"]) == 2


def test_missing_targets_are_excluded_and_current_aqi_counted() -> None:
    dataset = _dataset(
        ["2018-01-01", "2018-01-02", "2018-01-03"],
        [10, None, 30],
    )
    dataset.loc[0, "aqi_current_day"] = None
    dataset.loc[2, "aqi_lag_1d"] = None

    partitions, report = partition_dataset(dataset)

    training = partitions["training"]
    summary = report["partitions"]["training"]
    assert training["aqi_next_day"].notna().all()
    assert training["date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2018-01-01",
        "2018-01-03",
    ]
    assert summary["rows_with_valid_targets"] == 2
    assert summary["rows_with_valid_aqi_current_day"] == 1
    assert summary["predictor_missingness_percent"]["aqi_current_day"] == 50
    assert summary["predictor_missingness_percent"]["aqi_lag_1d"] == 50
    assert report["imputation_applied"] is False
    assert report["random_shuffling_applied"] is False
