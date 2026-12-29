"""Prepare chronological supervised AQI partitions and write a data audit."""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
from pathlib import Path

import pandas as pd

from src.features.build_features import get_feature_names


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = PROJECT_ROOT / "data" / "processed" / "forecasting_dataset.parquet"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "model_data_audit.json"
TARGET_COLUMN = "aqi_next_day"
CURRENT_AQI_COLUMN = "aqi_current_day"
PARTITION_PERIODS = {
    "training": ("2018-01-01", "2024-01-01"),
    "validation": ("2024-01-01", "2025-01-01"),
    "testing": ("2025-01-01", "2026-01-01"),
    "forward_evaluation": ("2026-01-01", "2026-10-01"),
}
REQUIRED_COLUMNS = ("station_id", "date", TARGET_COLUMN)


def _validate_dataset(dataset: pd.DataFrame) -> pd.DataFrame:
    """Validate required dataset columns and return a copy with parsed dates."""
    required = {*REQUIRED_COLUMNS, *get_feature_names()}
    missing_columns = sorted(required - set(dataset.columns))
    if missing_columns:
        raise ValueError(f"Forecasting dataset is missing columns: {missing_columns}")

    frame = dataset.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    if frame["date"].isna().any():
        raise ValueError("Forecasting dataset contains a missing date.")
    frame[TARGET_COLUMN] = pd.to_numeric(frame[TARGET_COLUMN], errors="raise")
    return frame


def _date_bound(value: str, dates: pd.Series) -> pd.Timestamp:
    """Make a boundary timestamp compatible with the dataset's timezone."""
    timezone = dates.dt.tz
    return pd.Timestamp(value, tz=timezone)


def _json_number(value: object) -> float | None:
    """Convert a numeric statistic to JSON-safe float, preserving undefined values."""
    if pd.isna(value):
        return None
    return float(value)


def _partition_report(partition: pd.DataFrame) -> dict[str, object]:
    """Summarize target, station, date, current-AQI, and predictor quality."""
    target = partition[TARGET_COLUMN]
    feature_names = get_feature_names()
    if partition.empty:
        date_range = {"start": None, "end": None}
        target_statistics = {
            "mean": None,
            "median": None,
            "standard_deviation": None,
            "minimum": None,
            "maximum": None,
        }
        missingness = {feature: None for feature in feature_names}
    else:
        date_range = {
            "start": partition["date"].min().date().isoformat(),
            "end": partition["date"].max().date().isoformat(),
        }
        target_statistics = {
            "mean": _json_number(target.mean()),
            "median": _json_number(target.median()),
            "standard_deviation": _json_number(target.std()),
            "minimum": _json_number(target.min()),
            "maximum": _json_number(target.max()),
        }
        missingness = {
            feature: float(partition[feature].isna().mean() * 100)
            for feature in feature_names
        }
    return {
        "rows_with_valid_targets": len(partition),
        "unique_stations": int(partition["station_id"].nunique()),
        "date_range": date_range,
        "target_statistics": target_statistics,
        "rows_with_valid_aqi_current_day": int(
            partition[CURRENT_AQI_COLUMN].notna().sum()
        ),
        "predictor_missingness_percent": missingness,
    }


def partition_dataset(
    dataset: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], dict[str, object]]:
    """Create date-ordered supervised partitions and their data-quality report."""
    frame = _validate_dataset(dataset)
    if CURRENT_AQI_COLUMN not in get_feature_names():
        raise ValueError(
            f"{CURRENT_AQI_COLUMN} must be included in the forecasting predictors."
        )

    partitions: dict[str, pd.DataFrame] = {}
    summaries: dict[str, object] = {}
    for name, (start, end) in PARTITION_PERIODS.items():
        start_bound = _date_bound(start, frame["date"])
        end_bound = _date_bound(end, frame["date"])
        in_period = frame["date"].ge(start_bound) & frame["date"].lt(end_bound)
        supervised = frame.loc[in_period & frame[TARGET_COLUMN].notna()]
        partition = supervised.sort_values("date", kind="stable").reset_index(
            drop=True
        )
        partitions[name] = partition
        summaries[name] = _partition_report(partition)

    report: dict[str, object] = {
        "primary_modeling_period": {
            "start": "2018-01-01",
            "end": "2025-12-31",
        },
        "forward_evaluation_period": {
            "start": "2026-01-01",
            "end": "2026-09-30",
        },
        "supervised_rows_only": True,
        "imputation_applied": False,
        "random_shuffling_applied": False,
        "scalers_fitted": False,
        "partitions": summaries,
    }
    return partitions, report


def _write_report(report: dict[str, object], report_path: Path) -> None:
    """Write a JSON report atomically using a temporary sibling file."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=f".{report_path.name}.",
        suffix=".tmp",
        dir=report_path.parent,
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
        json.dump(report, temporary, indent=2, allow_nan=False)
        temporary.write("\n")
    try:
        os.replace(temporary_path, report_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def prepare_data(
    dataset_path: Path = DEFAULT_DATASET,
    report_path: Path = DEFAULT_REPORT,
) -> tuple[dict[str, pd.DataFrame], dict[str, object]]:
    """Load the existing Parquet dataset, prepare partitions, and write its audit."""
    dataset_path = Path(dataset_path)
    report_path = Path(report_path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Forecasting dataset not found: {dataset_path}")

    dataset = pd.read_parquet(dataset_path, engine="pyarrow")
    partitions, report = partition_dataset(dataset)
    report["dataset"] = str(dataset_path)
    _write_report(report, report_path)
    LOGGER.info("Wrote model data audit for %s to %s.", dataset_path, report_path)
    return partitions, report


def main() -> None:
    """Run the model-data audit from any working directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    prepare_data(dataset_path=args.dataset, report_path=args.report)


if __name__ == "__main__":
    main()
