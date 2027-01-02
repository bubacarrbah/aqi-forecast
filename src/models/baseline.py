"""Evaluate a persistence baseline for next-day AQI forecasting."""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Callable

import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.models.prepare_data import DEFAULT_DATASET, partition_dataset


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AUDIT = PROJECT_ROOT / "reports" / "model_data_audit.json"
DEFAULT_RESULTS = PROJECT_ROOT / "reports" / "baseline_results.json"
DEFAULT_VALIDATION_PREDICTIONS = (
    PROJECT_ROOT / "data" / "processed" / "baseline_validation_predictions.parquet"
)
DEFAULT_TEST_PREDICTIONS = (
    PROJECT_ROOT / "data" / "processed" / "baseline_test_predictions.parquet"
)
TARGET_COLUMN = "aqi_next_day"
CURRENT_AQI_COLUMN = "aqi_current_day"
PREDICTION_COLUMN = "prediction"
PREDICTION_COLUMNS = (
    "station_id",
    "date",
    TARGET_COLUMN,
    CURRENT_AQI_COLUMN,
    PREDICTION_COLUMN,
)
EVALUATION_PARTITIONS = ("validation", "testing")
REQUIRED_EVALUATION_COLUMNS = (
    "station_id",
    "date",
    TARGET_COLUMN,
    CURRENT_AQI_COLUMN,
)


def evaluate_persistence(
    partition: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Evaluate current-day AQI as next-day prediction on eligible rows only."""
    missing_columns = sorted(
        set(REQUIRED_EVALUATION_COLUMNS) - set(partition.columns)
    )
    if missing_columns:
        raise ValueError(f"Evaluation data is missing columns: {missing_columns}")

    target = pd.to_numeric(partition[TARGET_COLUMN], errors="raise")
    current_aqi = pd.to_numeric(partition[CURRENT_AQI_COLUMN], errors="raise")
    valid_targets = target.notna()
    eligible = valid_targets & current_aqi.notna()
    valid_target_count = int(valid_targets.sum())
    eligible_count = int(eligible.sum())
    excluded_current_count = int((valid_targets & current_aqi.isna()).sum())

    predictions = partition.loc[
        eligible, ["station_id", "date", TARGET_COLUMN, CURRENT_AQI_COLUMN]
    ].copy()
    predictions[PREDICTION_COLUMN] = current_aqi.loc[eligible].to_numpy()
    predictions = predictions.loc[:, list(PREDICTION_COLUMNS)].reset_index(drop=True)

    if eligible_count:
        actual = target.loc[eligible].to_numpy()
        predicted = predictions[PREDICTION_COLUMN].to_numpy()
        metrics: dict[str, float | None] = {
            "mae": float(mean_absolute_error(actual, predicted)),
            "rmse": float(mean_squared_error(actual, predicted) ** 0.5),
            "r2": float(r2_score(actual, predicted)) if eligible_count >= 2 else None,
        }
    else:
        metrics = {"mae": None, "rmse": None, "r2": None}

    coverage = (
        float(eligible_count / valid_target_count * 100)
        if valid_target_count
        else 0.0
    )
    summary: dict[str, object] = {
        "total_valid_target_rows": valid_target_count,
        "rows_eligible_for_persistence_evaluation": eligible_count,
        "rows_excluded_because_current_day_aqi_is_missing": excluded_current_count,
        "evaluation_coverage_percent": coverage,
        "metrics": metrics,
    }
    return predictions, summary


def _validate_audit(
    audit: dict[str, object], partitions: dict[str, pd.DataFrame]
) -> None:
    """Ensure the split counts agree with the existing model-data audit."""
    summaries = audit.get("partitions")
    if not isinstance(summaries, dict):
        raise ValueError("Model data audit does not contain partition summaries.")
    for name in EVALUATION_PARTITIONS:
        summary = summaries.get(name)
        if not isinstance(summary, dict):
            raise ValueError(f"Model data audit is missing the {name} partition.")
        expected_count = summary.get("rows_with_valid_targets")
        if expected_count != len(partitions[name]):
            raise ValueError(
                f"The {name} partition has {len(partitions[name])} valid targets, "
                f"but the audit reports {expected_count}."
            )


def _atomic_write(path: Path, writer: Callable[[Path], None]) -> None:
    """Write one output to a temporary sibling file and atomically replace it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        writer(temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _write_json(report: dict[str, object], path: Path) -> None:
    def write(temporary_path: Path) -> None:
        with temporary_path.open("w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")

    _atomic_write(path, write)


def run_baseline(
    dataset_path: Path = DEFAULT_DATASET,
    audit_path: Path = DEFAULT_AUDIT,
    results_path: Path = DEFAULT_RESULTS,
    validation_predictions_path: Path = DEFAULT_VALIDATION_PREDICTIONS,
    test_predictions_path: Path = DEFAULT_TEST_PREDICTIONS,
) -> dict[str, object]:
    """Load audited partitions, evaluate persistence, and save metrics/predictions."""
    dataset_path = Path(dataset_path)
    audit_path = Path(audit_path)
    results_path = Path(results_path)
    validation_predictions_path = Path(validation_predictions_path)
    test_predictions_path = Path(test_predictions_path)
    for path in (dataset_path, audit_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required input not found: {path}")

    dataset = pd.read_parquet(dataset_path, engine="pyarrow")
    partitions, _ = partition_dataset(dataset)
    with audit_path.open(encoding="utf-8") as stream:
        audit = json.load(stream)
    _validate_audit(audit, partitions)

    report: dict[str, object] = {
        "baseline": "persistence",
        "prediction_rule": "prediction = aqi_current_day",
        "dataset": str(dataset_path),
        "model_data_audit": str(audit_path),
        "partitions": {},
    }
    prediction_paths = {
        "validation": validation_predictions_path,
        "testing": test_predictions_path,
    }
    partition_results: dict[str, object] = {}
    for name in EVALUATION_PARTITIONS:
        predictions, summary = evaluate_persistence(partitions[name])
        partition_results[name] = summary
        prediction_path = prediction_paths[name]
        _atomic_write(
            prediction_path,
            lambda temporary_path, output=predictions: output.to_parquet(
                temporary_path, index=False, engine="pyarrow"
            ),
        )
        LOGGER.info(
            "%s: %d/%d rows eligible; wrote predictions to %s.",
            name,
            summary["rows_eligible_for_persistence_evaluation"],
            summary["total_valid_target_rows"],
            prediction_path,
        )
    report["partitions"] = partition_results
    _write_json(report, results_path)
    LOGGER.info("Wrote baseline metrics to %s.", results_path)
    return report


def main() -> None:
    """Run the persistence baseline from any working directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument(
        "--validation-predictions",
        type=Path,
        default=DEFAULT_VALIDATION_PREDICTIONS,
    )
    parser.add_argument(
        "--test-predictions", type=Path, default=DEFAULT_TEST_PREDICTIONS
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run_baseline(
        dataset_path=args.dataset,
        audit_path=args.audit,
        results_path=args.results,
        validation_predictions_path=args.validation_predictions,
        test_predictions_path=args.test_predictions,
    )


if __name__ == "__main__":
    main()
