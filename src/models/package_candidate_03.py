"""Reconstruct, validate, and package the frozen Candidate 03 XGBoost model."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import xgboost

from src.evaluation.tune_xgboost import (
    ACTUAL_COLUMN,
    DATE_COLUMN,
    KEY_COLUMNS,
    PREDICTOR_COLUMNS,
    PREDICTION_COLUMN,
    TARGET_COLUMN,
    _finite_target_rows,
    _load_date_range,
)
from src.features.experimental_features import DEFAULT_OUTPUT as DEFAULT_DATASET
from src.models.candidate_03 import (
    BOOSTING_ROUNDS,
    CANDIDATE_ID,
    ESTIMATOR_CONFIGURATION,
    FEATURE_NAMES,
    MODEL_NAME,
    MODEL_VERSION,
    SELECTED_HYPERPARAMETERS,
    build_pipeline,
    validate_candidate_definition,
)
from src.models.candidate_03_inference import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_MODEL_PATH,
    PREDICTION_COLUMN as INFERENCE_PREDICTION_COLUMN,
    Candidate03Predictor,
    _sha256_file,
    load_candidate_03,
)


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TUNING_REPORT = PROJECT_ROOT / "reports" / "xgboost_tuning_results.json"
DEFAULT_SAVED_PREDICTIONS = (
    PROJECT_ROOT / "data" / "processed" / "tuned_xgboost_2024_predictions.parquet"
)
EXPECTED_TRAINING_ROWS = 71_669
EXPECTED_2024_PREDICTION_ROWS = 12_567
PREDICTION_REPRODUCTION_RTOL = 1e-6
PREDICTION_REPRODUCTION_ATOL = 1e-5


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Candidate 03 tuning report not found: {path}")
    with path.open(encoding="utf-8") as stream:
        report = json.load(stream)
    if not isinstance(report, dict):
        raise ValueError("Candidate 03 tuning report must be a JSON object.")
    return report


def _validate_tuning_report(report: dict[str, Any]) -> None:
    selected = report.get("selected_candidate")
    feature_set = report.get("feature_set")
    if not isinstance(selected, dict) or not isinstance(feature_set, dict):
        raise ValueError("Tuning report is missing Candidate 03 selection metadata.")

    validate_candidate_definition(
        candidate_id=selected.get("candidate_id"),
        feature_names=feature_set.get("ordered_features", []),
        selected_hyperparameters=selected.get("hyperparameters", {}),
        boosting_rounds=selected.get("final_boosting_rounds"),
    )
    if report.get("training_data_period") != (
        "2018-01-01 through 2023-12-31"
    ):
        raise ValueError("Candidate 03 training period differs from the frozen period.")
    if report.get("2025_or_2026_loaded") is not False:
        raise ValueError("Tuning report does not verify the 2025/2026 data restriction.")
    if tuple(PREDICTOR_COLUMNS) != FEATURE_NAMES:
        raise ValueError("Tuning and packaging feature orders differ.")

    versions = report.get("software_versions")
    if not isinstance(versions, dict):
        raise ValueError("Tuning report is missing software version metadata.")
    if versions.get("xgboost") != xgboost.__version__:
        raise ValueError(
            "Installed XGBoost version differs from the version used for tuning."
        )
    if versions.get("scikit_learn") != sklearn.__version__:
        raise ValueError(
            "Installed scikit-learn version differs from the version used for tuning."
        )


def _relative_dataset_path(dataset_path: Path) -> str:
    try:
        return dataset_path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError as error:
        raise ValueError(
            "The packaged dataset must be located within the project root."
        ) from error


def _dataset_identity(dataset_path: Path) -> dict[str, object]:
    return {
        "path": _relative_dataset_path(dataset_path),
        "sha256": _sha256_file(dataset_path),
        "size_bytes": dataset_path.stat().st_size,
        "format": "parquet",
    }


def _load_saved_predictions(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Saved Candidate 03 predictions not found: {path}")
    predictions = pd.read_parquet(path, engine="pyarrow")
    required = {
        *KEY_COLUMNS,
        "target_date",
        ACTUAL_COLUMN,
        PREDICTION_COLUMN,
    }
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError(f"Saved predictions are missing columns: {missing}")
    predictions["station_id"] = predictions["station_id"].astype("string")
    predictions[DATE_COLUMN] = pd.to_datetime(predictions[DATE_COLUMN], errors="raise")
    predictions["target_date"] = pd.to_datetime(
        predictions["target_date"], errors="raise"
    )
    if predictions.duplicated(list(KEY_COLUMNS)).any():
        raise ValueError("Saved predictions contain duplicate station/date keys.")
    return predictions.sort_values(list(KEY_COLUMNS), kind="stable").reset_index(
        drop=True
    )


def _verify_2024_prediction_parity(
    predictor: Candidate03Predictor,
    validation: pd.DataFrame,
    saved_predictions_path: Path,
) -> float:
    saved = _load_saved_predictions(saved_predictions_path)
    if len(saved) != EXPECTED_2024_PREDICTION_ROWS:
        raise ValueError(
            "Expected 12,567 saved 2024 predictions; "
            f"found {len(saved)}."
        )
    if len(validation) != EXPECTED_2024_PREDICTION_ROWS:
        raise ValueError(
            "Expected 12,567 valid-target 2024 rows; "
            f"found {len(validation)}."
        )

    validation = validation.copy()
    validation["station_id"] = validation["station_id"].astype("string")
    source = validation.loc[:, [*KEY_COLUMNS, TARGET_COLUMN]].rename(
        columns={TARGET_COLUMN: ACTUAL_COLUMN}
    )
    aligned = source.merge(
        saved.loc[
            :,
            [
                *KEY_COLUMNS,
                "target_date",
                ACTUAL_COLUMN,
                PREDICTION_COLUMN,
            ],
        ],
        on=list(KEY_COLUMNS),
        how="outer",
        validate="one_to_one",
        suffixes=("_source", "_saved"),
        indicator=True,
    )
    if len(aligned) != EXPECTED_2024_PREDICTION_ROWS or not aligned["_merge"].eq(
        "both"
    ).all():
        raise ValueError("Saved predictions do not match all 2024 station/date keys.")
    if not np.allclose(
        aligned[f"{ACTUAL_COLUMN}_source"].to_numpy(dtype="float64"),
        aligned[f"{ACTUAL_COLUMN}_saved"].to_numpy(dtype="float64"),
        rtol=1e-12,
        atol=1e-12,
    ):
        raise ValueError("Saved 2024 actual AQI differs from the dataset.")
    expected_target_date = aligned[DATE_COLUMN] + pd.Timedelta(days=1)
    if not expected_target_date.equals(aligned["target_date"]):
        raise ValueError("Saved 2024 target dates are not exact origin date + 1.")

    inference_input = validation.loc[
        :, [*KEY_COLUMNS, *FEATURE_NAMES]
    ]
    regenerated = predictor.predict(inference_input)
    if INFERENCE_PREDICTION_COLUMN != PREDICTION_COLUMN:
        raise RuntimeError("Inference and evaluation prediction names differ.")
    regenerated = regenerated.merge(
        saved.loc[:, [*KEY_COLUMNS, PREDICTION_COLUMN]],
        on=list(KEY_COLUMNS),
        how="outer",
        validate="one_to_one",
        suffixes=("_new", "_saved"),
        indicator=True,
    )
    if len(regenerated) != EXPECTED_2024_PREDICTION_ROWS or not regenerated[
        "_merge"
    ].eq("both").all():
        raise ValueError("Packaged predictions do not align with all saved rows.")

    differences = np.abs(
        regenerated[f"{PREDICTION_COLUMN}_new"].to_numpy(dtype="float64")
        - regenerated[f"{PREDICTION_COLUMN}_saved"].to_numpy(dtype="float64")
    )
    maximum_difference = float(differences.max(initial=0.0))
    if not np.allclose(
        regenerated[f"{PREDICTION_COLUMN}_new"].to_numpy(dtype="float64"),
        regenerated[f"{PREDICTION_COLUMN}_saved"].to_numpy(dtype="float64"),
        rtol=PREDICTION_REPRODUCTION_RTOL,
        atol=PREDICTION_REPRODUCTION_ATOL,
    ):
        raise ValueError(
            "Serialized Candidate 03 model failed 2024 prediction parity; "
            f"max_abs_diff={maximum_difference:.12g}, "
            f"rtol={PREDICTION_REPRODUCTION_RTOL:g}, "
            f"atol={PREDICTION_REPRODUCTION_ATOL:g}."
        )
    return maximum_difference


def _build_manifest(
    *,
    dataset_path: Path,
    training: pd.DataFrame,
    model_checksum: str,
) -> dict[str, object]:
    target_dates = training[DATE_COLUMN] + pd.Timedelta(days=1)
    return {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "candidate_id": CANDIDATE_ID,
        "target_column": TARGET_COLUMN,
        "ordered_feature_names": list(FEATURE_NAMES),
        "estimator_configuration": dict(ESTIMATOR_CONFIGURATION),
        "training": {
            "origin_date_range": {
                "start": training[DATE_COLUMN].min().date().isoformat(),
                "end": training[DATE_COLUMN].max().date().isoformat(),
            },
            "target_date_range": {
                "start": target_dates.min().date().isoformat(),
                "end": target_dates.max().date().isoformat(),
            },
            "rows": int(len(training)),
            "target_filter": "Finite aqi_next_day values only.",
            "dataset": _dataset_identity(dataset_path),
        },
        "software_versions": {
            "python": platform.python_version(),
            "xgboost": xgboost.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "artifact": {
            "file": DEFAULT_MODEL_PATH.name,
            "serialization_format": "xgboost-json",
            "sha256": model_checksum,
        },
        "prediction_parity": {
            "reference": "2024 saved tuned XGBoost predictions",
            "rows": EXPECTED_2024_PREDICTION_ROWS,
            "rtol": PREDICTION_REPRODUCTION_RTOL,
            "atol": PREDICTION_REPRODUCTION_ATOL,
        },
    }


def _write_json(path: Path, value: dict[str, object]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def package_candidate_03(
    *,
    dataset_path: Path = DEFAULT_DATASET,
    tuning_report_path: Path = DEFAULT_TUNING_REPORT,
    saved_predictions_path: Path = DEFAULT_SAVED_PREDICTIONS,
    model_path: Path = DEFAULT_MODEL_PATH,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
) -> dict[str, object]:
    """Reconstruct Candidate 03, verify serialized parity, and write its package."""
    dataset_path = Path(dataset_path)
    tuning_report_path = Path(tuning_report_path)
    saved_predictions_path = Path(saved_predictions_path)
    model_path = Path(model_path)
    manifest_path = Path(manifest_path)
    _relative_dataset_path(dataset_path)
    if model_path.exists() or manifest_path.exists():
        raise FileExistsError(
            "Refusing to overwrite an existing Candidate 03 artifact or manifest."
        )

    report = _read_json(tuning_report_path)
    _validate_tuning_report(report)

    training_data = _load_date_range(
        dataset_path,
        start="2018-01-01",
        end_exclusive="2024-01-01",
    )
    training = _finite_target_rows(training_data)
    if len(training) != EXPECTED_TRAINING_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_TRAINING_ROWS} finite-target training rows; "
            f"found {len(training)}."
        )
    if training[DATE_COLUMN].dt.year.max() > 2023:
        raise ValueError("Candidate 03 training data includes an origin after 2023.")

    validation_data = _load_date_range(
        dataset_path,
        start="2024-01-01",
        end_exclusive="2025-01-01",
    )
    validation = _finite_target_rows(validation_data)

    pipeline = build_pipeline()
    pipeline.fit(
        training.loc[:, list(FEATURE_NAMES)],
        training[TARGET_COLUMN].to_numpy(dtype="float64"),
    )
    estimator = pipeline.named_steps["regressor"]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        prefix=".candidate_03_package.",
        dir=model_path.parent,
    ) as temporary_directory:
        temporary_directory = Path(temporary_directory)
        temporary_model_path = temporary_directory / DEFAULT_MODEL_PATH.name
        temporary_manifest_path = (
            temporary_directory / DEFAULT_MANIFEST_PATH.name
        )
        estimator.save_model(temporary_model_path)
        manifest = _build_manifest(
            dataset_path=dataset_path,
            training=training,
            model_checksum=_sha256_file(temporary_model_path),
        )
        _write_json(temporary_manifest_path, manifest)
        packaged_predictor = load_candidate_03(
            temporary_model_path,
            temporary_manifest_path,
        )
        maximum_difference = _verify_2024_prediction_parity(
            packaged_predictor,
            validation,
            saved_predictions_path,
        )
        os.replace(temporary_model_path, model_path)
        os.replace(temporary_manifest_path, manifest_path)

    result = {
        "model_path": str(model_path),
        "manifest_path": str(manifest_path),
        "training_rows": len(training),
        "validation_prediction_rows": EXPECTED_2024_PREDICTION_ROWS,
        "maximum_absolute_prediction_difference": maximum_difference,
        "rtol": PREDICTION_REPRODUCTION_RTOL,
        "atol": PREDICTION_REPRODUCTION_ATOL,
    }
    LOGGER.info(
        "Packaged Candidate 03; 2024 rows=%d, max_abs_diff=%.12g.",
        EXPECTED_2024_PREDICTION_ROWS,
        maximum_difference,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--tuning-report", type=Path, default=DEFAULT_TUNING_REPORT)
    parser.add_argument(
        "--saved-predictions",
        type=Path,
        default=DEFAULT_SAVED_PREDICTIONS,
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    result = package_candidate_03(
        dataset_path=args.dataset,
        tuning_report_path=args.tuning_report,
        saved_predictions_path=args.saved_predictions,
        model_path=args.model,
        manifest_path=args.manifest,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
