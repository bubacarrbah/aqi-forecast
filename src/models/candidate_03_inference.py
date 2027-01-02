"""Target-independent inference for the packaged Candidate 03 model."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from src.models.candidate_03 import (
    BOOSTING_ROUNDS,
    CANDIDATE_ID,
    FEATURE_NAMES,
    MODEL_NAME,
    MODEL_VERSION,
    TARGET_COLUMN,
    validate_estimator_configuration,
    validate_feature_order,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "candidate_03.json"
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "models" / "candidate_03_manifest.json"
METADATA_COLUMNS = ("station_id", "date")
PREDICTION_COLUMN = "predicted_aqi"
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def configured_artifact_paths() -> tuple[Path, Path]:
    """Resolve optional deployment paths while retaining local defaults."""
    paths: list[Path] = []
    for name, default in (
        ("AQI_MODEL_PATH", DEFAULT_MODEL_PATH),
        ("AQI_MODEL_MANIFEST_PATH", DEFAULT_MANIFEST_PATH),
    ):
        configured = os.environ.get(name)
        if configured is None:
            paths.append(default)
            continue
        if not configured.strip():
            raise ValueError(f"{name} must not be blank.")
        path = Path(configured).expanduser()
        paths.append(path if path.is_absolute() else PROJECT_ROOT / path)
    return paths[0], paths[1]


def _read_manifest(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"Candidate 03 manifest not found: {path}")
    with path.open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    if not isinstance(manifest, dict):
        raise ValueError("Candidate 03 manifest must be a JSON object.")
    return manifest


def _validate_manifest(manifest: Mapping[str, object]) -> dict[str, object]:
    if manifest.get("model_name") != MODEL_NAME:
        raise ValueError("Candidate 03 manifest has an unexpected model name.")
    if manifest.get("model_version") != MODEL_VERSION:
        raise ValueError("Candidate 03 manifest has an unsupported model version.")
    if manifest.get("candidate_id") != CANDIDATE_ID:
        raise ValueError("Candidate 03 manifest has an unexpected candidate ID.")
    if manifest.get("target_column") != TARGET_COLUMN:
        raise ValueError("Candidate 03 manifest target column does not match.")

    feature_names = manifest.get("ordered_feature_names")
    if not isinstance(feature_names, list):
        raise ValueError("Manifest ordered_feature_names must be a list.")
    validate_feature_order(feature_names)

    configuration = manifest.get("estimator_configuration")
    if not isinstance(configuration, dict):
        raise ValueError("Manifest estimator_configuration must be an object.")
    validate_estimator_configuration(configuration)

    artifact = manifest.get("artifact")
    if not isinstance(artifact, dict):
        raise ValueError("Manifest artifact metadata must be an object.")
    if artifact.get("file") != DEFAULT_MODEL_PATH.name:
        raise ValueError("Manifest names an unexpected model artifact.")
    if artifact.get("serialization_format") != "xgboost-json":
        raise ValueError("Candidate 03 artifact must use XGBoost JSON format.")
    expected_checksum = artifact.get("sha256")
    if not isinstance(expected_checksum, str) or not SHA256_PATTERN.fullmatch(
        expected_checksum
    ):
        raise ValueError("Manifest artifact SHA-256 checksum is invalid.")
    return dict(manifest)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Candidate03Predictor:
    """Validate feature-only input and predict with a loaded Candidate 03 model."""

    def __init__(
        self,
        model: XGBRegressor,
        manifest: Mapping[str, object],
    ) -> None:
        self._model = model
        self.manifest = _validate_manifest(manifest)

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return predictions and any supplied station/date metadata."""
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("Candidate 03 inference input must be a pandas DataFrame.")
        if frame.columns.has_duplicates:
            duplicates = frame.columns[frame.columns.duplicated()].tolist()
            raise ValueError(f"Inference input has duplicate column names: {duplicates}")

        input_columns = list(frame.columns)
        allowed_columns = {*FEATURE_NAMES, *METADATA_COLUMNS}
        unexpected = [name for name in input_columns if name not in allowed_columns]
        missing = [name for name in FEATURE_NAMES if name not in input_columns]
        if missing or unexpected:
            raise ValueError(
                f"Invalid inference columns; missing={missing}, "
                f"unexpected={unexpected}."
            )

        try:
            numeric_features = frame.loc[:, list(FEATURE_NAMES)].apply(
                pd.to_numeric,
                errors="raise",
            )
        except (TypeError, ValueError) as error:
            raise ValueError("All Candidate 03 predictors must be numeric.") from error
        matrix = numeric_features.to_numpy(dtype="float64", na_value=np.nan)
        infinite = np.isinf(matrix)
        if infinite.any():
            invalid_features = [
                FEATURE_NAMES[index]
                for index in np.flatnonzero(infinite.any(axis=0))
            ]
            raise ValueError(
                f"Infinite predictor values are not allowed: {invalid_features}"
            )

        predictions = np.asarray(self._model.predict(matrix), dtype="float64").reshape(
            -1
        )
        if len(predictions) != len(frame) or not np.isfinite(predictions).all():
            raise ValueError("Candidate 03 produced invalid predictions.")

        result = frame.loc[
            :, [name for name in METADATA_COLUMNS if name in frame.columns]
        ].copy()
        result[PREDICTION_COLUMN] = predictions
        return result.reset_index(drop=True)


def load_candidate_03(
    model_path: Path = DEFAULT_MODEL_PATH,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
) -> Candidate03Predictor:
    """Load Candidate 03 after checking its manifest, checksum, and booster shape."""
    model_path = Path(model_path)
    manifest = _validate_manifest(_read_manifest(Path(manifest_path)))
    if not model_path.is_file():
        raise FileNotFoundError(f"Candidate 03 model artifact not found: {model_path}")

    expected_checksum = manifest["artifact"]["sha256"]
    actual_checksum = _sha256_file(model_path)
    if actual_checksum != expected_checksum:
        raise ValueError("Candidate 03 model checksum does not match its manifest.")

    model = XGBRegressor()
    model.load_model(model_path)
    booster = model.get_booster()
    if booster.num_features() != len(FEATURE_NAMES):
        raise ValueError("Candidate 03 model feature count does not match its manifest.")
    if booster.num_boosted_rounds() != BOOSTING_ROUNDS:
        raise ValueError("Candidate 03 model boosting rounds do not match its manifest.")
    if booster.feature_names is not None:
        validate_feature_order(booster.feature_names)
    return Candidate03Predictor(model, manifest)
