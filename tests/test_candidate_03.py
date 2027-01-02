"""Tests for Candidate 03 packaging and target-independent inference."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation.tune_xgboost import DEFAULT_EXPERIMENTAL_DATASET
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
    PREDICTION_COLUMN,
    Candidate03Predictor,
    configured_artifact_paths,
    load_candidate_03,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAVED_PREDICTIONS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "tuned_xgboost_2024_predictions.parquet"
)


class RecordingRegressor:
    def __init__(self) -> None:
        self.matrix: np.ndarray | None = None

    def predict(self, matrix: np.ndarray) -> np.ndarray:
        self.matrix = matrix.copy()
        return np.full(len(matrix), 123.0)


def _manifest(checksum: str = "0" * 64) -> dict[str, object]:
    return {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "candidate_id": CANDIDATE_ID,
        "target_column": "aqi_next_day",
        "ordered_feature_names": list(FEATURE_NAMES),
        "estimator_configuration": dict(ESTIMATOR_CONFIGURATION),
        "artifact": {
            "file": DEFAULT_MODEL_PATH.name,
            "serialization_format": "xgboost-json",
            "sha256": checksum,
        },
    }


def _inference_frame() -> pd.DataFrame:
    values = np.arange(len(FEATURE_NAMES), dtype="float64").reshape(1, -1)
    frame = pd.DataFrame(values, columns=FEATURE_NAMES)
    frame["station_id"] = "station-1"
    frame["date"] = pd.Timestamp("2024-01-01", tz="Asia/Kolkata")
    return frame


def test_configured_artifact_paths_use_defaults_when_unset(monkeypatch) -> None:
    monkeypatch.delenv("AQI_MODEL_PATH", raising=False)
    monkeypatch.delenv("AQI_MODEL_MANIFEST_PATH", raising=False)

    assert configured_artifact_paths() == (
        DEFAULT_MODEL_PATH,
        DEFAULT_MANIFEST_PATH,
    )


def test_configured_artifact_paths_resolve_deployment_paths(monkeypatch, tmp_path) -> None:
    model_path = tmp_path / DEFAULT_MODEL_PATH.name
    manifest_path = tmp_path / DEFAULT_MANIFEST_PATH.name
    monkeypatch.setenv("AQI_MODEL_PATH", str(model_path))
    monkeypatch.setenv("AQI_MODEL_MANIFEST_PATH", str(manifest_path))

    assert configured_artifact_paths() == (model_path, manifest_path)


def test_candidate_definition_matches_recorded_feature_order_and_configuration() -> None:
    tuning = json.loads(
        (PROJECT_ROOT / "reports" / "xgboost_tuning_results.json").read_text(
            encoding="utf-8"
        )
    )
    selected = tuning["selected_candidate"]

    assert len(FEATURE_NAMES) == 41
    assert tuple(tuning["feature_set"]["ordered_features"]) == FEATURE_NAMES
    validate_candidate_definition(
        candidate_id=selected["candidate_id"],
        feature_names=tuning["feature_set"]["ordered_features"],
        selected_hyperparameters=selected["hyperparameters"],
        boosting_rounds=selected["final_boosting_rounds"],
    )
    assert BOOSTING_ROUNDS == 336
    assert selected["fold_best_boosting_rounds"] == [305, 336, 395]
    assert dict(ESTIMATOR_CONFIGURATION) == {
        "n_estimators": 336,
        "learning_rate": 0.02,
        "max_depth": 5,
        "min_child_weight": 8,
        "subsample": 0.7,
        "colsample_bytree": 0.6,
        "reg_lambda": 10,
        "objective": "reg:squarederror",
        "eval_metric": "mae",
        "tree_method": "hist",
        "random_state": 42,
        "n_jobs": -1,
        "reg_alpha": 0.5,
        "gamma": 0,
    }

    pipeline = build_pipeline()
    assert pipeline.named_steps["regressor"].get_params()[
        "n_estimators"
    ] == BOOSTING_ROUNDS
    assert list(
        pipeline.named_steps["preprocessor"].transformers[0][2]
    ) == list(FEATURE_NAMES)


def test_inference_is_target_independent_orders_features_and_preserves_nan() -> None:
    model = RecordingRegressor()
    frame = _inference_frame()
    frame.loc[0, "aqi_current_day"] = np.nan
    shuffled = frame.loc[:, list(reversed(frame.columns))]
    predictor = Candidate03Predictor(model, _manifest())  # type: ignore[arg-type]

    predictions = predictor.predict(shuffled)

    assert predictions.columns.tolist() == [
        "station_id",
        "date",
        PREDICTION_COLUMN,
    ]
    assert predictions.loc[0, "station_id"] == "station-1"
    assert predictions.loc[0, "date"] == pd.Timestamp(
        "2024-01-01", tz="Asia/Kolkata"
    )
    assert predictions.loc[0, PREDICTION_COLUMN] == 123.0
    assert model.matrix is not None
    assert model.matrix.shape == (1, 41)
    assert np.isnan(model.matrix[0, FEATURE_NAMES.index("aqi_current_day")])


def test_inference_allows_predictors_without_optional_metadata() -> None:
    model = RecordingRegressor()
    predictor = Candidate03Predictor(model, _manifest())  # type: ignore[arg-type]

    predictions = predictor.predict(_inference_frame().loc[:, list(FEATURE_NAMES)])

    assert predictions.columns.tolist() == [PREDICTION_COLUMN]
    assert predictions[PREDICTION_COLUMN].tolist() == [123.0]


def test_inference_rejects_missing_unexpected_and_duplicate_columns() -> None:
    predictor = Candidate03Predictor(RecordingRegressor(), _manifest())  # type: ignore[arg-type]
    frame = _inference_frame()

    with pytest.raises(ValueError, match="missing=.*pm25_mean_origin_day"):
        predictor.predict(frame.drop(columns="pm25_mean_origin_day"))
    with pytest.raises(ValueError, match="unexpected=.*aqi_next_day"):
        predictor.predict(frame.assign(aqi_next_day=100.0))

    duplicate = pd.concat(
        [frame, frame.loc[:, ["aqi_current_day"]]],
        axis=1,
    )
    with pytest.raises(ValueError, match="duplicate column names"):
        predictor.predict(duplicate)


def test_predictor_rejects_manifest_feature_or_configuration_mismatch() -> None:
    wrong_features = _manifest()
    wrong_features["ordered_feature_names"] = list(reversed(FEATURE_NAMES))
    with pytest.raises(ValueError, match="exact 41-feature order"):
        Candidate03Predictor(RecordingRegressor(), wrong_features)  # type: ignore[arg-type]

    wrong_configuration = _manifest()
    wrong_configuration["estimator_configuration"] = {
        **dict(ESTIMATOR_CONFIGURATION),
        "learning_rate": 0.03,
    }
    with pytest.raises(ValueError, match="configuration does not match"):
        Candidate03Predictor(RecordingRegressor(), wrong_configuration)  # type: ignore[arg-type]


def test_inference_rejects_infinite_predictor_values() -> None:
    frame = _inference_frame()
    frame.loc[0, "pm25_mean_origin_day"] = np.inf
    predictor = Candidate03Predictor(RecordingRegressor(), _manifest())  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Infinite predictor values"):
        predictor.predict(frame)


def test_loader_rejects_checksum_mismatch(tmp_path: Path) -> None:
    model_path = tmp_path / DEFAULT_MODEL_PATH.name
    model_path.write_bytes(b"not the candidate model")
    manifest_path = tmp_path / DEFAULT_MANIFEST_PATH.name
    manifest_path.write_text(json.dumps(_manifest()), encoding="utf-8")

    with pytest.raises(ValueError, match="checksum"):
        load_candidate_03(model_path, manifest_path)


@pytest.mark.skipif(
    not (
        DEFAULT_MODEL_PATH.is_file()
        and DEFAULT_MANIFEST_PATH.is_file()
        and DEFAULT_EXPERIMENTAL_DATASET.is_file()
        and SAVED_PREDICTIONS_PATH.is_file()
    ),
    reason="Local Candidate 03 artifact and protected evaluation data are required.",
)
def test_serialized_model_reproduces_all_saved_2024_predictions() -> None:
    predictor = load_candidate_03()
    saved = pd.read_parquet(SAVED_PREDICTIONS_PATH, engine="pyarrow")
    saved["station_id"] = saved["station_id"].astype("string")
    saved["date"] = pd.to_datetime(saved["date"], errors="raise")

    feature_rows = pd.read_parquet(
        DEFAULT_EXPERIMENTAL_DATASET,
        columns=["station_id", "date", *FEATURE_NAMES],
        filters=[
            ("date", ">=", pd.Timestamp("2024-01-01", tz="Asia/Kolkata")),
            ("date", "<", pd.Timestamp("2025-01-01", tz="Asia/Kolkata")),
        ],
        engine="pyarrow",
    )
    feature_rows["station_id"] = feature_rows["station_id"].astype("string")
    feature_rows["date"] = pd.to_datetime(feature_rows["date"], errors="raise")
    inference_input = saved.loc[:, ["station_id", "date"]].merge(
        feature_rows,
        on=["station_id", "date"],
        how="left",
        validate="one_to_one",
    )
    assert len(inference_input) == 12_567
    assert "aqi_next_day" not in inference_input.columns

    regenerated = predictor.predict(inference_input)
    aligned = saved.loc[
        :, ["station_id", "date", "predicted_aqi"]
    ].merge(
        regenerated,
        on=["station_id", "date"],
        how="outer",
        validate="one_to_one",
        suffixes=("_saved", "_packaged"),
        indicator=True,
    )
    assert len(aligned) == 12_567
    assert aligned["_merge"].eq("both").all()
    differences = np.abs(
        aligned["predicted_aqi_packaged"].to_numpy(dtype="float64")
        - aligned["predicted_aqi_saved"].to_numpy(dtype="float64")
    )
    assert float(differences.max(initial=0.0)) == pytest.approx(0.0, abs=1e-5)
    np.testing.assert_allclose(
        aligned["predicted_aqi_packaged"].to_numpy(dtype="float64"),
        aligned["predicted_aqi_saved"].to_numpy(dtype="float64"),
        rtol=1e-6,
        atol=1e-5,
    )
    assert predictor._model.get_booster().num_boosted_rounds() == BOOSTING_ROUNDS


def test_manifest_checksum_matches_model_when_packaged_artifact_exists() -> None:
    if not DEFAULT_MODEL_PATH.is_file() or not DEFAULT_MANIFEST_PATH.is_file():
        pytest.skip("Local Candidate 03 artifact is not present.")
    manifest = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
    digest = hashlib.sha256(DEFAULT_MODEL_PATH.read_bytes()).hexdigest()

    assert manifest["artifact"]["sha256"] == digest
