"""Tests for framework-independent Candidate 03 prediction serving."""

from __future__ import annotations

import hashlib
import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.aqi import POLLUTANTS
from src.features.build_live_features import EligibilityPolicy, build_live_features
from src.models.candidate_03 import (
    CANDIDATE_ID,
    ESTIMATOR_CONFIGURATION,
    FEATURE_NAMES,
    MODEL_NAME,
    MODEL_VERSION,
    TARGET_COLUMN,
)
from src.models.candidate_03_inference import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_MODEL_PATH,
    Candidate03Predictor,
    PREDICTION_COLUMN,
    load_candidate_03,
)
from src.serving.prediction_service import (
    Candidate03PredictionService,
    InvalidObservationInputError,
    ModelLoadingError,
    PREDICTION_COLUMNS,
    PredictionError,
)


IST = "Asia/Kolkata"
FORECAST_DATE = pd.Timestamp("2024-01-10", tz=IST)
POLLUTANT_COLUMNS = {
    name: str(definition["column"]) for name, definition in POLLUTANTS.items()
}


class RecordingModel:
    def __init__(self) -> None:
        self.matrix: np.ndarray | None = None

    def predict(self, matrix: np.ndarray) -> np.ndarray:
        self.matrix = matrix.copy()
        return 100.0 + np.arange(len(matrix), dtype="float64")


class RecordingPredictor:
    def __init__(self, predictor: Candidate03Predictor) -> None:
        self.predictor = predictor
        self.calls = 0
        self.input_frame: pd.DataFrame | None = None

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        self.calls += 1
        self.input_frame = frame.copy()
        return self.predictor.predict(frame)


class CountingPredictor:
    def __init__(self) -> None:
        self.calls = 0

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        self.calls += 1
        return frame.loc[:, ["station_id", "date"]].assign(
            predicted_aqi=123.0
        )


class FixedPredictor:
    def __init__(self, result: object) -> None:
        self.result = result

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        if isinstance(self.result, Exception):
            raise self.result
        return self.result.copy()  # type: ignore[union-attr]


def _manifest(checksum: str = "0" * 64) -> dict[str, object]:
    return {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "candidate_id": CANDIDATE_ID,
        "target_column": TARGET_COLUMN,
        "ordered_feature_names": list(FEATURE_NAMES),
        "estimator_configuration": dict(ESTIMATOR_CONFIGURATION),
        "artifact": {
            "file": DEFAULT_MODEL_PATH.name,
            "serialization_format": "xgboost-json",
            "sha256": checksum,
        },
    }


def _policy() -> EligibilityPolicy:
    return EligibilityPolicy(
        max_latest_observation_age=timedelta(hours=2),
        minimum_current_day_hourly_observations=20,
        require_valid_current_day_aqi=True,
        minimum_historical_context_days=5,
    )


def _hourly(station_id: str) -> pd.DataFrame:
    timestamps = pd.date_range(
        "2024-01-02 00:00",
        "2024-01-10 23:00",
        freq="h",
        tz=IST,
    )
    frame: dict[str, object] = {
        "station_id": station_id,
        "station_name": f"Station {station_id}",
        "agency": "CPCB",
        "timestamp": timestamps,
        POLLUTANT_COLUMNS["PM2.5"]: [
            20.0 + timestamp.day for timestamp in timestamps
        ],
        POLLUTANT_COLUMNS["PM10"]: 60.0,
        POLLUTANT_COLUMNS["NO2"]: 30.0,
        POLLUTANT_COLUMNS["SO2"]: 20.0,
        POLLUTANT_COLUMNS["CO"]: 0.5,
        POLLUTANT_COLUMNS["O3"]: 30.0,
        POLLUTANT_COLUMNS["NH3"]: 15.0,
        "AT (°C)": 25.0,
        "RH (%)": 50.0,
        "WS (m/s)": 2.0,
    }
    return pd.DataFrame(frame)


def _split(
    observations: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    local_dates = pd.to_datetime(observations["timestamp"], utc=True).dt.tz_convert(
        IST
    ).dt.normalize()
    historical = observations.loc[local_dates < FORECAST_DATE].copy()
    latest = observations.loc[local_dates == FORECAST_DATE].copy()
    return historical, latest


def _service(
    predictor: object | None = None,
) -> tuple[Candidate03PredictionService, RecordingModel | None]:
    model = RecordingModel() if predictor is None else None
    if predictor is None:
        predictor = RecordingPredictor(
            Candidate03Predictor(model, _manifest())  # type: ignore[arg-type]
        )
    return Candidate03PredictionService(predictor, _policy()), model  # type: ignore[arg-type]


def _valid_prediction_frame(features: pd.DataFrame) -> pd.DataFrame:
    return features.loc[:, ["station_id", "date"]].assign(
        predicted_aqi=np.arange(len(features), dtype="float64") + 120.0
    )


def test_predicts_single_station_and_preserves_origin_and_target_dates() -> None:
    historical, latest = _split(_hourly("A"))
    service, _ = _service()

    result = service.predict(
        historical_hourly_observations=historical,
        latest_hourly_observations=latest,
        forecast_date=FORECAST_DATE,
    )

    assert result.predictions.columns.tolist() == list(PREDICTION_COLUMNS)
    assert result.predictions["station_id"].tolist() == ["A"]
    assert result.predictions["forecast_origin_date"].tolist() == [FORECAST_DATE]
    assert result.predictions["target_date"].tolist() == [
        pd.Timestamp("2024-01-11", tz=IST)
    ]
    assert np.isfinite(result.predictions[PREDICTION_COLUMN]).all()
    assert result.eligibility.loc[0, "eligible"]


def test_numeric_string_predictions_are_returned_as_float64() -> None:
    historical, latest = _split(_hourly("A"))
    predictor = FixedPredictor(
        pd.DataFrame(
            {
                "station_id": ["A"],
                "date": [FORECAST_DATE],
                PREDICTION_COLUMN: ["123.5"],
            }
        )
    )
    service, _ = _service(predictor)

    result = service.predict(
        historical_hourly_observations=historical,
        latest_hourly_observations=latest,
        forecast_date=FORECAST_DATE,
    )

    assert result.predictions[PREDICTION_COLUMN].dtype == np.dtype("float64")
    assert result.predictions[PREDICTION_COLUMN].tolist() == [123.5]


def test_predicts_multiple_stations_in_one_batch() -> None:
    observations = pd.concat([_hourly("A"), _hourly("B")], ignore_index=True)
    historical, latest = _split(observations)
    service, model = _service()

    result = service.predict(
        historical_hourly_observations=historical,
        latest_hourly_observations=latest,
        forecast_date=FORECAST_DATE,
    )

    assert result.predictions["station_id"].tolist() == ["A", "B"]
    assert result.predictions[PREDICTION_COLUMN].tolist() == [100.0, 101.0]
    assert model is not None and model.matrix is not None
    assert model.matrix.shape == (2, 41)


def test_predictions_exclude_ineligible_stations_but_keep_their_report() -> None:
    observations = pd.concat([_hourly("A"), _hourly("B")], ignore_index=True)
    historical, latest = _split(observations)
    latest = latest.loc[latest["station_id"] == "A"].copy()
    predictor = CountingPredictor()
    service, _ = _service(predictor)

    result = service.predict(
        historical_hourly_observations=historical,
        latest_hourly_observations=latest,
        forecast_date=FORECAST_DATE,
    )

    assert result.predictions["station_id"].tolist() == ["A"]
    assert result.eligibility.set_index("station_id").loc["A", "eligible"]
    station_b = result.eligibility.set_index("station_id").loc["B"]
    assert not station_b["eligible"]
    assert "no_current_day_observations" in station_b["eligibility_reasons"]
    assert predictor.calls == 1


def test_feature_order_nan_values_and_target_independence_at_predictor_boundary() -> None:
    observations = _hourly("A")
    current_day = pd.to_datetime(observations["timestamp"]).dt.normalize()
    observations.loc[
        current_day == FORECAST_DATE, POLLUTANT_COLUMNS["PM2.5"]
    ] = np.nan
    historical, latest = _split(observations)
    service, model = _service()
    recording_predictor = service._predictor

    result = service.predict(
        historical_hourly_observations=historical,
        latest_hourly_observations=latest,
        forecast_date=FORECAST_DATE,
    )

    assert isinstance(recording_predictor, RecordingPredictor)
    assert recording_predictor.input_frame is not None
    assert recording_predictor.input_frame.columns.tolist() == [
        "station_id",
        "date",
        *FEATURE_NAMES,
    ]
    assert "aqi_next_day" not in recording_predictor.input_frame.columns
    assert model is not None and model.matrix is not None
    assert np.isnan(
        model.matrix[0, FEATURE_NAMES.index("pm25_mean_origin_day")]
    )
    assert len(result.predictions) == 1


def test_empty_and_no_eligible_requests_return_stable_empty_predictions() -> None:
    predictor = CountingPredictor()
    service, _ = _service(predictor)

    empty_result = service.predict(
        historical_hourly_observations=pd.DataFrame(),
        latest_hourly_observations=pd.DataFrame(),
        forecast_date=FORECAST_DATE,
    )
    assert empty_result.predictions.empty
    assert empty_result.predictions.columns.tolist() == list(PREDICTION_COLUMNS)
    assert empty_result.eligibility.empty
    assert predictor.calls == 0

    historical, _ = _split(_hourly("A"))
    no_latest_result = service.predict(
        historical_hourly_observations=historical,
        latest_hourly_observations=pd.DataFrame(),
        forecast_date=FORECAST_DATE,
    )
    assert no_latest_result.predictions.empty
    assert no_latest_result.predictions.columns.tolist() == list(PREDICTION_COLUMNS)
    assert not no_latest_result.eligibility.loc[0, "eligible"]
    assert predictor.calls == 0


@pytest.mark.parametrize("invalid", ["missing_column", "duplicate_observation"])
def test_invalid_observations_are_wrapped_with_original_cause(invalid: str) -> None:
    historical, latest = _split(_hourly("A"))
    if invalid == "missing_column":
        historical = historical.drop(columns="station_name")
    else:
        historical = pd.concat(
            [historical, historical.iloc[[0]]],
            ignore_index=True,
        )
    service, _ = _service()

    with pytest.raises(InvalidObservationInputError) as caught:
        service.predict(
            historical_hourly_observations=historical,
            latest_hourly_observations=latest,
            forecast_date=FORECAST_DATE,
        )
    assert isinstance(caught.value.__cause__, ValueError)


def test_from_artifacts_loads_once_and_wraps_model_load_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.serving.prediction_service as service_module

    predictor = CountingPredictor()
    calls: list[tuple[Path, Path]] = []

    def loader(model_path: Path, manifest_path: Path) -> CountingPredictor:
        calls.append((Path(model_path), Path(manifest_path)))
        return predictor

    monkeypatch.setattr(service_module, "load_candidate_03", loader)
    service = Candidate03PredictionService.from_artifacts(
        eligibility_policy=_policy(),
        model_path=DEFAULT_MODEL_PATH,
        manifest_path=DEFAULT_MANIFEST_PATH,
    )
    assert service._predictor is predictor
    assert len(calls) == 1

    def failing_loader(*args: object) -> None:
        raise ValueError("manifest checksum mismatch")

    monkeypatch.setattr(service_module, "load_candidate_03", failing_loader)
    with pytest.raises(ModelLoadingError) as caught:
        Candidate03PredictionService.from_artifacts(
            eligibility_policy=_policy(),
            model_path=DEFAULT_MODEL_PATH,
            manifest_path=DEFAULT_MANIFEST_PATH,
        )
    assert isinstance(caught.value.__cause__, ValueError)


@pytest.mark.parametrize("failure", ["checksum", "manifest"])
def test_real_loader_checksum_and_manifest_errors_are_wrapped(
    tmp_path: Path,
    failure: str,
) -> None:
    model_path = tmp_path / DEFAULT_MODEL_PATH.name
    manifest_path = tmp_path / DEFAULT_MANIFEST_PATH.name
    model_path.write_bytes(b"not a Candidate 03 model")
    manifest = _manifest(hashlib.sha256(model_path.read_bytes()).hexdigest())
    if failure == "checksum":
        manifest["artifact"]["sha256"] = "0" * 64  # type: ignore[index]
    else:
        manifest["candidate_id"] = "wrong_candidate"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ModelLoadingError) as caught:
        Candidate03PredictionService.from_artifacts(
            eligibility_policy=_policy(),
            model_path=model_path,
            manifest_path=manifest_path,
        )
    assert isinstance(caught.value.__cause__, ValueError)


def test_inference_failure_is_wrapped_and_not_returned_as_ineligibility() -> None:
    historical, latest = _split(_hourly("A"))
    service, _ = _service(FixedPredictor(ValueError("model inference failed")))

    with pytest.raises(PredictionError) as caught:
        service.predict(
            historical_hourly_observations=historical,
            latest_hourly_observations=latest,
            forecast_date=FORECAST_DATE,
        )
    assert isinstance(caught.value.__cause__, ValueError)


@pytest.mark.parametrize(
    ("result_factory", "message"),
    [
        (
            lambda features: _valid_prediction_frame(features).assign(
                predicted_aqi=np.inf
            ),
            "non-finite",
        ),
        (
            lambda features: _valid_prediction_frame(features).iloc[0:0],
            "unexpected number",
        ),
        (
            lambda features: _valid_prediction_frame(features).assign(
                station_id="unexpected-station"
            ),
            "alignment mismatch",
        ),
    ],
)
def test_invalid_prediction_outputs_are_rejected(
    result_factory,
    message: str,
) -> None:
    historical, latest = _split(_hourly("A"))
    feature_rows, _ = build_live_features(
        historical, latest, FORECAST_DATE, _policy()
    )
    predictor = FixedPredictor(result_factory(feature_rows))
    service, _ = _service(predictor)

    with pytest.raises(PredictionError, match=message):
        service.predict(
            historical_hourly_observations=historical,
            latest_hourly_observations=latest,
            forecast_date=FORECAST_DATE,
        )


def test_duplicate_station_date_predictions_are_rejected() -> None:
    observations = pd.concat([_hourly("A"), _hourly("B")], ignore_index=True)
    historical, latest = _split(observations)
    feature_rows, _ = build_live_features(
        historical, latest, FORECAST_DATE, _policy()
    )
    duplicated = _valid_prediction_frame(feature_rows).iloc[[0, 0]].reset_index(
        drop=True
    )
    service, _ = _service(FixedPredictor(duplicated))

    with pytest.raises(PredictionError, match="duplicate station/date"):
        service.predict(
            historical_hourly_observations=historical,
            latest_hourly_observations=latest,
            forecast_date=FORECAST_DATE,
        )


@pytest.mark.skipif(
    not DEFAULT_MODEL_PATH.is_file() or not DEFAULT_MANIFEST_PATH.is_file(),
    reason="Local packaged Candidate 03 artifact is required.",
)
def test_packaged_artifact_predicts_from_live_features() -> None:
    historical, latest = _split(_hourly("A"))
    service = Candidate03PredictionService.from_artifacts(
        eligibility_policy=_policy(),
    )

    result = service.predict(
        historical_hourly_observations=historical,
        latest_hourly_observations=latest,
        forecast_date=FORECAST_DATE,
    )

    assert len(result.predictions) == 1
    assert result.predictions["station_id"].tolist() == ["A"]
    assert np.isfinite(result.predictions[PREDICTION_COLUMN]).all()
    assert len(service.model_artifact_sha256) == 64
