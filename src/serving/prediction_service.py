"""Framework-independent orchestration for Candidate 03 live predictions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost.core import XGBoostError

from src.features.build_live_features import (
    INDIA_TIMEZONE,
    EligibilityPolicy,
    build_live_features,
)
from src.models.candidate_03_inference import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_MODEL_PATH,
    PREDICTION_COLUMN,
    Candidate03Predictor,
    load_candidate_03,
)


PREDICTION_COLUMNS = (
    "station_id",
    "forecast_origin_date",
    "target_date",
    PREDICTION_COLUMN,
)
FEATURE_METADATA_COLUMNS = ("station_id", "date")


class PredictionServiceError(RuntimeError):
    """Base error for prediction-service failures."""


class ModelLoadingError(PredictionServiceError):
    """The packaged model or manifest could not be loaded and validated."""


class InvalidObservationInputError(PredictionServiceError):
    """Observation input failed live feature-builder validation."""


class PredictionError(PredictionServiceError):
    """Inference failed or returned results that violate the service contract."""


@dataclass(frozen=True)
class PredictionServiceResult:
    """Successful predictions and the full station-level eligibility report."""

    predictions: pd.DataFrame
    eligibility: pd.DataFrame


def _empty_predictions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "station_id": pd.Series(dtype="string"),
            "forecast_origin_date": pd.Series(
                dtype=f"datetime64[ns, {INDIA_TIMEZONE}]"
            ),
            "target_date": pd.Series(dtype=f"datetime64[ns, {INDIA_TIMEZONE}]"),
            PREDICTION_COLUMN: pd.Series(dtype="float64"),
        }
    )


class Candidate03PredictionService:
    """Build live features and predict AQI without training or web dependencies."""

    def __init__(
        self,
        predictor: Candidate03Predictor,
        eligibility_policy: EligibilityPolicy,
    ) -> None:
        if not isinstance(eligibility_policy, EligibilityPolicy):
            raise TypeError("eligibility_policy must be an EligibilityPolicy.")
        self._predictor = predictor
        self._eligibility_policy = eligibility_policy

    @property
    def eligibility_policy(self) -> EligibilityPolicy:
        return self._eligibility_policy

    @property
    def model_artifact_sha256(self) -> str:
        artifact = getattr(self._predictor, "manifest", {}).get("artifact", {})
        checksum = artifact.get("sha256") if isinstance(artifact, dict) else None
        if not isinstance(checksum, str):
            raise PredictionError("Candidate 03 artifact checksum is unavailable.")
        return checksum

    @classmethod
    def from_artifacts(
        cls,
        *,
        eligibility_policy: EligibilityPolicy,
        model_path: Path = DEFAULT_MODEL_PATH,
        manifest_path: Path = DEFAULT_MANIFEST_PATH,
    ) -> Candidate03PredictionService:
        """Load and validate Candidate 03 once, then retain it for requests."""
        if not isinstance(eligibility_policy, EligibilityPolicy):
            raise TypeError("eligibility_policy must be an EligibilityPolicy.")
        try:
            predictor = load_candidate_03(model_path, manifest_path)
        except (OSError, TypeError, ValueError, XGBoostError) as error:
            raise ModelLoadingError(
                "Could not load and validate the Candidate 03 model artifacts."
            ) from error
        return cls(predictor, eligibility_policy)

    def predict(
        self,
        *,
        historical_hourly_observations: pd.DataFrame,
        latest_hourly_observations: pd.DataFrame,
        forecast_date: date | datetime | str | pd.Timestamp,
    ) -> PredictionServiceResult:
        """Return forecasts for eligible stations and the builder's full report."""
        try:
            feature_rows, eligibility = build_live_features(
                historical_hourly_observations,
                latest_hourly_observations,
                forecast_date,
                self._eligibility_policy,
            )
        except (TypeError, ValueError) as error:
            raise InvalidObservationInputError(
                "Could not prepare live features from the supplied observations."
            ) from error

        if not isinstance(feature_rows, pd.DataFrame) or not isinstance(
            eligibility, pd.DataFrame
        ):
            raise PredictionError("The live feature builder returned invalid results.")

        eligible_keys = self._eligible_keys(eligibility)
        if feature_rows.empty:
            if not eligible_keys.empty:
                raise PredictionError(
                    "The live builder marked stations eligible but returned no features."
                )
            return PredictionServiceResult(_empty_predictions(), eligibility)
        if eligible_keys.empty:
            raise PredictionError(
                "The live builder returned features without eligible stations."
            )

        feature_keys = self._validate_feature_rows(feature_rows)
        self._validate_key_alignment(eligible_keys, feature_keys, "feature rows")

        try:
            predictions = self._predictor.predict(feature_rows)
        except (TypeError, ValueError, RuntimeError, XGBoostError) as error:
            raise PredictionError("Candidate 03 inference failed.") from error

        self._validate_prediction_rows(predictions, feature_keys)
        predictions = predictions.copy()
        predictions = predictions.rename(columns={"date": "forecast_origin_date"})
        predictions["target_date"] = (
            predictions["forecast_origin_date"] + pd.DateOffset(days=1)
        )
        predictions = predictions.loc[:, list(PREDICTION_COLUMNS)].sort_values(
            ["station_id", "forecast_origin_date"], kind="stable"
        )
        return PredictionServiceResult(
            predictions.reset_index(drop=True),
            eligibility,
        )

    def predict_manual(
        self,
        feature_values: dict[str, float],
    ) -> float:
        """Predict from an already-engineered 41-feature what-if vector."""
        from src.models.candidate_03 import FEATURE_NAMES, validate_feature_order

        if set(feature_values) != set(FEATURE_NAMES):
            raise InvalidObservationInputError(
                "Manual prediction requires exactly the Candidate 03 feature set."
            )
        frame = pd.DataFrame(
            [{name: feature_values[name] for name in FEATURE_NAMES}],
            columns=list(FEATURE_NAMES),
        )
        validate_feature_order(list(frame.columns))
        try:
            result = self._predictor.predict(frame)
        except (TypeError, ValueError, RuntimeError, XGBoostError) as error:
            raise PredictionError("Candidate 03 inference failed.") from error
        if PREDICTION_COLUMN not in result or len(result) != 1:
            raise PredictionError("Candidate 03 returned an invalid manual prediction.")
        value = float(result.iloc[0][PREDICTION_COLUMN])
        if not np.isfinite(value):
            raise PredictionError("Candidate 03 returned a non-finite manual prediction.")
        return value

    @staticmethod
    def _eligible_keys(eligibility: pd.DataFrame) -> pd.DataFrame:
        if eligibility.empty:
            return pd.DataFrame(columns=list(FEATURE_METADATA_COLUMNS))
        if eligibility.columns.has_duplicates:
            raise PredictionError("The eligibility report has duplicate columns.")
        required_columns = {"station_id", "forecast_date", "eligible"}
        missing = sorted(required_columns - set(eligibility.columns))
        if missing:
            raise PredictionError(
                f"The eligibility report is missing columns: {missing}."
            )
        if eligibility["station_id"].isna().any() or eligibility[
            "station_id"
        ].duplicated().any():
            raise PredictionError(
                "The eligibility report contains missing or duplicate station IDs."
            )
        eligible = eligibility.loc[eligibility["eligible"].eq(True)]
        keys = eligible.loc[:, ["station_id", "forecast_date"]].rename(
            columns={"forecast_date": "date"}
        )
        keys["station_id"] = keys["station_id"].astype("string")
        return keys.reset_index(drop=True)

    @staticmethod
    def _validate_feature_rows(features: pd.DataFrame) -> pd.DataFrame:
        if features.columns.has_duplicates:
            raise PredictionError("Live feature rows have duplicate columns.")
        required = set(FEATURE_METADATA_COLUMNS)
        missing = sorted(required - set(features.columns))
        if missing:
            raise PredictionError(
                f"Live feature rows are missing metadata columns: {missing}."
            )
        keys = features.loc[:, list(FEATURE_METADATA_COLUMNS)].copy()
        keys["station_id"] = keys["station_id"].astype("string")
        if keys["station_id"].isna().any() or keys.duplicated().any():
            raise PredictionError(
                "Live feature rows contain missing station IDs or duplicate keys."
            )
        return keys.reset_index(drop=True)

    @staticmethod
    def _validate_key_alignment(
        expected: pd.DataFrame,
        actual: pd.DataFrame,
        description: str,
    ) -> None:
        if expected.duplicated().any() or actual.duplicated().any():
            raise PredictionError(f"Duplicate station/date keys in {description}.")
        try:
            compared = expected.merge(
                actual,
                on=list(FEATURE_METADATA_COLUMNS),
                how="outer",
                validate="one_to_one",
                indicator=True,
            )
        except (KeyError, ValueError, TypeError) as error:
            raise PredictionError(
                f"Could not validate station/date alignment for {description}."
            ) from error
        if not compared["_merge"].eq("both").all():
            raise PredictionError(
                f"Station/date alignment mismatch in {description}."
            )

    @classmethod
    def _validate_prediction_rows(
        cls,
        predictions: pd.DataFrame,
        expected_keys: pd.DataFrame,
    ) -> None:
        if not isinstance(predictions, pd.DataFrame):
            raise PredictionError("Candidate 03 did not return a DataFrame.")
        if predictions.columns.has_duplicates:
            raise PredictionError("Candidate 03 returned duplicate columns.")
        required_columns = {*FEATURE_METADATA_COLUMNS, PREDICTION_COLUMN}
        missing = sorted(required_columns - set(predictions.columns))
        unexpected = sorted(set(predictions.columns) - required_columns)
        if missing or unexpected:
            raise PredictionError(
                f"Invalid prediction columns; missing={missing}, "
                f"unexpected={unexpected}."
            )
        if len(predictions) != len(expected_keys):
            raise PredictionError(
                "Candidate 03 returned an unexpected number of station predictions."
            )

        keys = predictions.loc[:, list(FEATURE_METADATA_COLUMNS)].copy()
        keys["station_id"] = keys["station_id"].astype("string")
        if keys["station_id"].isna().any() or keys.duplicated().any():
            raise PredictionError(
                "Candidate 03 returned missing station IDs or duplicate station/date rows."
            )
        cls._validate_key_alignment(expected_keys, keys, "prediction rows")

        try:
            values = pd.to_numeric(
                predictions[PREDICTION_COLUMN], errors="raise"
            ).to_numpy(dtype="float64")
        except (TypeError, ValueError) as error:
            raise PredictionError("Candidate 03 returned non-numeric predictions.") from error
        if not np.isfinite(values).all():
            raise PredictionError("Candidate 03 returned non-finite predictions.")
        predictions[PREDICTION_COLUMN] = values
