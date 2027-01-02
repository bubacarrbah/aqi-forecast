"""Frozen model definition for tuned XGBoost Candidate 03."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType

from sklearn.pipeline import Pipeline

from src.features.build_features import get_feature_names
from src.features.experimental_features import EXPERIMENTAL_FEATURE_NAMES
from src.models.xgboost_model import build_xgboost_pipeline


CANDIDATE_ID = "candidate_03"
MODEL_NAME = "aqi_forecast_candidate_03"
MODEL_VERSION = "1.0.0"
TARGET_COLUMN = "aqi_next_day"
BOOSTING_ROUNDS = 336
PREDICTION_REPRODUCTION_RTOL = 1e-6
PREDICTION_REPRODUCTION_ATOL = 1e-5

FEATURE_NAMES = tuple([*get_feature_names(), *EXPERIMENTAL_FEATURE_NAMES])

SELECTED_HYPERPARAMETERS = MappingProxyType(
    {
        "subsample": 0.7,
        "reg_lambda": 10,
        "reg_alpha": 0.5,
        "min_child_weight": 8,
        "max_depth": 5,
        "learning_rate": 0.02,
        "gamma": 0,
        "colsample_bytree": 0.6,
    }
)

ESTIMATOR_CONFIGURATION = MappingProxyType(
    {
        "n_estimators": BOOSTING_ROUNDS,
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
)


def validate_feature_order(feature_names: Sequence[str]) -> None:
    """Require the exact Candidate 03 predictor sequence."""
    names = list(feature_names)
    if len(names) != len(set(names)):
        raise ValueError("Candidate 03 feature names must be unique.")
    if names != list(FEATURE_NAMES):
        raise ValueError(
            "Candidate 03 feature names must match the exact 41-feature order."
        )


def validate_candidate_definition(
    *,
    candidate_id: str,
    feature_names: Sequence[str],
    selected_hyperparameters: Mapping[str, object],
    boosting_rounds: int,
) -> None:
    """Validate recorded selection metadata against the frozen model definition."""
    if candidate_id != CANDIDATE_ID:
        raise ValueError(f"Expected {CANDIDATE_ID}; found {candidate_id!r}.")
    validate_feature_order(feature_names)
    if dict(selected_hyperparameters) != dict(SELECTED_HYPERPARAMETERS):
        raise ValueError("Selected Candidate 03 hyperparameters do not match.")
    if boosting_rounds != BOOSTING_ROUNDS:
        raise ValueError(
            f"Expected {BOOSTING_ROUNDS} boosting rounds; found {boosting_rounds}."
        )


def validate_estimator_configuration(configuration: Mapping[str, object]) -> None:
    """Require the complete recorded XGBoost estimator configuration."""
    if dict(configuration) != dict(ESTIMATOR_CONFIGURATION):
        raise ValueError("Candidate 03 estimator configuration does not match.")


def build_pipeline() -> Pipeline:
    """Build the frozen 41-feature pipeline without fitting it."""
    validate_feature_order(FEATURE_NAMES)
    pipeline = build_xgboost_pipeline(FEATURE_NAMES)
    pipeline.set_params(
        **{
            f"regressor__{name}": value
            for name, value in ESTIMATOR_CONFIGURATION.items()
        }
    )
    return pipeline
