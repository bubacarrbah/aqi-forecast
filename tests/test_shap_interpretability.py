"""Tests for the frozen-model TreeSHAP interpretation workflow."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.shap_interpretability import (
    FEATURE_NAMES,
    _feature_effect_summaries,
    _fit_reconstructed_model,
    _tree_shap_values,
)


@pytest.fixture()
def small_model_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(42)
    feature_values = rng.normal(size=(48, len(FEATURE_NAMES)))
    feature_values[::5, 0] = np.nan
    feature_values[::7, 11] = np.nan
    features = pd.DataFrame(feature_values, columns=FEATURE_NAMES)
    target = (
        np.nan_to_num(features["aqi_current_day"].to_numpy(), nan=0.0)
        + 2.0 * features["aqi_lag_1d"].to_numpy()
        - features["aqi_lag_2d"].to_numpy()
    )
    training = features.copy()
    training["aqi_next_day"] = target
    validation = features.iloc[:12].reset_index(drop=True)
    return training, validation


def test_tree_shap_values_align_and_reconstruct_with_native_missing_values(
    small_model_data: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    training, validation = small_model_data
    model, _, _ = _fit_reconstructed_model(
        training,
        {
            "max_depth": 2,
            "min_child_weight": 1,
            "learning_rate": 0.1,
            "subsample": 1.0,
            "colsample_bytree": 1.0,
            "reg_lambda": 1.0,
            "reg_alpha": 0.0,
            "gamma": 0.0,
        },
        boosting_rounds=5,
    )

    explanation, reconstruction = _tree_shap_values(model, validation)

    assert explanation.values.shape == (len(validation), len(FEATURE_NAMES))
    assert list(explanation.feature_names) == list(FEATURE_NAMES)
    assert reconstruction["passed"] is True
    assert np.isnan(explanation.data[0, FEATURE_NAMES.index("aqi_current_day")])
    assert np.isfinite(explanation.values).all()


def test_tree_shap_rejects_misaligned_feature_order(
    small_model_data: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    training, validation = small_model_data
    model, _, _ = _fit_reconstructed_model(
        training,
        {"max_depth": 2},
        boosting_rounds=2,
    )

    with pytest.raises(ValueError, match="feature order"):
        _tree_shap_values(model, validation, feature_names=tuple(reversed(FEATURE_NAMES)))


def test_feature_effect_quantiles_handle_numpy_qcut_results(
    small_model_data: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    training, validation = small_model_data
    model, _, _ = _fit_reconstructed_model(
        training,
        {"max_depth": 2},
        boosting_rounds=2,
    )
    explanation, _ = _tree_shap_values(model, validation)

    feature_effects, directional_effects = _feature_effect_summaries(explanation)

    assert len(feature_effects) == len(FEATURE_NAMES)
    assert not directional_effects.empty
    assert set(directional_effects["feature"]) <= set(FEATURE_NAMES)
