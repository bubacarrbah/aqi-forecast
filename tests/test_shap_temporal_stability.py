"""Focused tests for chronological SHAP stability analysis."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import shap

from src.evaluation.shap_interpretability import (
    FEATURE_NAMES,
    _fit_reconstructed_model,
    _tree_shap_values,
)
from src.evaluation.shap_temporal_stability import (
    _group_shares,
    _importance_by_cohort,
    _period_rows,
    _rank_comparisons,
    _validate_frozen_configuration,
)


def _period_frame() -> pd.DataFrame:
    dates = pd.to_datetime(
        [
            "2020-12-30",
            "2020-12-31",
            "2021-01-01",
            "2021-01-02",
            "2023-12-30",
            "2023-12-31",
            "2024-01-01",
            "2024-01-02",
            "2024-12-30",
            "2024-12-31",
        ],
    ).tz_localize("Asia/Kolkata")
    return pd.DataFrame(
        {
            "station_id": pd.Series(["station-a"] * len(dates), dtype="string"),
            "date": dates,
            "aqi_next_day": [50, 60, 70, 80, 90, 100, 110, 120, 130, 140],
        }
    )


def test_period_rows_apply_purge_and_keep_station_date_partitions_separate() -> None:
    training, validation, boundaries = _period_rows(_period_frame(), 2021)

    assert training["date"].max() == pd.Timestamp("2020-12-30", tz="Asia/Kolkata")
    assert validation["date"].min() == pd.Timestamp("2021-01-01", tz="Asia/Kolkata")
    assert boundaries["training_target_end"] == "2020-12-31"
    assert boundaries["validation_target_start"] == "2021-01-02"
    assert (training["date"] + pd.Timedelta(days=1)).max() < (
        validation["date"] + pd.Timedelta(days=1)
    ).min()
    assert not set(map(tuple, training[["station_id", "date"]].itertuples(index=False, name=None))) & set(
        map(tuple, validation[["station_id", "date"]].itertuples(index=False, name=None))
    )


def test_2024_uses_full_prior_calendar_year_training_partition() -> None:
    training, validation, boundaries = _period_rows(_period_frame(), 2024)

    assert training["date"].max() == pd.Timestamp("2023-12-31", tz="Asia/Kolkata")
    assert validation["date"].min() == pd.Timestamp("2024-01-01", tz="Asia/Kolkata")
    assert boundaries["training_target_end"] == "2024-01-01"
    assert boundaries["validation_target_start"] == "2024-01-02"
    assert validation["date"].max() == pd.Timestamp("2024-12-30", tz="Asia/Kolkata")


def test_frozen_candidate_and_rounds_are_enforced(tmp_path) -> None:
    tuning_report_path = tmp_path / "report.json"
    import src.evaluation.shap_interpretability as base

    report = json.loads(base.DEFAULT_TUNING_REPORT.read_text())
    report["selected_candidate"]["candidate_id"] = "candidate_04"
    with tuning_report_path.open("w") as stream:
        json.dump(report, stream)

    with pytest.raises(ValueError, match="Candidate 03"):
        _validate_frozen_configuration(report)


def test_year_and_cohort_importances_and_group_shares_are_well_formed() -> None:
    values = np.arange(8 * len(FEATURE_NAMES), dtype="float64").reshape(
        8,
        len(FEATURE_NAMES),
    )
    explanation = shap.Explanation(
        values=values,
        base_values=np.zeros(8),
        data=np.zeros_like(values),
        feature_names=list(FEATURE_NAMES),
    )
    severe = np.array([True, False, True, False, False, True, False, False])

    importance = _importance_by_cohort(2021, explanation, severe)
    groups = _group_shares(2021, explanation, severe)

    assert len(importance) == 3 * len(FEATURE_NAMES)
    assert set(importance["cohort"]) == {"all", "severe", "non_severe"}
    assert len(groups) == 3 * 5
    for _, cohort in groups.groupby("cohort"):
        assert cohort["share_of_total_mean_absolute_shap_percent"].sum() == pytest.approx(
            100.0
        )


def test_rank_correlations_and_top_feature_overlaps_compare_all_years() -> None:
    rows = []
    for year in (2021, 2022, 2023, 2024):
        for index, feature in enumerate(FEATURE_NAMES):
            rows.append(
                {
                    "year": year,
                    "cohort": "all",
                    "feature": feature,
                    "mean_abs_shap": float(len(FEATURE_NAMES) - index + year % 2),
                    "rank": index + 1,
                }
            )
    importance = pd.DataFrame(rows)

    correlations, overlaps = _rank_comparisons(importance)

    assert len(correlations) == 18
    assert correlations.loc[
        correlations["cohort"].eq("all"),
        "spearman_rank_correlation",
    ].eq(1.0).all()
    assert correlations.loc[
        correlations["cohort"].eq("severe"),
        "features_compared",
    ].eq(0).all()
    assert len(overlaps) == 36
    all_cohort_top5 = overlaps.loc[
        overlaps["cohort"].eq("all") & overlaps["top_n"].eq(5)
    ]
    assert all_cohort_top5["overlap_count"].eq(5).all()


def test_temporal_explanation_retains_missing_predictors_and_additivity() -> None:
    rng = np.random.default_rng(42)
    features = pd.DataFrame(
        rng.normal(size=(40, len(FEATURE_NAMES))),
        columns=FEATURE_NAMES,
    )
    features.iloc[::4, 0] = np.nan
    features["aqi_next_day"] = np.nan_to_num(
        features["aqi_current_day"].to_numpy(),
        nan=0.0,
    )
    training = features.iloc[:32].copy()
    validation = features.iloc[32:, : len(FEATURE_NAMES)].copy()
    model, _, _ = _fit_reconstructed_model(training, {"max_depth": 2}, 4)

    explanation, audit = _tree_shap_values(model, validation)

    assert explanation.values.shape == (len(validation), len(FEATURE_NAMES))
    assert np.isnan(explanation.data[0, 0])
    assert audit["passed"] is True
