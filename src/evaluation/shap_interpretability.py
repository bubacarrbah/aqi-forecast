"""Explain the frozen 41-feature tuned XGBoost AQI forecasting model with TreeSHAP."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import tempfile
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost

from src.evaluation.error_analysis import classify_aqi
from src.evaluation.tune_xgboost import (
    ACTUAL_COLUMN,
    CURRENT_AQI_COLUMN,
    DATE_COLUMN,
    KEY_COLUMNS,
    PREDICTOR_COLUMNS,
    PREDICTION_COLUMN,
    TARGET_COLUMN,
    _fixed_estimator_parameters,
    _load_date_range,
)
from src.evaluation.two_stage_aqi_forecasting import _selected_configuration
from src.features.build_features import get_feature_names
from src.features.experimental_features import (
    DEFAULT_OUTPUT as DEFAULT_EXPERIMENTAL_DATASET,
    EXPERIMENTAL_FEATURE_NAMES,
)
from src.models.xgboost_model import build_xgboost_pipeline
from src.models.candidate_03 import (
    PREDICTION_REPRODUCTION_ATOL,
    PREDICTION_REPRODUCTION_RTOL,
)


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TUNING_REPORT = PROJECT_ROOT / "reports" / "xgboost_tuning_results.json"
DEFAULT_PREDICTIONS = (
    PROJECT_ROOT / "data" / "processed" / "tuned_xgboost_2024_predictions.parquet"
)
DEFAULT_OUTPUT_DIRECTORY = PROJECT_ROOT / "reports" / "interpretability" / "shap"

BASE_FEATURES = tuple(get_feature_names())
FEATURE_NAMES = tuple(PREDICTOR_COLUMNS)
HISTORICAL_AQI_FEATURES = (
    "aqi_current_day",
    "aqi_lag_1d",
    "aqi_lag_2d",
    "aqi_lag_3d",
    "aqi_lag_7d",
    "aqi_rolling_mean_3d",
    "aqi_rolling_mean_7d",
)
POLLUTANT_FEATURES = (
    "pm25_mean_origin_day",
    "pm10_mean_origin_day",
    "no2_mean_origin_day",
    "so2_mean_origin_day",
    "co_mean_origin_day",
    "ozone_mean_origin_day",
    "nh3_mean_origin_day",
)
WEATHER_FEATURES = (
    "temperature_mean_origin_day",
    "humidity_mean_origin_day",
    "wind_speed_mean_origin_day",
)
CALENDAR_FEATURES = ("month", "day_of_week", "day_of_year")
FEATURE_GROUPS = {
    "historical_aqi": HISTORICAL_AQI_FEATURES,
    "pollutant_origin_day": POLLUTANT_FEATURES,
    "weather_origin_day": WEATHER_FEATURES,
    "calendar": CALENDAR_FEATURES,
    "experimental": tuple(EXPERIMENTAL_FEATURE_NAMES),
}
SEVERE_UNDERPREDICTION_THRESHOLD = 75.0
SHAP_RECONSTRUCTION_ATOL = 1e-3
CORRELATION_THRESHOLD = 0.80
DEPENDENCE_PLOT_COUNT = 5
RANDOM_SEED = 42


def _validate_features() -> None:
    expected = (*BASE_FEATURES, *EXPERIMENTAL_FEATURE_NAMES)
    if len(expected) != 41 or FEATURE_NAMES != expected:
        raise ValueError("Expected the exact ordered 41-feature experimental set.")
    flattened = [feature for features in FEATURE_GROUPS.values() for feature in features]
    if len(flattened) != len(set(flattened)) or set(flattened) != set(FEATURE_NAMES):
        raise ValueError("SHAP feature groups must cover each predictor exactly once.")
    forbidden = [
        feature
        for feature in FEATURE_NAMES
        if feature == TARGET_COLUMN
        or "target" in feature.lower()
        or "next_day" in feature.lower()
        or feature in {"station_id", "station_name", "agency", DATE_COLUMN}
    ]
    if forbidden:
        raise ValueError(f"Target-derived or identifier predictors are forbidden: {forbidden}")


def _read_json(path: Path) -> dict[str, object]:
    if not Path(path).is_file():
        raise FileNotFoundError(f"Tuning report not found: {path}")
    with Path(path).open(encoding="utf-8") as stream:
        report = json.load(stream)
    if not isinstance(report, dict):
        raise ValueError(f"Tuning report must contain a JSON object: {path}")
    return report


def _load_saved_predictions(path: Path) -> pd.DataFrame:
    if not Path(path).is_file():
        raise FileNotFoundError(f"2024 tuned-model predictions not found: {path}")
    predictions = pd.read_parquet(path, engine="pyarrow")
    required = {
        *KEY_COLUMNS,
        "target_date",
        ACTUAL_COLUMN,
        PREDICTION_COLUMN,
        CURRENT_AQI_COLUMN,
    }
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError(f"Saved 2024 predictions are missing columns: {missing}")
    predictions["station_id"] = predictions["station_id"].astype("string")
    predictions[DATE_COLUMN] = pd.to_datetime(
        predictions[DATE_COLUMN], errors="raise"
    )
    predictions["target_date"] = pd.to_datetime(
        predictions["target_date"], errors="raise"
    )
    if predictions.duplicated(list(KEY_COLUMNS)).any():
        raise ValueError("Saved 2024 predictions contain duplicate station/date keys.")
    return predictions.sort_values(list(KEY_COLUMNS), kind="stable").reset_index(
        drop=True
    )


def _align_saved_predictions(
    validation: pd.DataFrame,
    saved_predictions: pd.DataFrame,
) -> pd.DataFrame:
    features = validation.loc[
        :, [*KEY_COLUMNS, TARGET_COLUMN, CURRENT_AQI_COLUMN]
    ].copy()
    features["station_id"] = features["station_id"].astype("string")
    saved = saved_predictions.copy()
    saved["station_id"] = saved["station_id"].astype("string")
    joined = features.merge(
        saved,
        on=list(KEY_COLUMNS),
        how="outer",
        validate="one_to_one",
        suffixes=("_source", "_saved"),
        indicator=True,
    )
    if len(joined) != len(features) or not joined["_merge"].eq("both").all():
        raise ValueError("Saved tuned predictions do not exactly match 2024 dataset keys.")
    for saved_column, source_column in (
        (ACTUAL_COLUMN, TARGET_COLUMN),
        (f"{CURRENT_AQI_COLUMN}_saved", f"{CURRENT_AQI_COLUMN}_source"),
    ):
        if not np.allclose(
            joined[saved_column].to_numpy(dtype="float64", na_value=np.nan),
            joined[source_column].to_numpy(dtype="float64", na_value=np.nan),
            rtol=1e-12,
            atol=1e-8,
            equal_nan=True,
        ):
            raise ValueError(f"Saved predictions have mismatching {saved_column}.")
    expected_target_dates = joined[DATE_COLUMN] + pd.Timedelta(days=1)
    if not expected_target_dates.equals(joined["target_date"]):
        raise ValueError("Saved prediction target dates are not exact origin date + 1.")
    result = validation.merge(
        saved.loc[
            :,
            [
                *KEY_COLUMNS,
                "target_date",
                ACTUAL_COLUMN,
                PREDICTION_COLUMN,
                CURRENT_AQI_COLUMN,
            ],
        ],
        on=list(KEY_COLUMNS),
        how="left",
        validate="one_to_one",
        suffixes=("", "_saved"),
    )
    return result


def _fit_reconstructed_model(
    training: pd.DataFrame,
    selected_parameters: dict[str, object],
    boosting_rounds: int,
):
    target = training[TARGET_COLUMN].to_numpy(dtype="float64", na_value=np.nan)
    valid = np.isfinite(target)
    if not valid.any():
        raise ValueError("Training data has no finite AQI targets.")
    model = build_xgboost_pipeline(FEATURE_NAMES)
    parameters = _fixed_estimator_parameters(
        selected_parameters,
        n_estimators=boosting_rounds,
    )
    model.set_params(
        **{f"regressor__{key}": value for key, value in parameters.items()}
    )
    model.fit(
        training.loc[valid, list(FEATURE_NAMES)],
        target[valid],
    )
    return model, parameters, int(valid.sum())


def _tree_shap_values(
    model,
    validation: pd.DataFrame,
    *,
    feature_names: Sequence[str] = FEATURE_NAMES,
) -> tuple[shap.Explanation, dict[str, float]]:
    if tuple(feature_names) != FEATURE_NAMES:
        raise ValueError("SHAP feature order differs from the model feature order.")
    transformer = model.named_steps["preprocessor"]
    regressor = model.named_steps["regressor"]
    transformed = transformer.transform(validation.loc[:, list(feature_names)])
    if transformed.shape != (len(validation), len(feature_names)):
        raise ValueError("Transformed prediction matrix has unexpected dimensions.")
    explainer = shap.TreeExplainer(
        regressor,
        feature_perturbation="tree_path_dependent",
        model_output="raw",
    )
    explanation = explainer(transformed, check_additivity=False)
    values = np.asarray(explanation.values, dtype="float64")
    if values.shape != (len(validation), len(feature_names)):
        raise ValueError(
            f"Unexpected SHAP value shape {values.shape}; expected "
            f"{(len(validation), len(feature_names))}."
        )
    base_values = np.asarray(explanation.base_values, dtype="float64")
    if base_values.ndim == 0:
        base_values = np.full(len(validation), float(base_values))
    base_values = base_values.reshape(-1)
    if len(base_values) != len(validation):
        raise ValueError("SHAP base values do not align with validation rows.")
    model_predictions = np.asarray(
        model.predict(validation.loc[:, list(feature_names)]),
        dtype="float64",
    )
    reconstructed = base_values + values.sum(axis=1)
    absolute_errors = np.abs(reconstructed - model_predictions)
    reconstruction = {
        "rows": int(len(validation)),
        "feature_count": int(len(feature_names)),
        "max_absolute_error": float(absolute_errors.max(initial=0.0)),
        "mean_absolute_error": float(absolute_errors.mean()),
        "atol": SHAP_RECONSTRUCTION_ATOL,
        "passed": bool(
            np.allclose(
                reconstructed,
                model_predictions,
                rtol=1e-6,
                atol=SHAP_RECONSTRUCTION_ATOL,
            )
        ),
    }
    if not reconstruction["passed"]:
        raise ValueError(
            "TreeSHAP values do not reconstruct predictions within numerical "
            f"tolerance: {reconstruction}"
        )
    value_matrix = validation.loc[:, list(feature_names)].to_numpy(
        dtype="float64",
        na_value=np.nan,
    )
    aligned = shap.Explanation(
        values=values,
        base_values=base_values,
        data=value_matrix,
        feature_names=list(feature_names),
    )
    return aligned, reconstruction


def _feature_importance(
    explanation: shap.Explanation,
) -> pd.DataFrame:
    values = np.asarray(explanation.values, dtype="float64")
    mean_shap = values.mean(axis=0)
    mean_absolute_shap = np.abs(values).mean(axis=0)
    table = pd.DataFrame(
        {
            "feature": FEATURE_NAMES,
            "mean_abs_shap": mean_absolute_shap,
            "mean_shap": mean_shap,
            "shap_standard_deviation": values.std(axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False, kind="stable")
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    return table.reset_index(drop=True)


def _feature_groups(
    explanation: shap.Explanation,
    severe_mask: np.ndarray,
) -> pd.DataFrame:
    values = np.asarray(explanation.values, dtype="float64")
    records: list[dict[str, object]] = []
    for cohort, row_mask in (
        ("all_2024_targets", np.ones(len(values), dtype=bool)),
        ("2024_severe_targets", severe_mask),
    ):
        cohort_values = values[row_mask]
        total_abs_shap = float(np.abs(cohort_values).sum(axis=1).mean())
        for group_name, features in FEATURE_GROUPS.items():
            positions = [FEATURE_NAMES.index(feature) for feature in features]
            group_values = cohort_values[:, positions]
            mean_abs_sum = (
                float(np.abs(group_values).sum(axis=1).mean())
                if len(group_values)
                else 0.0
            )
            records.append(
                {
                    "cohort": cohort,
                    "feature_group": group_name,
                    "feature_count": len(features),
                    "rows": int(row_mask.sum()),
                    "mean_absolute_shap_sum": mean_abs_sum,
                    "share_of_total_mean_absolute_shap_percent": (
                        float(mean_abs_sum / total_abs_shap * 100)
                        if total_abs_shap > 0
                        else None
                    ),
                    "mean_signed_shap_sum": (
                        float(group_values.sum(axis=1).mean())
                        if len(group_values)
                        else None
                    ),
                }
            )
    return pd.DataFrame(records)


def _feature_effect_summaries(
    explanation: shap.Explanation,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    feature_values = np.asarray(explanation.data, dtype="float64")
    shap_values = np.asarray(explanation.values, dtype="float64")
    records: list[dict[str, object]] = []
    directional: list[dict[str, object]] = []
    for position, feature in enumerate(FEATURE_NAMES):
        values = feature_values[:, position]
        effects = shap_values[:, position]
        valid = np.isfinite(values) & np.isfinite(effects)
        feature_data = values[valid]
        feature_effect = effects[valid]
        if len(feature_data):
            correlation = (
                float(np.corrcoef(feature_data, feature_effect)[0, 1])
                if np.std(feature_data) > 0 and np.std(feature_effect) > 0
                else None
            )
            records.append(
                {
                    "feature": feature,
                    "observations": int(len(feature_data)),
                    "missing_percent": float((~np.isfinite(values)).mean() * 100),
                    "feature_mean": float(np.mean(feature_data)),
                    "feature_median": float(np.median(feature_data)),
                    "feature_standard_deviation": float(np.std(feature_data)),
                    "feature_minimum": float(np.min(feature_data)),
                    "feature_maximum": float(np.max(feature_data)),
                    "mean_shap": float(np.mean(feature_effect)),
                    "mean_abs_shap": float(np.mean(np.abs(feature_effect))),
                    "shap_standard_deviation": float(np.std(feature_effect)),
                    "positive_shap_percent": float((feature_effect > 0).mean() * 100),
                    "negative_shap_percent": float((feature_effect < 0).mean() * 100),
                    "feature_shap_pearson_correlation": correlation,
                    "directional_correlation_note": (
                        "Descriptive association; not a causal effect."
                    ),
                }
            )
            unique_values = np.unique(feature_data)
            bins = (
                np.zeros(len(feature_data), dtype="int64")
                if len(unique_values) == 1
                else pd.qcut(
                    feature_data,
                    q=min(4, len(unique_values)),
                    labels=False,
                    duplicates="drop",
                )
            )
            bins = np.asarray(bins, dtype="int64")
            for bin_index in sorted(np.unique(bins)):
                selected = bins == bin_index
                directional.append(
                    {
                        "feature": feature,
                        "value_quantile_group": f"Q{int(bin_index) + 1}",
                        "observations": int(selected.sum()),
                        "feature_value_minimum": float(feature_data[selected].min()),
                        "feature_value_maximum": float(feature_data[selected].max()),
                        "feature_value_mean": float(feature_data[selected].mean()),
                        "mean_shap": float(feature_effect[selected].mean()),
                        "median_shap": float(np.median(feature_effect[selected])),
                        "mean_abs_shap": float(
                            np.abs(feature_effect[selected]).mean()
                        ),
                    }
                )
        else:
            records.append(
                {
                    "feature": feature,
                    "observations": 0,
                    "missing_percent": 100.0,
                    "feature_mean": None,
                    "feature_median": None,
                    "feature_standard_deviation": None,
                    "feature_minimum": None,
                    "feature_maximum": None,
                    "mean_shap": float(np.mean(effects)),
                    "mean_abs_shap": float(np.mean(np.abs(effects))),
                    "shap_standard_deviation": float(np.std(effects)),
                    "positive_shap_percent": float((effects > 0).mean() * 100),
                    "negative_shap_percent": float((effects < 0).mean() * 100),
                    "feature_shap_pearson_correlation": None,
                    "directional_correlation_note": (
                        "All feature values are missing in this evaluation cohort."
                    ),
                }
            )
    return pd.DataFrame(records), pd.DataFrame(directional)


def _correlated_features(
    features: pd.DataFrame,
) -> pd.DataFrame:
    corr = features.loc[:, list(FEATURE_NAMES)].corr(min_periods=3)
    rows: list[dict[str, object]] = []
    for i, left in enumerate(FEATURE_NAMES):
        for right in FEATURE_NAMES[i + 1 :]:
            value = corr.loc[left, right]
            if pd.notna(value) and abs(float(value)) >= CORRELATION_THRESHOLD:
                rows.append(
                    {
                        "feature_a": left,
                        "feature_b": right,
                        "pearson_correlation": float(value),
                        "absolute_correlation": abs(float(value)),
                        "threshold": CORRELATION_THRESHOLD,
                    }
                )
    return pd.DataFrame(rows).sort_values(
        "absolute_correlation",
        ascending=False,
        kind="stable",
    ).reset_index(drop=True)


def _severe_comparison(
    validation: pd.DataFrame,
    explanation: shap.Explanation,
    importance: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    actual = validation[TARGET_COLUMN].to_numpy(dtype="float64")
    predicted = validation[PREDICTION_COLUMN].to_numpy(dtype="float64")
    categories = pd.Series(actual).map(classify_aqi).to_numpy()
    severe_positions = np.flatnonzero(categories == "Severe")
    if not len(severe_positions):
        raise ValueError("No Severe target cases are available for comparison.")
    errors = predicted[severe_positions] - actual[severe_positions]
    accurate_position = severe_positions[
        np.lexsort((severe_positions, np.abs(errors)))[0]
    ]
    underestimated = severe_positions[
        errors <= -SEVERE_UNDERPREDICTION_THRESHOLD
    ]
    if len(underestimated):
        under_error = predicted[underestimated] - actual[underestimated]
        under_position = underestimated[
            np.lexsort((underestimated, under_error))[0]
        ]
        under_selection = (
            f"Most negative prediction error among Severe cases with "
            f"prediction error <= -{SEVERE_UNDERPREDICTION_THRESHOLD:g} AQI."
        )
    else:
        under_position = severe_positions[
            np.argmin(predicted[severe_positions] - actual[severe_positions])
        ]
        under_selection = (
            "No case met the substantial-underprediction threshold; selected "
            "the Severe case with the most negative prediction error."
        )
    cases = (
        ("relatively_accurate_severe", int(accurate_position)),
        ("substantially_underestimated_severe", int(under_position)),
    )
    shap_values = np.asarray(explanation.values, dtype="float64")
    feature_data = np.asarray(explanation.data, dtype="float64")
    base_values = np.asarray(explanation.base_values, dtype="float64").reshape(-1)
    local_rows: list[dict[str, object]] = []
    case_summaries: dict[str, object] = {}
    for label, position in cases:
        feature_order = np.argsort(-np.abs(shap_values[position]), kind="stable")
        row = validation.iloc[position]
        for rank, feature_position in enumerate(feature_order, start=1):
            local_rows.append(
                {
                    "case": label,
                    "rank_by_absolute_shap": rank,
                    "station_id": str(row["station_id"]),
                    "origin_date": row[DATE_COLUMN].isoformat(),
                    "target_date": row["target_date"].isoformat(),
                    "actual_aqi": float(actual[position]),
                    "predicted_aqi": float(predicted[position]),
                    "prediction_error_predicted_minus_actual": float(
                        predicted[position] - actual[position]
                    ),
                    "base_value": float(base_values[position]),
                    "feature": FEATURE_NAMES[feature_position],
                    "feature_value": (
                        float(feature_data[position, feature_position])
                        if np.isfinite(feature_data[position, feature_position])
                        else None
                    ),
                    "shap_value": float(shap_values[position, feature_position]),
                    "contribution_direction": (
                        "raises prediction"
                        if shap_values[position, feature_position] > 0
                        else "lowers prediction"
                    ),
                }
            )
        negative_order = [
            int(index)
            for index in feature_order
            if shap_values[position, index] < 0
        ]
        case_summaries[label] = {
            "station_id": str(row["station_id"]),
            "origin_date": row[DATE_COLUMN].isoformat(),
            "target_date": row["target_date"].isoformat(),
            "actual_aqi": float(actual[position]),
            "predicted_aqi": float(predicted[position]),
            "prediction_error_predicted_minus_actual": float(
                predicted[position] - actual[position]
            ),
            "base_value": float(base_values[position]),
            "shap_sum": float(shap_values[position].sum()),
            "top_negative_prediction_contributors": [
                {
                    "feature": FEATURE_NAMES[index],
                    "feature_value": (
                        float(feature_data[position, index])
                        if np.isfinite(feature_data[position, index])
                        else None
                    ),
                    "shap_value": float(shap_values[position, index]),
                }
                for index in negative_order[:10]
            ],
            "top_positive_prediction_contributors": [
                {
                    "feature": FEATURE_NAMES[index],
                    "feature_value": (
                        float(feature_data[position, index])
                        if np.isfinite(feature_data[position, index])
                        else None
                    ),
                    "shap_value": float(shap_values[position, index]),
                }
                for index in feature_order
                if shap_values[position, index] > 0
            ][:10],
            "interpretation_limit": (
                "SHAP decomposes this model prediction relative to its expected "
                "value; it does not explain the actual pollution outcome or establish "
                "causation."
            ),
        }
    comparison = {
        "severe_observation_count": int(len(severe_positions)),
        "severe_underprediction_threshold_aqi": SEVERE_UNDERPREDICTION_THRESHOLD,
        "relatively_accurate_selection": (
            "Severe target observation with minimum absolute prediction error; "
            "ties resolved by station/date row order."
        ),
        "substantial_underprediction_selection": under_selection,
        "cases": case_summaries,
    }
    return pd.DataFrame(local_rows), comparison


def _write_plots(
    explanation: shap.Explanation,
    importance: pd.DataFrame,
    severe_local_rows: pd.DataFrame,
    output_directory: Path,
) -> list[str]:
    plots_directory = output_directory / "plots"
    plots_directory.mkdir(parents=True, exist_ok=True)
    shap.plots.beeswarm(
        explanation,
        max_display=len(FEATURE_NAMES),
        show=False,
    )
    plt.gcf().set_size_inches(12, 14)
    plt.tight_layout()
    beeswarm_path = plots_directory / "shap_summary_beeswarm.png"
    plt.savefig(beeswarm_path, dpi=160, bbox_inches="tight")
    plt.close()

    shap.plots.bar(
        explanation,
        max_display=len(FEATURE_NAMES),
        show=False,
    )
    plt.gcf().set_size_inches(10, 14)
    plt.tight_layout()
    bar_path = plots_directory / "shap_global_bar.png"
    plt.savefig(bar_path, dpi=160, bbox_inches="tight")
    plt.close()

    paths = [str(beeswarm_path), str(bar_path)]
    for rank, feature in enumerate(
        importance["feature"].head(DEPENDENCE_PLOT_COUNT),
        start=1,
    ):
        shap.plots.scatter(
            explanation[:, feature],
            color=explanation,
            show=False,
        )
        plt.gcf().set_size_inches(9, 6)
        plt.tight_layout()
        path = plots_directory / f"dependence_{rank:02d}_{feature}.png"
        plt.savefig(path, dpi=160, bbox_inches="tight")
        plt.close()
        paths.append(str(path))

    for case in ("relatively_accurate_severe", "substantially_underestimated_severe"):
        case_rows = severe_local_rows.loc[severe_local_rows["case"].eq(case)]
        if case_rows.empty:
            continue
        # Individual waterfall bars show signed contributions to this prediction.
        ordered = case_rows.sort_values("rank_by_absolute_shap").head(15)
        ordered = ordered.sort_values("shap_value")
        fig, axis = plt.subplots(figsize=(10, 7))
        colors = np.where(ordered["shap_value"] < 0, "#d9534f", "#4c78a8")
        axis.barh(ordered["feature"], ordered["shap_value"], color=colors)
        axis.axvline(0, color="black", linewidth=0.8)
        axis.set_xlabel("SHAP value (AQI points)")
        axis.set_title(f"Local SHAP contributions: {case.replace('_', ' ')}")
        fig.tight_layout()
        path = plots_directory / f"local_{case}.png"
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        paths.append(str(path))
    return paths


def _json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if value is pd.NA or value is pd.NaT:
        return None
    return value


def _write_report(report: dict[str, object], path: Path) -> None:
    with path.open("w", encoding="utf-8") as stream:
        json.dump(_json_safe(report), stream, indent=2, allow_nan=False)
        stream.write("\n")


def _write_outputs(
    *,
    output_directory: Path,
    explanation: shap.Explanation,
    validation: pd.DataFrame,
    importance: pd.DataFrame,
    group_summary: pd.DataFrame,
    feature_effects: pd.DataFrame,
    directional_effects: pd.DataFrame,
    correlated_features: pd.DataFrame,
    local_shap: pd.DataFrame,
    severe_report: dict[str, object],
    report: dict[str, object],
) -> None:
    output_directory = Path(output_directory)
    if output_directory.exists():
        raise FileExistsError(f"Refusing to overwrite SHAP output directory: {output_directory}")
    output_directory.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{output_directory.name}.",
            dir=output_directory.parent,
        )
    )
    try:
        value_matrix = np.asarray(explanation.values, dtype="float64")
        base_values = np.asarray(explanation.base_values, dtype="float64").reshape(-1)
        shap_frame = validation.loc[
            :,
            [
                "station_id",
                DATE_COLUMN,
                "target_date",
                TARGET_COLUMN,
                PREDICTION_COLUMN,
                CURRENT_AQI_COLUMN,
            ],
        ].copy()
        shap_frame["expected_value"] = base_values
        shap_frame["prediction_error_predicted_minus_actual"] = (
            shap_frame[PREDICTION_COLUMN] - shap_frame[TARGET_COLUMN]
        )
        shap_frame["actual_category"] = shap_frame[TARGET_COLUMN].map(classify_aqi)
        for index, feature in enumerate(FEATURE_NAMES):
            shap_frame[f"shap_{feature}"] = value_matrix[:, index]
        shap_frame.to_csv(
            staging / "shap_values_2024.csv",
            index=False,
            float_format="%.10g",
        )
        feature_value_frame = validation.loc[
            :,
            ["station_id", DATE_COLUMN, *FEATURE_NAMES],
        ].copy()
        feature_value_frame.to_csv(
            staging / "feature_values_2024.csv",
            index=False,
            float_format="%.10g",
        )
        importance.to_csv(staging / "global_shap_importance.csv", index=False)
        group_summary.to_csv(staging / "feature_group_summary.csv", index=False)
        feature_effects.to_csv(staging / "feature_effect_distributions.csv", index=False)
        directional_effects.to_csv(
            staging / "feature_directional_quantiles.csv",
            index=False,
        )
        correlated_features.to_csv(
            staging / "correlated_predictor_pairs.csv",
            index=False,
        )
        local_shap.to_csv(staging / "severe_event_local_shap.csv", index=False)
        with (staging / "severe_event_comparison.json").open(
            "w",
            encoding="utf-8",
        ) as stream:
            json.dump(_json_safe(severe_report), stream, indent=2, allow_nan=False)
            stream.write("\n")
        report["outputs"] = {
            "directory": str(output_directory),
            "shap_values": str(output_directory / "shap_values_2024.csv"),
            "feature_values": str(output_directory / "feature_values_2024.csv"),
            "global_importance": str(output_directory / "global_shap_importance.csv"),
            "feature_groups": str(output_directory / "feature_group_summary.csv"),
            "feature_effect_distributions": str(
                output_directory / "feature_effect_distributions.csv"
            ),
            "directional_quantiles": str(
                output_directory / "feature_directional_quantiles.csv"
            ),
            "correlated_pairs": str(
                output_directory / "correlated_predictor_pairs.csv"
            ),
            "severe_event_comparison": str(
                output_directory / "severe_event_comparison.json"
            ),
            "severe_event_local_shap": str(
                output_directory / "severe_event_local_shap.csv"
            ),
        }
        plot_paths = _write_plots(
            explanation,
            importance,
            local_shap,
            staging,
        )
        report["outputs"]["plots"] = [
            str(output_directory / Path(path).relative_to(staging))
            for path in plot_paths
        ]
        _write_report(report, staging / "methodology_and_findings.json")
        os.replace(staging, output_directory)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def run_shap_interpretability(
    *,
    dataset_path: Path = DEFAULT_EXPERIMENTAL_DATASET,
    tuning_report_path: Path = DEFAULT_TUNING_REPORT,
    predictions_path: Path = DEFAULT_PREDICTIONS,
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
) -> dict[str, object]:
    """Reconstruct the frozen selected model, verify it, and explain 2024 predictions."""
    _validate_features()
    report_source = _read_json(Path(tuning_report_path))
    selected_parameters, boosting_rounds, candidate_id = _selected_configuration(
        report_source
    )
    if boosting_rounds != 336:
        raise ValueError(f"Expected selected 336 boosting rounds; found {boosting_rounds}.")
    expected_features = report_source.get("feature_set", {}).get(
        "ordered_features"
    )
    if expected_features != list(FEATURE_NAMES):
        raise ValueError("Tuning report feature order differs from this SHAP module.")
    if report_source.get("training_data_period") != (
        "2018-01-01 through 2023-12-31"
    ):
        raise ValueError("Tuned model training period differs from 2018–2023.")
    if report_source.get("2025_or_2026_loaded") is not False:
        raise ValueError("Tuning report does not verify the 2025/2026 data restriction.")

    dataset = _load_date_range(
        Path(dataset_path),
        start="2018-01-01",
        end_exclusive="2025-01-01",
    )
    if dataset[DATE_COLUMN].dt.year.max() > 2024:
        raise ValueError("SHAP analysis must not load origin rows after 2024.")
    train = dataset.loc[dataset[DATE_COLUMN].dt.year.between(2018, 2023)].copy()
    validation = dataset.loc[dataset[DATE_COLUMN].dt.year.eq(2024)].copy()
    if train.empty or validation.empty:
        raise ValueError("2018–2023 training and 2024 validation data are required.")
    target = train[TARGET_COLUMN].to_numpy(dtype="float64", na_value=np.nan)
    train = train.loc[np.isfinite(target)].copy()
    validation_target = validation[TARGET_COLUMN].to_numpy(
        dtype="float64",
        na_value=np.nan,
    )
    validation = validation.loc[np.isfinite(validation_target)].copy()
    saved_predictions = _load_saved_predictions(Path(predictions_path))
    validation = _align_saved_predictions(validation, saved_predictions)
    model, model_parameters, training_rows = _fit_reconstructed_model(
        train,
        selected_parameters,
        boosting_rounds,
    )
    recreated = model.predict(validation.loc[:, list(FEATURE_NAMES)])
    saved = validation[PREDICTION_COLUMN].to_numpy(dtype="float64")
    model_prediction_error = np.abs(recreated - saved)
    prediction_reproduction = {
        "saved_prediction_rows": int(len(saved)),
        "max_absolute_difference": float(model_prediction_error.max(initial=0.0)),
        "mean_absolute_difference": float(model_prediction_error.mean()),
        "absolute_tolerance": PREDICTION_REPRODUCTION_ATOL,
        "passed": bool(
            np.allclose(
                recreated,
                saved,
                rtol=PREDICTION_REPRODUCTION_RTOL,
                atol=PREDICTION_REPRODUCTION_ATOL,
            )
        ),
    }
    if not prediction_reproduction["passed"]:
        raise ValueError(
            "Reconstructed model does not reproduce the existing 2024 predictions: "
            f"{prediction_reproduction}"
        )

    explanation, shap_reconstruction = _tree_shap_values(model, validation)
    importance = _feature_importance(explanation)
    actual_categories = validation[TARGET_COLUMN].map(classify_aqi)
    severe_mask = actual_categories.eq("Severe").to_numpy()
    group_summary = _feature_groups(explanation, severe_mask)
    feature_effects, directional_effects = _feature_effect_summaries(explanation)
    correlated_features = _correlated_features(
        validation.loc[:, list(FEATURE_NAMES)]
    )
    local_shap, severe_report = _severe_comparison(
        validation,
        explanation,
        importance,
    )
    base_values = np.asarray(explanation.base_values, dtype="float64").reshape(-1)
    shap_matrix = np.asarray(explanation.values, dtype="float64")
    reconstructed_predictions = base_values + shap_matrix.sum(axis=1)
    report: dict[str, object] = {
        "title": "TreeSHAP interpretation of tuned XGBoost AQI forecasts",
        "methodology": {
            "model": (
                "Selected tuned XGBoost candidate reconstructed from its frozen "
                "configuration because the repository contains no serialized fitted booster."
            ),
            "candidate_id": candidate_id,
            "training_origin_period": "2018-01-01 through 2023-12-31",
            "training_valid_target_rows": training_rows,
            "validation_period": "2024 origin dates",
            "validation_target_rows": int(len(validation)),
            "2024_origin_rows_without_valid_targets_excluded": int(
                (dataset[DATE_COLUMN].dt.year.eq(2024)).sum() - len(validation)
            ),
            "2025_or_2026_origin_rows_loaded": False,
            "feature_count": len(FEATURE_NAMES),
            "ordered_feature_names": list(FEATURE_NAMES),
            "target": TARGET_COLUMN,
            "target_and_target_derived_predictors_excluded": True,
            "model_parameters": model_parameters,
            "preprocessing": (
                "Existing XGBoost pipeline's numeric ColumnTransformer passthrough; "
                "no imputation, scaling, or categorical transformation. Native XGBoost "
                "missing-value handling is preserved."
            ),
            "reconstructed_model_prediction_match": prediction_reproduction,
            "tree_shap": {
                "explainer": "shap.TreeExplainer over the fitted XGBoost regressor.",
                "feature_perturbation": "tree_path_dependent",
                "model_output": "raw",
                "random_seed": RANDOM_SEED,
                "sampling": "No sampling; all valid 2024 targets are explained.",
                "additivity_check": shap_reconstruction,
                "identity": (
                    "expected_value + sum(feature SHAP values) = XGBoost raw prediction."
                ),
            },
            "versions": {
                "shap": shap.__version__,
                "xgboost": xgboost.__version__,
                "scikit_learn": sklearn.__version__,
            },
            "severe_case_selection": {
                "category_rule": "CPCB Severe: AQI >400 and <=500.",
                "underprediction_threshold": (
                    f"predicted AQI - actual AQI <= "
                    f"-{SEVERE_UNDERPREDICTION_THRESHOLD:g}."
                ),
                "details": severe_report,
            },
            "feature_group_definitions": {
                name: list(features) for name, features in FEATURE_GROUPS.items()
            },
            "correlated_predictors": {
                "threshold_absolute_pearson": CORRELATION_THRESHOLD,
                "pairs_meeting_threshold": int(len(correlated_features)),
                "interpretation": (
                    "With correlated predictors, SHAP attribution may be shared or "
                    "redistributed among features; feature importance is not causal."
                ),
            },
            "limitations": [
                "The repository contains no serialized fitted tuned-XGBoost booster; "
                "the module reconstructs it from the exact frozen configuration and "
                "2018–2023 training data, then requires a close match to the saved 2024 predictions.",
                "The existing 2024 predictions were previously examined in project evaluation; "
                "2024 is not a pristine holdout.",
                "2024-12-31 origin rows use their exact D+1 target dated 2025-01-01, "
                "following the project's existing 2024 partition convention; no 2025-origin "
                "features or rows are loaded.",
                "Tree-path-dependent SHAP is model- and background-path-dependent and "
                "is not a causal explanation.",
                "CPCB Severe AQI is capped at 500, so concentration severity beyond that "
                "cap is not represented by the numeric target.",
            ],
        },
        "findings": {
            "global_top_features": importance.head(10).to_dict(orient="records"),
            "feature_group_summary": group_summary.to_dict(orient="records"),
            "severe_event_comparison": severe_report,
            "mean_prediction": float(np.mean(reconstructed_predictions)),
            "mean_expected_value": float(np.mean(base_values)),
            "mean_absolute_prediction_error": float(
                np.mean(
                    np.abs(
                        validation[PREDICTION_COLUMN].to_numpy(dtype="float64")
                        - validation[TARGET_COLUMN].to_numpy(dtype="float64")
                    )
                )
            ),
        },
    }
    _write_outputs(
        output_directory=Path(output_directory),
        explanation=explanation,
        validation=validation,
        importance=importance,
        group_summary=group_summary,
        feature_effects=feature_effects,
        directional_effects=directional_effects,
        correlated_features=correlated_features,
        local_shap=local_shap,
        severe_report=severe_report,
        report=report,
    )
    LOGGER.info(
        "Saved 2024 TreeSHAP explanations for %d predictions to %s.",
        len(validation),
        output_directory,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_EXPERIMENTAL_DATASET,
    )
    parser.add_argument(
        "--tuning-report",
        type=Path,
        default=DEFAULT_TUNING_REPORT,
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=DEFAULT_PREDICTIONS,
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run_shap_interpretability(
        dataset_path=args.dataset,
        tuning_report_path=args.tuning_report,
        predictions_path=args.predictions,
        output_directory=args.output_directory,
    )


if __name__ == "__main__":
    main()
