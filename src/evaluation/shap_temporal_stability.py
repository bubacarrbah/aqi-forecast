"""Compare frozen-model TreeSHAP attributions across chronological years."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost

from src.evaluation.error_analysis import classify_aqi
from src.evaluation.shap_interpretability import (
    FEATURE_GROUPS,
    FEATURE_NAMES,
    SHAP_RECONSTRUCTION_ATOL,
    _align_saved_predictions,
    _fit_reconstructed_model,
    _read_json,
    _tree_shap_values,
)
from src.evaluation.tune_xgboost import (
    ACTUAL_COLUMN,
    CURRENT_AQI_COLUMN,
    DATE_COLUMN,
    KEY_COLUMNS,
    PREDICTOR_COLUMNS,
    PREDICTION_COLUMN,
    TARGET_COLUMN,
    DEFAULT_RESULTS as DEFAULT_TUNING_REPORT,
    _load_date_range,
)
from src.evaluation.two_stage_aqi_forecasting import _selected_configuration
from src.features.experimental_features import (
    DEFAULT_OUTPUT as DEFAULT_EXPERIMENTAL_DATASET,
)


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "reports"
    / "interpretability"
    / "shap"
    / "temporal_stability"
)
DEFAULT_2024_PREDICTIONS = (
    PROJECT_ROOT / "data" / "processed" / "tuned_xgboost_2024_predictions.parquet"
)
EVALUATION_YEARS = (2021, 2022, 2023, 2024)
MATERIAL_IMPORTANCE_RATIO = 2.0
KEY_FEATURES = ("pm25_mean_origin_day", "aqi_current_day", "day_of_year")


def _validate_frozen_configuration(
    tuning_report: dict[str, Any],
) -> tuple[dict[str, object], int, str]:
    if tuple(PREDICTOR_COLUMNS) != FEATURE_NAMES or len(FEATURE_NAMES) != 41:
        raise ValueError("Temporal SHAP requires the exact ordered 41 predictors.")
    parameters, rounds, candidate_id = _selected_configuration(tuning_report)
    if candidate_id != "candidate_03" or rounds != 336:
        raise ValueError(
            "Temporal SHAP requires frozen Candidate 03 with exactly 336 rounds."
        )
    if tuning_report.get("feature_set", {}).get("ordered_features") != list(
        FEATURE_NAMES
    ):
        raise ValueError("Frozen tuning report feature order does not match.")
    return parameters, rounds, candidate_id


def _period_rows(
    dataset: pd.DataFrame,
    validation_year: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    if validation_year not in EVALUATION_YEARS:
        raise ValueError(f"Unsupported validation year: {validation_year}")
    validation_start = pd.Timestamp(
        f"{validation_year}-01-01",
        tz=dataset[DATE_COLUMN].dt.tz,
    )
    validation_end = pd.Timestamp(
        "2024-12-31" if validation_year == 2024 else f"{validation_year + 1}-01-01",
        tz=dataset[DATE_COLUMN].dt.tz,
    )
    training_start = pd.Timestamp("2018-01-01", tz=dataset[DATE_COLUMN].dt.tz)
    # The 2021–2023 cutoffs implement the project's one-day target-date purge.
    # The 2024 fit uses the existing full 2018–2023 final-training partition.
    training_end = (
        pd.Timestamp(f"{validation_year - 1}-12-30", tz=dataset[DATE_COLUMN].dt.tz)
        if validation_year < 2024
        else pd.Timestamp("2023-12-31", tz=dataset[DATE_COLUMN].dt.tz)
    )
    train_mask = dataset[DATE_COLUMN].between(
        training_start,
        training_end,
        inclusive="both",
    )
    validation_mask = dataset[DATE_COLUMN].between(
        validation_start,
        validation_end,
        inclusive="left",
    )
    training = dataset.loc[train_mask].copy()
    validation = dataset.loc[validation_mask].copy()
    train_target = training[TARGET_COLUMN].to_numpy(dtype="float64", na_value=np.nan)
    valid_target = validation[TARGET_COLUMN].to_numpy(
        dtype="float64",
        na_value=np.nan,
    )
    training = training.loc[np.isfinite(train_target)].reset_index(drop=True)
    validation = validation.loc[np.isfinite(valid_target)].reset_index(drop=True)
    if training.empty or validation.empty:
        raise ValueError(f"{validation_year} has an empty train or validation cohort.")
    train_target_dates = training[DATE_COLUMN] + pd.Timedelta(days=1)
    validation_target_dates = validation[DATE_COLUMN] + pd.Timedelta(days=1)
    if train_target_dates.max() >= validation_target_dates.min():
        raise ValueError(
            f"{validation_year} training target dates overlap its validation period."
        )
    train_keys = pd.MultiIndex.from_frame(training[list(KEY_COLUMNS)])
    validation_keys = pd.MultiIndex.from_frame(validation[list(KEY_COLUMNS)])
    if len(train_keys.intersection(validation_keys)):
        raise ValueError(f"{validation_year} reuses station/date observations.")
    return training, validation, {
        "training_origin_start": training[DATE_COLUMN].min().date().isoformat(),
        "training_origin_end": training[DATE_COLUMN].max().date().isoformat(),
        "training_target_end": train_target_dates.max().date().isoformat(),
        "validation_origin_start": validation[DATE_COLUMN].min().date().isoformat(),
        "validation_origin_end": validation[DATE_COLUMN].max().date().isoformat(),
        "validation_target_start": validation_target_dates.min().date().isoformat(),
        "validation_target_end": validation_target_dates.max().date().isoformat(),
    }


def _importance_by_cohort(
    year: int,
    explanation: shap.Explanation,
    severe_mask: np.ndarray,
) -> pd.DataFrame:
    shap_values = np.asarray(explanation.values, dtype="float64")
    rows: list[dict[str, object]] = []
    cohorts = (
        ("all", np.ones(len(shap_values), dtype=bool)),
        ("severe", severe_mask),
        ("non_severe", ~severe_mask),
    )
    for cohort, mask in cohorts:
        cohort_values = shap_values[mask]
        if len(cohort_values):
            mean_abs = np.abs(cohort_values).mean(axis=0)
            mean_signed = cohort_values.mean(axis=0)
            total = float(mean_abs.sum())
            ranks = pd.Series(mean_abs).rank(
                method="min",
                ascending=False,
            ).to_numpy(dtype="int64")
        else:
            mean_abs = np.full(len(FEATURE_NAMES), np.nan)
            mean_signed = np.full(len(FEATURE_NAMES), np.nan)
            total = np.nan
            ranks = np.full(len(FEATURE_NAMES), -1, dtype="int64")
        for index, feature in enumerate(FEATURE_NAMES):
            rows.append(
                {
                    "year": year,
                    "cohort": cohort,
                    "feature": feature,
                    "mean_abs_shap": float(mean_abs[index]),
                    "mean_signed_shap": float(mean_signed[index]),
                    "rank": (
                        int(ranks[index]) if ranks[index] >= 0 else None
                    ),
                    "share_of_total_mean_abs_shap_percent": (
                        float(mean_abs[index] / total * 100)
                        if np.isfinite(total) and total > 0
                        else None
                    ),
                    "observations": int(mask.sum()),
                }
            )
    return pd.DataFrame(rows)


def _group_shares(
    year: int,
    explanation: shap.Explanation,
    severe_mask: np.ndarray,
) -> pd.DataFrame:
    values = np.asarray(explanation.values, dtype="float64")
    rows: list[dict[str, object]] = []
    for cohort, mask in (
        ("all", np.ones(len(values), dtype=bool)),
        ("severe", severe_mask),
        ("non_severe", ~severe_mask),
    ):
        cohort_values = values[mask]
        if not len(cohort_values):
            for group in FEATURE_GROUPS:
                rows.append(
                    {
                        "year": year,
                        "cohort": cohort,
                        "feature_group": group,
                        "feature_count": len(FEATURE_GROUPS[group]),
                        "observations": 0,
                        "mean_absolute_shap_sum": None,
                        "share_of_total_mean_absolute_shap_percent": None,
                        "mean_signed_shap_sum": None,
                    }
                )
            continue
        total_abs = float(np.abs(cohort_values).sum(axis=1).mean())
        for group, features in FEATURE_GROUPS.items():
            positions = [FEATURE_NAMES.index(feature) for feature in features]
            grouped = cohort_values[:, positions]
            mean_abs_sum = float(np.abs(grouped).sum(axis=1).mean())
            rows.append(
                {
                    "year": year,
                    "cohort": cohort,
                    "feature_group": group,
                    "feature_count": len(features),
                    "observations": len(cohort_values),
                    "mean_absolute_shap_sum": mean_abs_sum,
                    "share_of_total_mean_absolute_shap_percent": (
                        mean_abs_sum / total_abs * 100 if total_abs else None
                    ),
                    "mean_signed_shap_sum": float(grouped.sum(axis=1).mean()),
                }
            )
    return pd.DataFrame(rows)


def _rank_comparisons(importance: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    correlations: list[dict[str, object]] = []
    overlaps: list[dict[str, object]] = []
    years = list(EVALUATION_YEARS)
    for cohort_name in ("all", "severe", "non_severe"):
        cohort_data = importance.loc[importance["cohort"].eq(cohort_name)]
        rank_matrix = cohort_data.pivot(
            index="feature",
            columns="year",
            values="rank",
        ).reindex(index=FEATURE_NAMES, columns=years)
        for left_index, left_year in enumerate(years):
            for right_year in years[left_index + 1 :]:
                left_ranks = rank_matrix[left_year]
                right_ranks = rank_matrix[right_year]
                valid = (
                    left_ranks.notna()
                    & right_ranks.notna()
                    & left_ranks.gt(0)
                    & right_ranks.gt(0)
                )
                correlation = (
                    float(
                        left_ranks[valid].corr(
                            right_ranks[valid],
                            method="spearman",
                        )
                    )
                    if valid.sum() > 1
                    else None
                )
                correlations.append(
                    {
                        "cohort": cohort_name,
                        "year_a": left_year,
                        "year_b": right_year,
                        "spearman_rank_correlation": correlation,
                        "features_compared": int(valid.sum()),
                    }
                )
                for top_n in (5, 10):
                    left_top = set(
                        cohort_data.loc[
                            cohort_data["year"].eq(left_year)
                            & cohort_data["rank"].gt(0)
                        ]
                        .nsmallest(top_n, "rank")["feature"]
                    )
                    right_top = set(
                        cohort_data.loc[
                            cohort_data["year"].eq(right_year)
                            & cohort_data["rank"].gt(0)
                        ]
                        .nsmallest(top_n, "rank")["feature"]
                    )
                    overlap = left_top & right_top
                    union = left_top | right_top
                    overlaps.append(
                        {
                            "cohort": cohort_name,
                            "year_a": left_year,
                            "year_b": right_year,
                            "top_n": top_n,
                            "overlap_count": len(overlap),
                            "overlap_features": ";".join(
                                feature
                                for feature in FEATURE_NAMES
                                if feature in overlap
                            ),
                            "jaccard_overlap": (
                                len(overlap) / len(union) if union else 0.0
                            ),
                        }
                    )
    return pd.DataFrame(correlations), pd.DataFrame(overlaps)


def _importance_stability(importance: pd.DataFrame) -> pd.DataFrame:
    overall = importance.loc[importance["cohort"].eq("all")]
    rows: list[dict[str, object]] = []
    for feature in FEATURE_NAMES:
        values = (
            overall.loc[overall["feature"].eq(feature)]
            .set_index("year")
            .reindex(EVALUATION_YEARS)
        )
        importances = values["mean_abs_shap"].to_numpy(dtype="float64")
        ranks = values["rank"].to_numpy(dtype="float64")
        positive = importances[np.isfinite(importances) & (importances > 0)]
        ratio = float(positive.max() / positive.min()) if len(positive) else None
        rows.append(
            {
                "feature": feature,
                **{
                    f"mean_abs_shap_{year}": (
                        float(importances[index])
                        if np.isfinite(importances[index])
                        else None
                    )
                    for index, year in enumerate(EVALUATION_YEARS)
                },
                **{
                    f"rank_{year}": (
                        int(ranks[index]) if np.isfinite(ranks[index]) else None
                    )
                    for index, year in enumerate(EVALUATION_YEARS)
                },
                "mean_rank": (
                    float(np.nanmean(ranks)) if np.isfinite(ranks).any() else None
                ),
                "rank_range": (
                    int(np.nanmax(ranks) - np.nanmin(ranks))
                    if np.isfinite(ranks).any()
                    else None
                ),
                "importance_max_to_min_ratio": ratio,
                "material_importance_change": bool(
                    ratio is not None and ratio >= MATERIAL_IMPORTANCE_RATIO
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["material_importance_change", "importance_max_to_min_ratio"],
        ascending=[False, False],
        na_position="last",
        kind="stable",
    ).reset_index(drop=True)


def _plot_outputs(
    importance: pd.DataFrame,
    group_shares: pd.DataFrame,
    output_directory: Path,
) -> list[str]:
    plot_directory = output_directory / "plots"
    plot_directory.mkdir(parents=True, exist_ok=True)
    overall = importance.loc[importance["cohort"].eq("all")]
    pivot = overall.pivot(
        index="feature",
        columns="year",
        values="mean_abs_shap",
    ).reindex(FEATURE_NAMES)
    normalized = pivot.div(pivot.sum(axis=0), axis=1) * 100
    fig, axis = plt.subplots(figsize=(9, 15))
    image = axis.imshow(normalized.to_numpy(), aspect="auto", cmap="magma")
    axis.set_xticks(np.arange(len(EVALUATION_YEARS)), EVALUATION_YEARS)
    axis.set_yticks(np.arange(len(FEATURE_NAMES)), FEATURE_NAMES, fontsize=7)
    axis.set_title("Normalized mean absolute SHAP by validation year")
    axis.set_xlabel("Validation year")
    fig.colorbar(image, ax=axis, label="% of summed feature mean(|SHAP|)")
    fig.tight_layout()
    heatmap = plot_directory / "feature_importance_heatmap.png"
    fig.savefig(heatmap, dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(10, 6))
    for feature in KEY_FEATURES:
        series = overall.loc[overall["feature"].eq(feature)].sort_values("year")
        axis.plot(
            series["year"],
            series["mean_abs_shap"],
            marker="o",
            label=feature,
        )
    axis.set_xticks(EVALUATION_YEARS)
    axis.set_ylabel("Mean absolute SHAP (AQI points)")
    axis.set_title("Temporal attribution for PM2.5, current AQI and day-of-year")
    axis.legend()
    axis.grid(alpha=0.25)
    fig.tight_layout()
    key_features_path = plot_directory / "key_feature_importance_by_year.png"
    fig.savefig(key_features_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    all_groups = group_shares.loc[group_shares["cohort"].eq("all")]
    group_pivot = all_groups.pivot(
        index="year",
        columns="feature_group",
        values="share_of_total_mean_absolute_shap_percent",
    ).reindex(EVALUATION_YEARS)
    axis = group_pivot.plot(kind="bar", figsize=(11, 6))
    axis.set_ylabel("Share of total mean absolute SHAP (%)")
    axis.set_title("Feature-group attribution share across validation years")
    axis.set_xlabel("Validation year")
    axis.legend(title="Feature group", bbox_to_anchor=(1.02, 1), loc="upper left")
    axis.figure.tight_layout()
    group_path = plot_directory / "feature_group_shares_by_year.png"
    axis.figure.savefig(group_path, dpi=160, bbox_inches="tight")
    plt.close(axis.figure)
    return [str(heatmap), str(key_features_path), str(group_path)]


def _json_safe(value: Any) -> Any:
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


def _load_2024_reference_predictions(path: Path) -> pd.DataFrame:
    """Read only 2024 predictions whose exact next-day target is also in 2024."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"2024 tuned predictions not found: {path}")
    predictions = pd.read_parquet(
        path,
        columns=[
            *KEY_COLUMNS,
            "target_date",
            ACTUAL_COLUMN,
            PREDICTION_COLUMN,
            CURRENT_AQI_COLUMN,
        ],
        filters=[
            (
                DATE_COLUMN,
                "<",
                pd.Timestamp("2024-12-31", tz="Asia/Kolkata"),
            )
        ],
        engine="pyarrow",
    )
    predictions["station_id"] = predictions["station_id"].astype("string")
    predictions[DATE_COLUMN] = pd.to_datetime(predictions[DATE_COLUMN], errors="raise")
    predictions["target_date"] = pd.to_datetime(
        predictions["target_date"],
        errors="raise",
    )
    return predictions.sort_values(list(KEY_COLUMNS), kind="stable").reset_index(
        drop=True
    )


def _write_outputs(
    output_directory: Path,
    *,
    importance: pd.DataFrame,
    rank_correlations: pd.DataFrame,
    top_overlaps: pd.DataFrame,
    group_shares: pd.DataFrame,
    stability: pd.DataFrame,
    cohort_summary: pd.DataFrame,
    shap_values: pd.DataFrame,
    report: dict[str, Any],
) -> None:
    if output_directory.exists():
        raise FileExistsError(
            f"Refusing to overwrite temporal SHAP output directory: {output_directory}"
        )
    output_directory.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{output_directory.name}.",
            dir=output_directory.parent,
        )
    )
    try:
        importance.to_csv(staging / "feature_importance_by_year.csv", index=False)
        rank_correlations.to_csv(staging / "spearman_rank_correlations.csv", index=False)
        top_overlaps.to_csv(staging / "top_feature_overlap.csv", index=False)
        group_shares.to_csv(staging / "feature_group_attribution_shares.csv", index=False)
        stability.to_csv(staging / "feature_importance_stability.csv", index=False)
        cohort_summary.to_csv(staging / "validation_cohort_summary.csv", index=False)
        shap_values.to_csv(
            staging / "temporal_shap_values.csv",
            index=False,
            float_format="%.10g",
        )
        plot_paths = _plot_outputs(importance, group_shares, staging)
        report["outputs"] = {
            "directory": str(output_directory),
            "feature_importance": str(output_directory / "feature_importance_by_year.csv"),
            "rank_correlations": str(
                output_directory / "spearman_rank_correlations.csv"
            ),
            "top_feature_overlap": str(output_directory / "top_feature_overlap.csv"),
            "feature_group_shares": str(
                output_directory / "feature_group_attribution_shares.csv"
            ),
            "importance_stability": str(
                output_directory / "feature_importance_stability.csv"
            ),
            "validation_cohorts": str(
                output_directory / "validation_cohort_summary.csv"
            ),
            "numerical_shap_values": str(
                output_directory / "temporal_shap_values.csv"
            ),
            "plots": [
                str(output_directory / Path(path).relative_to(staging))
                for path in plot_paths
            ],
        }
        with (staging / "methodology_and_findings.json").open(
            "w",
            encoding="utf-8",
        ) as stream:
            json.dump(_json_safe(report), stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(staging, output_directory)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def run_temporal_shap_stability(
    *,
    dataset_path: Path = DEFAULT_EXPERIMENTAL_DATASET,
    tuning_report_path: Path = DEFAULT_TUNING_REPORT,
    predictions_2024_path: Path = DEFAULT_2024_PREDICTIONS,
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
) -> dict[str, Any]:
    """Reconstruct four chronological models and compare their TreeSHAP attributions."""
    tuning_report = _read_json(Path(tuning_report_path))
    parameters, rounds, candidate_id = _validate_frozen_configuration(tuning_report)
    dataset = _load_date_range(
        Path(dataset_path),
        start="2018-01-01",
        end_exclusive="2024-12-31",
    )
    if dataset[DATE_COLUMN].dt.year.max() > 2024:
        raise ValueError("Temporal SHAP may not load origin dates after 2024.")

    importance_frames: list[pd.DataFrame] = []
    group_frames: list[pd.DataFrame] = []
    cohort_records: list[dict[str, Any]] = []
    shap_frames: list[pd.DataFrame] = []
    period_details: dict[str, Any] = {}
    for year in EVALUATION_YEARS:
        training, validation, boundaries = _period_rows(dataset, year)
        model, model_parameters, training_rows = _fit_reconstructed_model(
            training,
            parameters,
            rounds,
        )
        predicted = np.asarray(
            model.predict(validation.loc[:, list(FEATURE_NAMES)]),
            dtype="float64",
        )
        if not np.isfinite(predicted).all():
            raise ValueError(f"{year} model produced non-finite predictions.")
        if year == 2024:
            saved = _load_2024_reference_predictions(
                Path(predictions_2024_path)
            )
            validation = _align_saved_predictions(validation, saved)
            saved_values = validation[PREDICTION_COLUMN].to_numpy(dtype="float64")
            differences = np.abs(predicted - saved_values)
            prediction_match = {
                "rows": int(len(predicted)),
                "max_absolute_difference": float(differences.max(initial=0.0)),
                "passed": bool(
                    np.allclose(predicted, saved_values, rtol=1e-6, atol=1e-5)
                ),
                "absolute_tolerance": 1e-5,
            }
            if not prediction_match["passed"]:
                raise ValueError(
                    "Reconstructed 2024 model does not reproduce the saved predictions: "
                    f"{prediction_match}"
                )
        else:
            validation[PREDICTION_COLUMN] = predicted
            validation["target_date"] = validation[DATE_COLUMN] + pd.Timedelta(days=1)
            prediction_match = None

        explanation, additivity = _tree_shap_values(model, validation)
        if additivity["atol"] != SHAP_RECONSTRUCTION_ATOL:
            raise ValueError("Unexpected TreeSHAP reconstruction tolerance.")
        actual = validation[TARGET_COLUMN].to_numpy(dtype="float64")
        severe_mask = validation[TARGET_COLUMN].map(classify_aqi).eq("Severe").to_numpy()
        year_importance = _importance_by_cohort(year, explanation, severe_mask)
        year_groups = _group_shares(year, explanation, severe_mask)
        importance_frames.append(year_importance)
        group_frames.append(year_groups)
        shap_output = validation.loc[
            :,
            [*KEY_COLUMNS, "target_date", TARGET_COLUMN, PREDICTION_COLUMN],
        ].copy()
        shap_output.insert(0, "validation_year", year)
        shap_output["expected_value"] = np.asarray(
            explanation.base_values,
            dtype="float64",
        ).reshape(-1)
        shap_output["actual_category"] = validation[TARGET_COLUMN].map(classify_aqi)
        shap_matrix = np.asarray(explanation.values, dtype="float64")
        for index, feature in enumerate(FEATURE_NAMES):
            shap_output[f"shap_{feature}"] = shap_matrix[:, index]
        shap_frames.append(shap_output)

        target_dates = validation[DATE_COLUMN] + pd.Timedelta(days=1)
        cohort_records.append(
            {
                "year": year,
                "training_rows": training_rows,
                "validation_rows": len(validation),
                "severe_rows": int(severe_mask.sum()),
                "non_severe_rows": int((~severe_mask).sum()),
                "unique_stations": int(validation["station_id"].nunique()),
                "validation_target_minimum": float(actual.min()),
                "validation_target_median": float(np.median(actual)),
                "validation_target_maximum": float(actual.max()),
                "target_date_start": target_dates.min().date().isoformat(),
                "target_date_end": target_dates.max().date().isoformat(),
                "shap_additivity_max_absolute_error": additivity[
                    "max_absolute_error"
                ],
                "shap_additivity_passed": additivity["passed"],
                "saved_2024_prediction_match": (
                    prediction_match["passed"] if prediction_match else None
                ),
            }
        )
        period_details[str(year)] = {
            **boundaries,
            "training_rows_with_valid_targets": training_rows,
            "validation_rows_with_valid_targets": len(validation),
            "training_model_parameters": model_parameters,
            "boosting_rounds": rounds,
            "prediction_reconstruction_vs_saved_2024": prediction_match,
            "shap_additivity": additivity,
            "severe_rows": int(severe_mask.sum()),
            "non_severe_rows": int((~severe_mask).sum()),
        }
        LOGGER.info(
            "Explained %d predictions for validation year %d.",
            len(validation),
            year,
        )
        del model

    importance = pd.concat(importance_frames, ignore_index=True)
    group_shares = pd.concat(group_frames, ignore_index=True)
    cohort_summary = pd.DataFrame(cohort_records)
    rank_correlations, top_overlaps = _rank_comparisons(importance)
    stability = _importance_stability(importance)
    core_stability = (
        stability.set_index("feature")
        .reindex(KEY_FEATURES)
        .reset_index()
    )
    median_rho = float(
        rank_correlations.loc[
            rank_correlations["cohort"].eq("all"),
            "spearman_rank_correlation",
        ].median()
    )
    material = stability.loc[stability["material_importance_change"]]
    severe_counts = cohort_summary.set_index("year")["severe_rows"].to_dict()
    report: dict[str, Any] = {
        "title": "Temporal TreeSHAP stability for frozen tuned XGBoost AQI forecasts",
        "methodology": {
            "candidate_id": candidate_id,
            "model": "Candidate 03 XGBoost regressor, reconstructed separately per year.",
            "target": TARGET_COLUMN,
            "training_years": "2018 through the year before each validation period",
            "evaluation_years": list(EVALUATION_YEARS),
            "evaluation_target_date_limit": "2024-12-31",
            "2024_final_origin_date": "2024-12-30",
            "future_target_exclusion": (
                "The 2024-12-31 origin is excluded because its exact next-day target "
                "is dated 2025-01-01. The dataset and saved prediction reference are "
                "read only through 2024-12-30 origins."
            ),
            "one_day_target_purge": (
                "For 2021–2023, training origins end December 30 of the prior year; "
                "training target dates are verified to precede validation target dates. "
                "The 2024 model uses all 2018–2023 origins as the existing final-training "
                "partition; its last training target is 2024-01-01, before the first "
                "2024 validation target date of 2024-01-02."
            ),
            "feature_count": len(FEATURE_NAMES),
            "ordered_features": list(FEATURE_NAMES),
            "predictor_target_leakage_check": (
                "Target and target-derived columns are excluded by the existing model "
                "pipeline and exact frozen predictor list; only origin-date predictors "
                "are passed to XGBoost."
            ),
            "preprocessing": (
                "Existing numeric passthrough preprocessing; no imputation or scaling. "
                "XGBoost native missing-value handling is retained."
            ),
            "model_parameters": model_parameters,
            "boosting_rounds": rounds,
            "tree_shap": {
                "explainer": "shap.TreeExplainer",
                "feature_perturbation": "tree_path_dependent",
                "model_output": "raw",
                "additivity_tolerance": SHAP_RECONSTRUCTION_ATOL,
                "identity": (
                    "expected value + sum of feature SHAP values reconstructs the "
                    "raw XGBoost prediction."
                ),
            },
            "2024_saved_prediction_reconstruction": period_details["2024"][
                "prediction_reconstruction_vs_saved_2024"
            ],
            "2025_or_2026_origin_data_loaded": False,
            "feature_group_definitions": {
                name: list(features) for name, features in FEATURE_GROUPS.items()
            },
            "periods": period_details,
            "versions": {
                "shap": shap.__version__,
                "xgboost": xgboost.__version__,
                "scikit_learn": sklearn.__version__,
            },
            "stability_heuristic": (
                f"Material mean-absolute-SHAP change is flagged when the maximum "
                f"year-to-year value divided by the minimum positive value is at "
                f"least {MATERIAL_IMPORTANCE_RATIO:g}; this is descriptive, not a "
                "statistical significance test."
            ),
        },
        "findings": {
            "median_pairwise_spearman_rank_correlation": median_rho,
            "rank_stability_description": (
                "Feature ranking is comparatively consistent across these years."
                if median_rho >= 0.8
                else "Feature ranking varies across these chronological years."
            ),
            "top_features_by_year": {
                str(year): (
                    importance.loc[
                        importance["year"].eq(year) & importance["cohort"].eq("all")
                    ]
                    .nsmallest(10, "rank")[["feature", "mean_abs_shap", "rank"]]
                    .to_dict(orient="records")
                )
                for year in EVALUATION_YEARS
            },
            "key_feature_consistency": core_stability.to_dict(orient="records"),
            "material_importance_change_count": int(len(material)),
            "material_importance_changes": material[
                ["feature", "mean_rank", "rank_range", "importance_max_to_min_ratio"]
            ].to_dict(orient="records"),
            "severe_observations_by_year": {
                str(year): int(severe_counts[year]) for year in EVALUATION_YEARS
            },
            "feature_group_shares": group_shares.loc[
                group_shares["cohort"].eq("all")
            ].to_dict(orient="records"),
            "feature_group_share_ranges": [
                {
                    "cohort": cohort_name,
                    "feature_group": group_name,
                    "minimum_share_percent": float(
                        group_data[
                            "share_of_total_mean_absolute_shap_percent"
                        ].min()
                    ),
                    "maximum_share_percent": float(
                        group_data[
                            "share_of_total_mean_absolute_shap_percent"
                        ].max()
                    ),
                    "range_percentage_points": float(
                        group_data[
                            "share_of_total_mean_absolute_shap_percent"
                        ].max()
                        - group_data[
                            "share_of_total_mean_absolute_shap_percent"
                        ].min()
                    ),
                }
                for (cohort_name, group_name), group_data in group_shares.groupby(
                    ["cohort", "feature_group"]
                )
                if group_data[
                    "share_of_total_mean_absolute_shap_percent"
                ].notna().all()
            ],
            "interpretation_limits": [
                "SHAP describes how each fitted model uses its inputs; it does not identify causes of pollution.",
                "Correlated predictors may share or redistribute SHAP attribution, so per-feature ranks can move even when predictive information is similar.",
                "Validation periods differ in target, predictor, station and missingness distributions; attribution changes can reflect those cohort differences.",
                "Importance stability does not prove calibration, accuracy, transportability or model reliability.",
                "Severe target category is capped at AQI 500 and may contain relatively few observations in some years.",
            ],
        },
    }
    _write_outputs(
        Path(output_directory),
        importance=importance,
        rank_correlations=rank_correlations,
        top_overlaps=top_overlaps,
        group_shares=group_shares,
        stability=stability,
        cohort_summary=cohort_summary,
        shap_values=pd.concat(shap_frames, ignore_index=True),
        report=report,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_EXPERIMENTAL_DATASET)
    parser.add_argument("--tuning-report", type=Path, default=DEFAULT_TUNING_REPORT)
    parser.add_argument(
        "--predictions-2024",
        type=Path,
        default=DEFAULT_2024_PREDICTIONS,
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
    run_temporal_shap_stability(
        dataset_path=args.dataset,
        tuning_report_path=args.tuning_report,
        predictions_2024_path=args.predictions_2024,
        output_directory=args.output_directory,
    )


if __name__ == "__main__":
    main()
