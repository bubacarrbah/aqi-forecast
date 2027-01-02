"""Read-only root-cause diagnostics for AQI forecasting errors."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Callable, Sequence
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.evaluation.error_analysis import classify_aqi
from src.features.aqi import (
    DAILY_CUTOFF,
    INDIA_TIMEZONE,
    MINIMUM_24H_DATA_HOURS,
    POLLUTANTS,
)
from src.features.build_features import get_feature_names
from src.features.experimental_features import (
    DEFAULT_OUTPUT as DEFAULT_EXPERIMENTAL_DATASET,
    EXPERIMENTAL_FEATURE_NAMES,
)
from src.models.experimental_xgboost_evaluation import (
    DEFAULT_PREDICTIONS as DEFAULT_FIXED_XGBOOST_2024,
)


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DAILY_AQI = PROJECT_ROOT / "data" / "processed" / "daily_station_aqi.parquet"
DEFAULT_HOURLY = PROJECT_ROOT / "data" / "processed" / "hourly_observations.parquet"
DEFAULT_RAW_ARCHIVE = (
    PROJECT_ROOT / "data" / "raw" / "delhi_cpcb_hourly_2010_2026.zip"
)
DEFAULT_CV_PREDICTIONS = (
    PROJECT_ROOT
    / "reports"
    / "diagnostics"
    / "xgboost_tuning"
    / "cv_model_comparison.csv"
)
DEFAULT_SELECTED_OOF = (
    PROJECT_ROOT
    / "reports"
    / "diagnostics"
    / "xgboost_tuning"
    / "selected_xgboost_out_of_fold_predictions.csv"
)
DEFAULT_TUNING_REPORT = PROJECT_ROOT / "reports" / "xgboost_tuning_results.json"
DEFAULT_TUNED_2024 = (
    PROJECT_ROOT / "data" / "processed" / "tuned_xgboost_2024_predictions.parquet"
)
DEFAULT_BASELINE_2024 = (
    PROJECT_ROOT / "data" / "processed" / "baseline_validation_predictions.parquet"
)
DEFAULT_RF_2024 = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "random_forest_validation_predictions.parquet"
)
DEFAULT_LINEAR_2024 = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "linear_regression_validation_predictions.parquet"
)
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "root_cause_investigation.json"
DEFAULT_DIAGNOSTICS = (
    PROJECT_ROOT / "reports" / "diagnostics" / "root_cause"
)
DEFAULT_AQI_REPORT = PROJECT_ROOT / "reports" / "aqi_calculation_report.json"
DEFAULT_FEATURE_REPORT = PROJECT_ROOT / "reports" / "feature_engineering_report.json"
DEFAULT_EXPERIMENTAL_FEATURE_REPORT = (
    PROJECT_ROOT / "reports" / "experimental_feature_audit.json"
)
DEFAULT_FEATURE_EVALUATION = (
    PROJECT_ROOT / "reports" / "experimental_feature_evaluation.json"
)
DEFAULT_ERROR_ANALYSIS = PROJECT_ROOT / "reports" / "model_error_analysis.json"
DEFAULT_RF_RESULTS = PROJECT_ROOT / "reports" / "random_forest_results.json"
DEFAULT_XGB_IMPORTANCE = (
    PROJECT_ROOT / "reports" / "xgboost_feature_importance.json"
)
DEFAULT_RF_IMPORTANCE = (
    PROJECT_ROOT / "reports" / "random_forest_feature_importance.json"
)

TARGET_COLUMN = "aqi_next_day"
CURRENT_AQI = "aqi_current_day"
ACTUAL = "actual_aqi"
PREDICTION = "predicted_aqi"
KEYS = ("station_id", "date")
FEATURES = tuple([*get_feature_names(), *EXPERIMENTAL_FEATURE_NAMES])
POLLUTANT_COLUMNS = tuple(
    str(definition["column"]) for definition in POLLUTANTS.values()
)
DAILY_SOURCE_COLUMNS = (
    "date",
    "station_id",
    "calculation_timestamp",
    "aqi",
    "dominant_pollutant",
    "valid_pollutant_count",
    "aqi_status",
    *(str(definition["sub_index_column"]) for definition in POLLUTANTS.values()),
)
CHANGE_BINS = [-np.inf, -100, -50, 0, 50, 100, 150, np.inf]
CHANGE_LABELS = (
    "≤-100",
    "(-100,-50]",
    "(-50,0]",
    "(0,50]",
    "(50,100]",
    "(100,150]",
    ">150",
)
ORIGIN_BINS = [-np.inf, 100, 200, 300, 400, np.inf]
ORIGIN_LABELS = (
    "≤100",
    "(100,200]",
    "(200,300]",
    "(300,400]",
    ">400",
)
SEVERE_ACTUAL_BINS = [400, 450, 490, 500]
SEVERE_ACTUAL_LABELS = ("(400,450]", "(450,490]", "(490,500]")


def _read_json(path: Path) -> dict[str, object]:
    if not Path(path).is_file():
        raise FileNotFoundError(f"Required audit/report not found: {path}")
    with Path(path).open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def _parse_ist_dates(values: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(values, errors="coerce")
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        return parsed.dt.tz_convert(INDIA_TIMEZONE)
    if pd.api.types.is_datetime64_dtype(parsed.dtype):
        return parsed.dt.tz_localize(INDIA_TIMEZONE)
    return parsed.map(
        lambda value: (
            pd.NaT
            if pd.isna(value)
            else (
                pd.Timestamp(value).tz_localize(INDIA_TIMEZONE)
                if pd.Timestamp(value).tzinfo is None
                else pd.Timestamp(value).tz_convert(INDIA_TIMEZONE)
            )
        )
    )


def _read_parquet_range(
    path: Path,
    *,
    date_column: str,
    columns: Sequence[str],
    start: str = "2018-01-01",
    end_exclusive: str = "2025-01-02",
) -> pd.DataFrame:
    if not Path(path).is_file():
        raise FileNotFoundError(f"Required source data not found: {path}")
    arrow_type = pq.read_schema(path).field(date_column).type
    bounds = (
        (pd.Timestamp(start), pd.Timestamp(end_exclusive))
        if getattr(arrow_type, "tz", None) is None
        else (
            pd.Timestamp(start, tz=INDIA_TIMEZONE),
            pd.Timestamp(end_exclusive, tz=INDIA_TIMEZONE),
        )
    )
    frame = pd.read_parquet(
        path,
        columns=list(columns),
        filters=[
            (date_column, ">=", bounds[0]),
            (date_column, "<", bounds[1]),
        ],
        engine="pyarrow",
    )
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    frame[date_column] = _parse_ist_dates(frame[date_column])
    return frame


def _load_experimental_dataset(path: Path) -> pd.DataFrame:
    frame = _read_parquet_range(
        path,
        date_column="date",
        columns=[*KEYS, TARGET_COLUMN, *FEATURES],
        start="2018-01-01",
        end_exclusive="2025-01-01",
    )
    frame["station_id"] = frame["station_id"].astype("string")
    if frame[["station_id", "date"]].isna().any().any():
        raise ValueError("Experimental dataset contains missing station/date keys.")
    if frame.duplicated(list(KEYS)).any():
        raise ValueError("Experimental dataset contains duplicate station/date keys.")
    for column in (*FEATURES, TARGET_COLUMN):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if not frame["date"].dt.year.between(2018, 2024).all():
        raise ValueError("The investigation dataset must be limited to 2018–2024 origins.")
    return frame.sort_values(list(KEYS), kind="stable").reset_index(drop=True)


def _normalize_predictions(
    frame: pd.DataFrame,
    *,
    model: str,
    period: str,
) -> pd.DataFrame:
    result = frame.copy()
    if ACTUAL not in result.columns and TARGET_COLUMN in result.columns:
        result = result.rename(columns={TARGET_COLUMN: ACTUAL})
    if PREDICTION not in result.columns and "prediction" in result.columns:
        result = result.rename(columns={"prediction": PREDICTION})
    required = {*KEYS, ACTUAL, PREDICTION, CURRENT_AQI}
    missing = sorted(required - set(result.columns))
    if missing:
        raise ValueError(f"{model} predictions are missing columns: {missing}")
    result["station_id"] = result["station_id"].astype("string")
    result["date"] = _parse_ist_dates(result["date"]).dt.normalize()
    for column in (ACTUAL, PREDICTION, CURRENT_AQI):
        result[column] = pd.to_numeric(result[column], errors="coerce")
    if result[["station_id", "date"]].isna().any().any():
        raise ValueError(f"{model} predictions contain missing station/date keys.")
    if result.duplicated(list(KEYS)).any():
        raise ValueError(f"{model} predictions contain duplicate station/date keys.")
    result["target_date"] = result["date"] + pd.Timedelta(days=1)
    if "target_date" in frame.columns:
        saved_target_date = _parse_ist_dates(frame["target_date"]).dt.normalize()
        if not saved_target_date.reset_index(drop=True).equals(
            result["target_date"].reset_index(drop=True)
        ):
            raise ValueError(f"{model} saved target_date is not origin date plus one day.")
    result["model"] = model
    result["period"] = period
    return result[
        [
            "model",
            "period",
            "station_id",
            "date",
            "target_date",
            ACTUAL,
            PREDICTION,
            CURRENT_AQI,
        ]
    ].reset_index(drop=True)


def _load_prediction_inputs(
    *,
    comparison_csv: Path,
    selected_oof_csv: Path,
    tuned_2024_path: Path,
    fixed_xgb_2024_path: Path,
    baseline_rf_2024_path: Path,
    linear_2024_path: Path,
    baseline_2024_path: Path,
    selected_candidate_id: str,
) -> pd.DataFrame:
    cv = pd.read_csv(comparison_csv, low_memory=False)
    required_cv = {
        "fold",
        "cohort",
        "candidate_id",
        "station_id",
        "date",
        "target_date",
        ACTUAL,
        PREDICTION,
        CURRENT_AQI,
        "model",
    }
    missing = sorted(required_cv - set(cv.columns))
    if missing:
        raise ValueError(f"CV comparison diagnostics are missing columns: {missing}")
    cv = cv.loc[
        cv["fold"].isin(("fold_1", "fold_2", "fold_3"))
        & cv["cohort"].eq("full_valid_target_cohort")
        & (
            cv["model"].ne("tuned_xgboost_candidate")
            | cv["candidate_id"].eq(selected_candidate_id)
        )
    ].copy()
    model_map = {
        "tuned_xgboost_candidate": "tuned_xgboost",
        "fixed_experimental_xgboost": "fixed_experimental_xgboost",
        "experimental_random_forest": "experimental_random_forest",
        "persistence": "persistence",
    }
    cv_frames = [
        _normalize_predictions(
            group,
            model=model_map[str(model_name)],
            period="cv",
        ).assign(fold=group["fold"].to_numpy())
        for model_name, group in cv.groupby("model", sort=False)
        if model_name in model_map
    ]
    if not cv_frames:
        raise ValueError("No selected-candidate chronological OOF predictions were found.")

    selected_oof = pd.read_csv(selected_oof_csv, low_memory=False)
    selected_oof = _normalize_predictions(
        selected_oof,
        model="tuned_xgboost",
        period="cv",
    )
    selected_from_comparison = pd.concat(
        [
            frame.loc[frame["model"].eq("tuned_xgboost")]
            for frame in cv_frames
        ],
        ignore_index=True,
    )
    _assert_prediction_equality(
        selected_oof,
        selected_from_comparison,
        description="Saved selected XGBoost OOF files",
    )

    validation_paths = (
        (tuned_2024_path, "tuned_xgboost"),
        (fixed_xgb_2024_path, "fixed_experimental_xgboost"),
        (baseline_rf_2024_path, "baseline_random_forest"),
        (linear_2024_path, "linear_regression"),
        (baseline_2024_path, "persistence"),
    )
    validation_frames: list[pd.DataFrame] = []
    for path, model in validation_paths:
        if not Path(path).is_file():
            raise FileNotFoundError(f"Saved 2024 {model} predictions not found: {path}")
        frame = pd.read_parquet(path, engine="pyarrow")
        normalized = _normalize_predictions(
            frame,
            model=model,
            period="2024",
        )
        if not normalized["date"].dt.year.eq(2024).all():
            raise ValueError(f"{model} prediction artifact contains non-2024 origins.")
        validation_frames.append(normalized)
    combined = pd.concat([*cv_frames, *validation_frames], ignore_index=True)
    if combined.duplicated(["model", "period", *KEYS]).any():
        raise ValueError("Prediction inputs contain duplicate model/period station/date rows.")
    return combined


def _assert_prediction_equality(
    expected: pd.DataFrame,
    observed: pd.DataFrame,
    *,
    description: str,
) -> None:
    left = expected.sort_values(list(KEYS), kind="stable").reset_index(drop=True)
    right = observed.sort_values(list(KEYS), kind="stable").reset_index(drop=True)
    if not left.loc[:, list(KEYS)].equals(right.loc[:, list(KEYS)]):
        raise ValueError(f"{description} has mismatching station/date keys.")
    for column in (ACTUAL, PREDICTION, CURRENT_AQI):
        if not np.allclose(
            left[column].to_numpy(dtype="float64"),
            right[column].to_numpy(dtype="float64"),
            rtol=1e-10,
            atol=1e-10,
            equal_nan=True,
        ):
            raise ValueError(f"{description} differs in {column}.")


def _metric_values(actual: Sequence[float], predicted: Sequence[float]) -> dict[str, object]:
    y = np.asarray(actual, dtype="float64")
    p = np.asarray(predicted, dtype="float64")
    valid = np.isfinite(y) & np.isfinite(p)
    y, p = y[valid], p[valid]
    errors = p - y
    n = len(y)
    return {
        "observations": n,
        "mae": float(mean_absolute_error(y, p)) if n else None,
        "rmse": float(mean_squared_error(y, p) ** 0.5) if n else None,
        "r2": float(r2_score(y, p)) if n >= 2 else None,
        "mean_signed_error": float(errors.mean()) if n else None,
        "median_signed_error": float(np.median(errors)) if n else None,
        "underprediction_count": int((errors < 0).sum()),
        "underprediction_rate_percent": (
            float((errors < 0).mean() * 100) if n else None
        ),
    }


def _target_distribution(frame: pd.DataFrame, *, period: str) -> dict[str, object]:
    values = pd.to_numeric(frame[TARGET_COLUMN], errors="coerce")
    values = values[np.isfinite(values.to_numpy(dtype="float64", na_value=np.nan))]
    category_counts = values.map(classify_aqi).value_counts()
    total = len(values)
    return {
        "period": period,
        "valid_target_rows": total,
        "unique_stations": int(frame.loc[values.index, "station_id"].nunique()),
        "mean": float(values.mean()) if total else None,
        "median": float(values.median()) if total else None,
        "standard_deviation_sample": float(values.std()) if total > 1 else None,
        "minimum": float(values.min()) if total else None,
        "maximum": float(values.max()) if total else None,
        "p90": float(values.quantile(0.90)) if total else None,
        "p95": float(values.quantile(0.95)) if total else None,
        "severe_count": int(category_counts.get("Severe", 0)),
        "severe_percent": (
            float(category_counts.get("Severe", 0) / total * 100) if total else None
        ),
        "category_counts": {
            str(category): int(category_counts.get(category, 0))
            for category in (
                "Good",
                "Satisfactory",
                "Moderate",
                "Poor",
                "Very Poor",
                "Severe",
                "Outside CPCB range",
            )
        },
        "category_percent": {
            str(category): (
                float(category_counts.get(category, 0) / total * 100)
                if total
                else None
            )
            for category in (
                "Good",
                "Satisfactory",
                "Moderate",
                "Poor",
                "Very Poor",
                "Severe",
                "Outside CPCB range",
            )
        },
    }


def _target_coverage_table(data: pd.DataFrame) -> pd.DataFrame:
    scopes = [
        ("training_origins_2018_2023", data["date"].dt.year.between(2018, 2023)),
        ("validation_origins_2024", data["date"].dt.year.eq(2024)),
    ]
    records = []
    for label, mask in scopes:
        rows = data.loc[mask]
        valid = rows[TARGET_COLUMN].notna()
        records.append(
            {
                "partition": label,
                "origin_rows": len(rows),
                "valid_next_day_targets": int(valid.sum()),
                "missing_next_day_targets": int((~valid).sum()),
                "missing_target_percent": (
                    float((~valid).mean() * 100) if len(rows) else None
                ),
                "unique_stations": int(rows["station_id"].nunique()),
                "first_origin_date": (
                    rows["date"].min().isoformat() if len(rows) else None
                ),
                "last_origin_date": (
                    rows["date"].max().isoformat() if len(rows) else None
                ),
            }
        )
    return pd.DataFrame(records)


def _feature_distribution_table(
    train: pd.DataFrame,
    evaluation: pd.DataFrame,
) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for feature in FEATURES:
        train_values = pd.to_numeric(train[feature], errors="coerce")
        evaluation_values = pd.to_numeric(evaluation[feature], errors="coerce")
        finite_train = train_values[
            np.isfinite(train_values.to_numpy(dtype="float64", na_value=np.nan))
        ]
        finite_evaluation = evaluation_values[
            np.isfinite(
                evaluation_values.to_numpy(dtype="float64", na_value=np.nan)
            )
        ]
        train_p01 = float(finite_train.quantile(0.01)) if len(finite_train) else None
        train_p99 = float(finite_train.quantile(0.99)) if len(finite_train) else None
        train_std = float(finite_train.std(ddof=1)) if len(finite_train) > 1 else None
        standardized_mean_difference = (
            float((finite_evaluation.mean() - finite_train.mean()) / train_std)
            if len(finite_train)
            and len(finite_evaluation)
            and train_std is not None
            and train_std > 0
            else None
        )
        distribution_shift = {
            "evaluation_minus_training_mean": (
                float(finite_evaluation.mean() - finite_train.mean())
                if len(finite_evaluation) and len(finite_train)
                else None
            ),
            "evaluation_minus_training_median": (
                float(finite_evaluation.median() - finite_train.median())
                if len(finite_evaluation) and len(finite_train)
                else None
            ),
            "standardized_mean_difference_using_training_std": (
                standardized_mean_difference
            ),
            "evaluation_values_outside_training_p01_p99": (
                int(
                    (
                        (finite_evaluation < train_p01)
                        | (finite_evaluation > train_p99)
                    ).sum()
                )
                if train_p01 is not None and train_p99 is not None
                else None
            ),
        }
        for label, frame in (("training_2018_2023", train), ("evaluation_2021_2024", evaluation)):
            values = pd.to_numeric(frame[feature], errors="coerce")
            finite = values[np.isfinite(values.to_numpy(dtype="float64", na_value=np.nan))]
            records.append(
                {
                    "feature": feature,
                    "period": label,
                    "rows": len(frame),
                    "missing_count": int(values.isna().sum()),
                    "missing_percent": (
                        float(values.isna().mean() * 100) if len(frame) else None
                    ),
                    "mean": float(finite.mean()) if len(finite) else None,
                    "standard_deviation": (
                        float(finite.std(ddof=1)) if len(finite) > 1 else None
                    ),
                    "minimum": float(finite.min()) if len(finite) else None,
                    "p01": float(finite.quantile(0.01)) if len(finite) else None,
                    "p25": float(finite.quantile(0.25)) if len(finite) else None,
                    "median": float(finite.median()) if len(finite) else None,
                    "p75": float(finite.quantile(0.75)) if len(finite) else None,
                    "p99": float(finite.quantile(0.99)) if len(finite) else None,
                    "maximum": float(finite.max()) if len(finite) else None,
                    "constant_or_zero_variance": (
                        bool(finite.nunique(dropna=True) <= 1) if len(finite) else None
                    ),
                    **distribution_shift,
                }
            )
    return pd.DataFrame(records)


def _correlation_pairs(frame: pd.DataFrame, threshold: float = 0.95) -> pd.DataFrame:
    correlations = frame.loc[:, list(FEATURES)].corr(method="pearson", min_periods=100)
    records: list[dict[str, object]] = []
    for left_index, left in enumerate(FEATURES):
        for right in FEATURES[left_index + 1 :]:
            value = correlations.loc[left, right]
            if pd.notna(value) and abs(float(value)) >= threshold:
                records.append(
                    {
                        "feature_a": left,
                        "feature_b": right,
                        "pearson_correlation": float(value),
                        "absolute_correlation": abs(float(value)),
                        "analysis_period": "valid-target 2018–2023 training origins",
                    }
                )
    return pd.DataFrame(records).sort_values(
        "absolute_correlation", ascending=False, ignore_index=True
    ) if records else pd.DataFrame(
        columns=[
            "feature_a",
            "feature_b",
            "pearson_correlation",
            "absolute_correlation",
            "analysis_period",
        ]
    )


def _distribution_tables(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    data = data.loc[
        data[TARGET_COLUMN].notna()
        & data["date"].dt.year.between(2018, 2024)
    ].copy()
    data["target_date"] = data["date"] + pd.Timedelta(days=1)
    train = data.loc[data["date"].dt.year.between(2018, 2023)]
    evaluation = data.loc[data["date"].dt.year.between(2021, 2024)]
    distribution_rows = [
        _target_distribution(train, period="training_2018_2023"),
        _target_distribution(evaluation, period="evaluation_2021_2024"),
    ]
    annual = []
    for year, group in data.groupby(data["date"].dt.year, sort=True):
        summary = _target_distribution(group, period=str(year))
        annual.append(summary)
    annual_frame = pd.DataFrame(annual)
    annual_frame["year"] = annual_frame["period"]

    station_rows = []
    for period, group in (
        ("training_2018_2023", train),
        ("evaluation_2021_2024", evaluation),
    ):
        for station_id, station_frame in group.groupby("station_id", sort=True):
            severe = station_frame[TARGET_COLUMN].map(classify_aqi).eq("Severe")
            station_rows.append(
                {
                    "period": period,
                    "station_id": str(station_id),
                    "valid_target_rows": len(station_frame),
                    "mean_target_aqi": float(station_frame[TARGET_COLUMN].mean()),
                    "median_target_aqi": float(station_frame[TARGET_COLUMN].median()),
                    "severe_count": int(severe.sum()),
                    "severe_percent": float(severe.mean() * 100),
                    "target_months_present": int(
                        (station_frame["target_date"].dt.month.nunique())
                    ),
                }
            )
    station_counts = pd.DataFrame(station_rows)

    month_rows = []
    for period, group in (
        ("training_2018_2023", train),
        ("evaluation_2021_2024", evaluation),
    ):
        months = group["target_date"].dt.month
        for month, rows in group.groupby(months, sort=True):
            severe = rows[TARGET_COLUMN].map(classify_aqi).eq("Severe")
            month_rows.append(
                {
                    "period": period,
                    "target_month": int(month),
                    "valid_target_rows": len(rows),
                    "target_share_percent": float(len(rows) / len(group) * 100),
                    "mean_target_aqi": float(rows[TARGET_COLUMN].mean()),
                    "severe_count": int(severe.sum()),
                    "severe_percent": float(severe.mean() * 100),
                }
            )
    month_table = pd.DataFrame(month_rows)
    return (
        pd.DataFrame(distribution_rows),
        station_counts,
        month_table,
        {
            "periods_overlap": True,
            "overlap_years": [2021, 2022, 2023],
            "interpretation": (
                "The evaluation-distribution period intentionally overlaps the "
                "training period in 2021–2023; these are descriptive distribution "
                "comparisons, not an independent holdout comparison."
            ),
        },
    )


def _attach_outcome_context(
    predictions: pd.DataFrame,
    data: pd.DataFrame,
) -> pd.DataFrame:
    keys = [*KEYS]
    fields = [*keys, *FEATURES, TARGET_COLUMN]
    lookup = data.loc[:, fields].copy()
    context = predictions.merge(
        lookup,
        on=keys,
        how="left",
        validate="many_to_one",
        suffixes=("", "_dataset"),
        indicator=True,
    )
    if not context["_merge"].eq("both").all():
        raise ValueError("A prediction station/date is absent from the feature dataset.")
    target_matches = np.isclose(
        context[ACTUAL].to_numpy(dtype="float64"),
        context[TARGET_COLUMN].to_numpy(dtype="float64"),
        rtol=1e-10,
        atol=1e-8,
        equal_nan=False,
    )
    if not target_matches.all():
        raise ValueError("Saved prediction actual AQI differs from aqi_next_day.")
    current_matches = np.isclose(
        context[CURRENT_AQI].to_numpy(dtype="float64"),
        context[f"{CURRENT_AQI}_dataset"].to_numpy(dtype="float64"),
        rtol=1e-10,
        atol=1e-8,
        equal_nan=True,
    )
    if not current_matches.all():
        raise ValueError("Saved origin AQI differs from the feature dataset.")
    if not context["target_date"].reset_index(drop=True).equals(
        (context["date"] + pd.Timedelta(days=1)).reset_index(drop=True)
    ):
        raise ValueError("Forecast target date does not equal origin date plus one day.")
    context = context.drop(columns=["_merge", TARGET_COLUMN])
    context["origin_year"] = context["date"].dt.year.astype(int)
    context["period_year"] = context["target_date"].dt.year.astype(int)
    context["target_month"] = context["target_date"].dt.month.astype(int)
    context["aqi_category"] = context[ACTUAL].map(classify_aqi)
    context["origin_aqi_category"] = context[CURRENT_AQI].map(classify_aqi)
    context["actual_aqi_change"] = context[ACTUAL] - context[CURRENT_AQI]
    context["absolute_aqi_change"] = context["actual_aqi_change"].abs()
    context["actual_aqi_change_percent"] = np.where(
        np.isfinite(context[CURRENT_AQI])
        & context[CURRENT_AQI].ne(0),
        context["actual_aqi_change"] / context[CURRENT_AQI] * 100,
        np.nan,
    )
    context["actual_change_direction"] = np.select(
        [
            context["actual_aqi_change"].gt(0),
            context["actual_aqi_change"].lt(0),
            context["actual_aqi_change"].eq(0),
        ],
        ["increase", "decrease", "unchanged"],
        default="origin_aqi_missing",
    )
    context["predicted_aqi_change"] = context[PREDICTION] - context[CURRENT_AQI]
    context["predicted_change_direction"] = np.select(
        [
            context["predicted_aqi_change"].gt(0),
            context["predicted_aqi_change"].lt(0),
            context["predicted_aqi_change"].eq(0),
        ],
        ["increase", "decrease", "unchanged"],
        default="origin_aqi_missing",
    )
    context["direction_correct"] = (
        context["actual_change_direction"] == context["predicted_change_direction"]
    )
    context["predicted_minus_actual_change_magnitude"] = (
        context["predicted_aqi_change"].abs() - context["actual_aqi_change"].abs()
    )
    context["change_magnitude_underpredicted"] = (
        context["predicted_minus_actual_change_magnitude"] < 0
    )
    context["prediction_error"] = context[PREDICTION] - context[ACTUAL]
    context["absolute_error"] = context["prediction_error"].abs()
    context["underpredicts_target"] = context["prediction_error"] < 0
    context["aqi_change_range"] = pd.cut(
        context["actual_aqi_change"],
        bins=CHANGE_BINS,
        labels=CHANGE_LABELS,
        right=True,
    ).astype("string")
    context["origin_aqi_range"] = pd.cut(
        context[CURRENT_AQI],
        bins=ORIGIN_BINS,
        labels=ORIGIN_LABELS,
        right=True,
    ).astype("string")
    context["severe_actual_range"] = pd.cut(
        context[ACTUAL],
        bins=SEVERE_ACTUAL_BINS,
        labels=SEVERE_ACTUAL_LABELS,
        include_lowest=False,
    ).astype("string")
    for feature in FEATURES:
        context[feature] = pd.to_numeric(context[feature], errors="coerce")
    context["missing_feature_count"] = context.loc[:, list(FEATURES)].isna().sum(axis=1)
    context["missing_feature_group"] = pd.cut(
        context["missing_feature_count"],
        bins=[-1, 4, 9, 14, len(FEATURES)],
        labels=("0-4 missing", "5-9 missing", "10-14 missing", "15+ missing"),
        include_lowest=True,
    ).astype("string")
    context["pm25_origin_missing"] = context["pm25_mean_origin_day"].isna()
    context["so2_origin_missing"] = context["so2_mean_origin_day"].isna()
    return context


def _grouped_metrics(
    frame: pd.DataFrame,
    group_columns: Sequence[str],
) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(
            columns=[
                *group_columns,
                "model",
                "observations",
                "valid_target_rows",
                "evaluation_coverage_percent",
                "mae",
                "rmse",
                "r2",
                "mean_signed_error",
                "median_signed_error",
                "underprediction_rate_percent",
            ]
        )
    records: list[dict[str, object]] = []
    grouper = [*group_columns, "model"]
    for group_values, group in frame.groupby(grouper, dropna=False, sort=True):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)
        metrics = _metric_values(group[ACTUAL], group[PREDICTION])
        record = dict(zip(grouper, group_values, strict=True))
        record.update(metrics)
        record["valid_target_rows"] = None
        record["evaluation_coverage_percent"] = None
        records.append(record)
    result = pd.DataFrame(records)
    reference = frame.loc[frame["model"].eq("tuned_xgboost")]
    if not reference.empty:
        denominators = (
            reference.drop_duplicates(list(KEYS))
            .groupby(list(group_columns), dropna=False, sort=True)
            .size()
            .rename("valid_target_rows")
            .reset_index()
        )
        result = result.drop(columns="valid_target_rows").merge(
            denominators,
            on=list(group_columns),
            how="left",
            validate="many_to_one",
        )
        result["evaluation_coverage_percent"] = (
            result["observations"] / result["valid_target_rows"] * 100
        )
    return result


def _severe_model_summary(frame: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    valid_severe = (
        frame.loc[frame["model"].eq("tuned_xgboost")]
        .groupby(["period", "period_year"], sort=True)
        .size()
        .to_dict()
    )
    for (period, target_year, model), group in frame.groupby(
        ["period", "period_year", "model"], dropna=False, sort=True
    ):
        errors = group[PREDICTION] - group[ACTUAL]
        valid_rows = int(valid_severe.get((period, target_year), 0))
        records.append(
            {
                "period": period,
                "target_year": int(target_year),
                "model": model,
                "observations": len(group),
                "valid_severe_target_rows": valid_rows,
                "evaluation_coverage_percent": (
                    float(len(group) / valid_rows * 100) if valid_rows else None
                ),
                "actual_mean": float(group[ACTUAL].mean()),
                "actual_median": float(group[ACTUAL].median()),
                "actual_minimum": float(group[ACTUAL].min()),
                "actual_maximum": float(group[ACTUAL].max()),
                "prediction_mean": float(group[PREDICTION].mean()),
                "prediction_median": float(group[PREDICTION].median()),
                "prediction_standard_deviation": (
                    float(group[PREDICTION].std()) if len(group) > 1 else None
                ),
                "prediction_minimum": float(group[PREDICTION].min()),
                "prediction_maximum": float(group[PREDICTION].max()),
                **_metric_values(group[ACTUAL], group[PREDICTION]),
                "mean_signed_error": float(errors.mean()),
                "median_signed_error": float(errors.median()),
            }
        )
    return pd.DataFrame(records)


def _shared_model_cohorts(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    shared_frames: list[pd.DataFrame] = []
    cohort_records: list[dict[str, object]] = []
    for period, period_frame in frame.groupby("period", sort=True):
        eligible = period_frame.loc[period_frame[CURRENT_AQI].notna()].copy()
        model_names = sorted(eligible["model"].unique().tolist())
        key_counts = eligible.groupby(list(KEYS), sort=False)["model"].nunique()
        common_keys = key_counts.loc[key_counts.eq(len(model_names))]
        common_key_frame = common_keys.rename("_model_count").reset_index().loc[
            :, list(KEYS)
        ]
        shared = eligible.merge(
            common_key_frame,
            on=list(KEYS),
            how="inner",
            validate="many_to_one",
        )
        shared_frames.append(shared)
        full_target_rows = int(
            period_frame.loc[period_frame["model"].eq("tuned_xgboost")][
                list(KEYS)
            ].drop_duplicates().shape[0]
        )
        shared_rows = int(
            shared.loc[shared["model"].eq("tuned_xgboost"), list(KEYS)]
            .drop_duplicates()
            .shape[0]
        )
        cohort_records.append(
            {
                "period": period,
                "models_in_shared_comparison": model_names,
                "model_count": len(model_names),
                "full_valid_target_rows": full_target_rows,
                "shared_station_date_rows": shared_rows,
                "shared_cohort_coverage_percent": (
                    float(shared_rows / full_target_rows * 100)
                    if full_target_rows
                    else None
                ),
                "shared_cohort_requires_current_aqi": True,
            }
        )
    if not shared_frames:
        return pd.DataFrame(), pd.DataFrame()
    shared_all = pd.concat(shared_frames, ignore_index=True)
    if not shared_all.empty and shared_all.duplicated(["period", "model", *KEYS]).any():
        raise ValueError("Shared model cohort contains duplicate station/date predictions.")
    metrics = _grouped_metrics(shared_all, ("period",))
    return metrics, pd.DataFrame(cohort_records)


def _feature_change_correlations(frame: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for feature in FEATURES:
        values = pd.to_numeric(frame[feature], errors="coerce")
        pair = pd.DataFrame(
            {
                "feature": values,
                "actual_aqi_change": frame["actual_aqi_change"],
            }
        ).replace([np.inf, -np.inf], np.nan).dropna()
        records.append(
            {
                "feature": feature,
                "observations": len(pair),
                "missing_percent": float(values.isna().mean() * 100),
                "pearson_correlation_with_actual_aqi_change": (
                    float(pair["feature"].corr(pair["actual_aqi_change"]))
                    if len(pair) > 1
                    and pair["feature"].nunique() > 1
                    and pair["actual_aqi_change"].nunique() > 1
                    else None
                ),
                "spearman_correlation_with_actual_aqi_change": (
                    float(
                        pair["feature"].corr(
                            pair["actual_aqi_change"],
                            method="spearman",
                        )
                    )
                    if len(pair) > 1
                    and pair["feature"].nunique() > 1
                    and pair["actual_aqi_change"].nunique() > 1
                    else None
                ),
                "interpretation": (
                    "Retrospective association only; this does not establish "
                    "causal influence or predictive value."
                ),
            }
        )
    return pd.DataFrame(records).sort_values(
        "spearman_correlation_with_actual_aqi_change",
        key=lambda values: values.abs(),
        ascending=False,
        na_position="last",
        ignore_index=True,
    )


def _paired_comparison(
    frame: pd.DataFrame,
    group_columns: Sequence[str],
) -> pd.DataFrame:
    usable = frame.loc[frame[CURRENT_AQI].notna()].copy()
    index_columns = list(dict.fromkeys([*group_columns, *KEYS]))
    xgb = usable.loc[
        usable["model"].eq("tuned_xgboost"),
        [*index_columns, "absolute_error", ACTUAL],
    ].rename(
        columns={
            "absolute_error": "xgboost_absolute_error",
            ACTUAL: "xgboost_actual",
        }
    )
    persistence = usable.loc[
        usable["model"].eq("persistence"),
        [*index_columns, "absolute_error", ACTUAL],
    ].rename(
        columns={
            "absolute_error": "persistence_absolute_error",
            ACTUAL: "persistence_actual",
        }
    )
    if xgb.empty or persistence.empty:
        return pd.DataFrame()
    comparison = xgb.merge(
        persistence,
        on=index_columns,
        how="inner",
        validate="one_to_one",
    )
    if not np.allclose(
        comparison["xgboost_actual"].to_numpy(dtype="float64"),
        comparison["persistence_actual"].to_numpy(dtype="float64"),
        rtol=1e-10,
        atol=1e-10,
        equal_nan=True,
    ):
        raise ValueError("Persistence and tuned XGBoost actual AQI values differ.")
    delta_column = "abs_error_difference_xgb_minus_persistence"
    comparison[delta_column] = (
        comparison["xgboost_absolute_error"]
        - comparison["persistence_absolute_error"]
    )
    group_columns = list(group_columns)
    records = []
    for group_values, group in comparison.groupby(
        group_columns, dropna=False, sort=True
    ):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)
        difference = group[delta_column].to_numpy(dtype="float64")
        records.append(
            {
                **dict(zip(group_columns, group_values, strict=True)),
                "paired_observations": len(group),
                "xgboost_lower_absolute_error": int((difference < -1e-12).sum()),
                "persistence_lower_absolute_error": int(
                    (difference > 1e-12).sum()
                ),
                "ties_within_1e-12": int((np.abs(difference) <= 1e-12).sum()),
                "mean_xgboost_minus_persistence_absolute_error": (
                    float(difference.mean()) if len(difference) else None
                ),
            }
        )
    return pd.DataFrame(records)


def _source_pollutant_quality(
    hourly: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object], pd.DataFrame]:
    frame = hourly.copy()
    frame["station_id"] = frame["station_id"].astype("string")
    frame["local_date"] = frame["timestamp"].dt.normalize()
    frame = frame.loc[
        frame["timestamp"].le(frame["local_date"] + DAILY_CUTOFF)
        & frame["local_date"].dt.year.between(2018, 2024)
    ].copy()
    for column in POLLUTANT_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["year"] = frame["local_date"].dt.year
    records: list[dict[str, object]] = []
    station_day_stats: dict[str, object] = {}
    source_days = frame.groupby(["station_id", "local_date"], sort=False)
    for year, year_frame in frame.groupby("year", sort=True):
        for pollutant in POLLUTANT_COLUMNS:
            values = year_frame[pollutant]
            numeric = values.to_numpy(dtype="float64", na_value=np.nan)
            valid = np.isfinite(numeric) & (numeric >= 0)
            records.append(
                {
                    "year": int(year),
                    "pollutant": pollutant,
                    "hourly_rows": len(year_frame),
                    "missing_or_invalid_rows": int((~valid).sum()),
                    "missing_or_invalid_percent": (
                        float((~valid).mean() * 100) if len(values) else None
                    ),
                    "valid_nonnegative_rows": int(valid.sum()),
                    "negative_rows": int((np.isfinite(numeric) & (numeric < 0)).sum()),
                }
            )
    per_station_day = source_days.agg(
        station_hour_rows=("timestamp", "count")
    ).reset_index()
    valid_hour_records = []
    for pollutant in POLLUTANT_COLUMNS:
        valid = np.isfinite(frame[pollutant]) & frame[pollutant].ge(0)
        per = (
            frame.assign(_valid=valid)
            .groupby(["station_id", "local_date"], sort=False)["_valid"]
            .sum()
            .rename(f"{pollutant}_valid_hours")
            .reset_index()
        )
        valid_hour_records.append(per)
    for per in valid_hour_records:
        per_station_day = per_station_day.merge(
            per,
            on=["station_id", "local_date"],
            how="left",
            validate="one_to_one",
        )
    count_columns = [
        f"{pollutant}_valid_hours" for pollutant in POLLUTANT_COLUMNS
    ]
    per_station_day["pollutants_with_16_valid_hours"] = per_station_day[
        count_columns
    ].ge(MINIMUM_24H_DATA_HOURS).sum(axis=1)
    per_station_day["particulate_with_16_valid_hours"] = (
        per_station_day["PM2.5 (µg/m³)_valid_hours"].ge(MINIMUM_24H_DATA_HOURS)
        | per_station_day["PM10 (µg/m³)_valid_hours"].ge(MINIMUM_24H_DATA_HOURS)
    )
    per_station_day["meets_three_pollutant_availability_rule"] = (
        per_station_day["pollutants_with_16_valid_hours"].ge(3)
        & per_station_day["particulate_with_16_valid_hours"]
    )
    station_day_stats = {
        "hourly_station_date_rows": len(per_station_day),
        "station_days_with_any_hourly_record": int(len(per_station_day)),
        "station_days_with_at_least_16_rows": int(
            per_station_day["station_hour_rows"].ge(MINIMUM_24H_DATA_HOURS).sum()
        ),
        "station_days_with_at_least_3_pollutants_having_16_valid_measurements_and_particulate": int(
            per_station_day["meets_three_pollutant_availability_rule"].sum()
        ),
        "station_days_with_fewer_than_16_rows": int(
            per_station_day["station_hour_rows"].lt(MINIMUM_24H_DATA_HOURS).sum()
        ),
        "station_count": int(per_station_day["station_id"].nunique()),
        "yearly_station_day_counts": {
            str(year): int(group[["station_id", "local_date"]].drop_duplicates().shape[0])
            for year, group in frame.groupby(frame["local_date"].dt.year, sort=True)
        },
    }
    return pd.DataFrame(records), station_day_stats, per_station_day


def _source_availability_changes(
    predictions: pd.DataFrame,
    station_day: pd.DataFrame,
) -> pd.DataFrame:
    tuned = predictions.loc[
        predictions["model"].eq("tuned_xgboost")
        & predictions["date"].dt.year.between(2021, 2024)
    ].copy()
    hourly_columns = [
        f"{pollutant}_valid_hours" for pollutant in POLLUTANT_COLUMNS
    ]
    availability_columns = [
        "station_id",
        "local_date",
        "station_hour_rows",
        *hourly_columns,
        "pollutants_with_16_valid_hours",
        "meets_three_pollutant_availability_rule",
    ]
    origins = station_day.loc[:, availability_columns].rename(
        columns={
            "local_date": "date",
            "station_hour_rows": "origin_hourly_rows",
            "pollutants_with_16_valid_hours": "origin_pollutants_with_16_hours",
            "meets_three_pollutant_availability_rule": "origin_meets_availability_rule",
            **{
                column: f"origin_{column}"
                for column in hourly_columns
            },
        }
    )
    targets = station_day.loc[:, availability_columns].rename(
        columns={
            "local_date": "target_date",
            "station_hour_rows": "target_hourly_rows",
            "pollutants_with_16_valid_hours": "target_pollutants_with_16_hours",
            "meets_three_pollutant_availability_rule": "target_meets_availability_rule",
            **{
                column: f"target_{column}"
                for column in hourly_columns
            },
        }
    )
    result = tuned.merge(
        origins,
        on=["station_id", "date"],
        how="left",
        validate="one_to_one",
    ).merge(
        targets,
        on=["station_id", "target_date"],
        how="left",
        validate="one_to_one",
    )
    result["pollutant_availability_count_change"] = (
        result["target_pollutants_with_16_hours"]
        - result["origin_pollutants_with_16_hours"]
    )
    result["pollutant_availability_change"] = np.select(
        [
            result["pollutant_availability_count_change"].lt(0),
            result["pollutant_availability_count_change"].gt(0),
            result["pollutant_availability_count_change"].eq(0),
            result["target_hourly_rows"].isna()
            & result["target_date"].dt.year.gt(2024),
        ],
        [
            "fewer_target_day_pollutants",
            "more_target_day_pollutants",
            "same_count",
            "2025_boundary_target_not_loaded",
        ],
        default="target_source_day_missing",
    )
    result["prediction_error"] = result[PREDICTION] - result[ACTUAL]
    return result


def _archive_lead_column_check(
    archive_path: Path | None,
    *,
    years: range = range(2018, 2025),
) -> dict[str, object]:
    if archive_path is None:
        return {
            "archive_checked": False,
            "archive_path": None,
            "pb_or_lead_header_found": None,
        }
    if not Path(archive_path).is_file():
        raise FileNotFoundError(f"Raw archive not found: {archive_path}")
    year_strings = {str(year) for year in years}
    inspected = 0
    matches: list[dict[str, object]] = []
    with ZipFile(archive_path) as archive:
        for name in archive.namelist():
            if not name.lower().endswith(".csv") or Path(name).parts[0] not in year_strings:
                continue
            with archive.open(name) as stream:
                header = next(csv.reader([stream.readline(20_000).decode("utf-8-sig", errors="replace")]))
            inspected += 1
            lead_columns = [
                column
                for column in header
                if re.match(r"^\s*pb(?:\s|\(|$)", column, flags=re.IGNORECASE)
                or "lead" in column.casefold()
            ]
            if lead_columns:
                matches.append({"member": name, "columns": lead_columns})
    return {
        "archive_checked": True,
        "archive_path": str(archive_path),
        "csv_headers_inspected_2018_2024": inspected,
        "pb_or_lead_header_found": bool(matches),
        "members_with_pb_or_lead_columns": matches,
        "processed_hourly_dataset_has_pb_column": False,
        "interpretation": (
            "Pb is absent from the inspected raw and processed schemas. Pb is not "
            "one of the seven pollutants in this project's implemented CPCB AQI "
            "formula; its absence therefore does not alter this AQI target, but "
            "prevents a separate lead exposure audit."
        ),
    }


def _source_target_audit(
    daily: pd.DataFrame,
    hourly: pd.DataFrame,
    predictions: pd.DataFrame,
    archive_path: Path | None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    daily = daily.copy()
    daily["station_id"] = daily["station_id"].astype("string")
    daily["aqi"] = pd.to_numeric(daily["aqi"], errors="coerce")
    daily["valid_pollutant_count"] = pd.to_numeric(
        daily["valid_pollutant_count"], errors="coerce"
    )
    daily["calculation_timestamp"] = _parse_ist_dates(daily["calculation_timestamp"])
    cutoff = daily["date"] + DAILY_CUTOFF
    within_cutoff = daily["calculation_timestamp"].le(cutoff)
    daily_keys = (
        daily.loc[daily["date"].dt.year.between(2018, 2024), ["station_id", "date"]]
        .assign(station_id=lambda frame: frame["station_id"].astype("string"))
        .drop_duplicates()
    )
    hourly_keys = (
        hourly.loc[:, ["station_id", "timestamp"]]
        .assign(
            station_id=lambda frame: frame["station_id"].astype("string"),
            date=lambda frame: frame["timestamp"].dt.normalize(),
        )
        .loc[:, ["station_id", "date"]]
        .drop_duplicates()
    )
    daily_hourly_join = daily_keys.merge(
        hourly_keys,
        on=["station_id", "date"],
        how="outer",
        indicator=True,
        validate="one_to_one",
    )
    source = daily.loc[
        :, ["station_id", "date", "aqi", "dominant_pollutant", "valid_pollutant_count", "aqi_status", "calculation_timestamp",
            *(str(definition["sub_index_column"]) for definition in POLLUTANTS.values())]
    ]
    severe = predictions.loc[
        predictions["model"].eq("tuned_xgboost")
        & predictions[ACTUAL].map(classify_aqi).eq("Severe")
    ].copy()
    severe["target_date"] = severe["date"] + pd.Timedelta(days=1)
    severe = severe.loc[severe["target_date"].dt.year.between(2021, 2024)].copy()
    severe["prediction_error"] = severe[PREDICTION] - severe[ACTUAL]
    severe_source = severe.merge(
        source,
        left_on=["station_id", "target_date"],
        right_on=["station_id", "date"],
        how="left",
        validate="one_to_one",
        suffixes=("", "_source"),
    )
    source_match = np.isclose(
        severe_source[ACTUAL].to_numpy(dtype="float64"),
        severe_source["aqi"].to_numpy(dtype="float64"),
        rtol=1e-10,
        atol=1e-10,
        equal_nan=True,
    )
    report = {
        "daily_aqi_source_rows_2018_2024_plus_2024_target_boundary": len(daily),
        "daily_aqi_status_counts": {
            str(key): int(value)
            for key, value in daily["aqi_status"].value_counts(dropna=False).items()
        },
        "daily_calculation_timestamps_at_or_before_23_00_ist": int(within_cutoff.sum()),
        "daily_calculation_timestamps_after_23_00_ist": int((~within_cutoff).sum()),
        "daily_source_station_count": int(daily["station_id"].nunique()),
        "station_date_coverage_comparison_2018_2024": {
            "daily_aqi_station_dates": len(daily_keys),
            "hourly_observation_station_dates": len(hourly_keys),
            "station_dates_in_both": int(daily_hourly_join["_merge"].eq("both").sum()),
            "daily_aqi_dates_without_hourly_rows": int(
                daily_hourly_join["_merge"].eq("left_only").sum()
            ),
            "hourly_dates_without_daily_aqi_row": int(
                daily_hourly_join["_merge"].eq("right_only").sum()
            ),
            "duplicate_hourly_station_timestamps": int(
                hourly.duplicated(["station_id", "timestamp"]).sum()
            ),
        },
        "severe_tuned_predictions_checked_against_daily_source": len(severe_source),
        "severe_target_aqi_source_match_count": int(source_match.sum()),
        "severe_target_aqi_source_mismatch_count": int((~source_match).sum()),
        "severe_target_dominant_pollutant_counts": {
            str(key): int(value)
            for key, value in severe_source["dominant_pollutant"].value_counts(
                dropna=False
            ).items()
        },
        "severe_target_valid_pollutant_count_distribution": {
            str(key): int(value)
            for key, value in severe_source["valid_pollutant_count"].value_counts(
                dropna=False
            ).sort_index().items()
        },
        "source_date_semantics": (
            "Daily source rows refer to target calendar date D+1; this is "
            "retrospective target validation only and is never joined into predictors."
        ),
        "pb_source_check": _archive_lead_column_check(archive_path),
    }
    source_features = [
        "station_id",
        "date",
        "aqi",
        "dominant_pollutant",
        "valid_pollutant_count",
        "aqi_status",
        "calculation_timestamp",
        *(str(definition["sub_index_column"]) for definition in POLLUTANTS.values()),
    ]
    severe_source_rows = severe_source.loc[
        :,
        [
            "station_id",
            "date",
            "target_date",
            ACTUAL,
            PREDICTION,
            CURRENT_AQI,
            "prediction_error",
            *[column for column in source_features if column not in ("station_id", "date")],
        ],
    ].rename(
        columns={
            "date": "forecast_origin_date",
            "aqi": "source_target_aqi",
        }
    )
    return severe_source_rows, report


def _importance_review(
    xgb_importance: dict[str, object],
    rf_importance: dict[str, object],
    rf_results: dict[str, object],
    experimental_evaluation: dict[str, object],
) -> dict[str, object]:
    xgb_features = xgb_importance.get("features", [])
    rf_features = rf_importance.get("features", [])
    rf_result_features = rf_results.get("top_10_feature_importances", [])
    experimental_importance = (
        experimental_evaluation.get("experimental_feature_importance", {})
    )
    zero_only_report = bool(rf_features) and all(
        float(item.get("importance", np.nan)) == 0.0
        for item in rf_features
        if isinstance(item, dict)
    )
    result_nonzero = any(
        float(item.get("importance", 0.0)) > 0.0
        for item in rf_result_features
        if isinstance(item, dict)
    )
    return {
        "existing_baseline_xgboost_importance": {
            "model_scope": "Existing fixed XGBoost; original 20 predictors, not tuned 41-feature model.",
            "importance_type": xgb_importance.get("importance_type"),
            "top_features": xgb_features[:10],
            "causal_interpretation": False,
        },
        "existing_random_forest_importance_consistency": {
            "standalone_importance_feature_count": len(rf_features),
            "standalone_report_all_zero": zero_only_report,
            "random_forest_results_top10_contains_nonzero": result_nonzero,
            "linked_report_path": rf_results.get("feature_importance_report"),
            "finding": (
                "The dedicated Random Forest importance JSON is all zero while "
                "random_forest_results.json records non-zero top-10 importances. "
                "Treat the standalone file as inconsistent/stale and do not use it "
                "to infer feature behavior."
                if zero_only_report and result_nonzero
                else "No zero/non-zero inconsistency was detected in the saved reports."
            ),
            "causal_interpretation": False,
        },
        "prior_experimental_feature_study": {
            "training_period": experimental_evaluation.get("training_period"),
            "validation_period": experimental_evaluation.get("validation_period"),
            "random_forest_validation": experimental_evaluation.get(
                "models", {}
            ).get("random_forest", {}).get("validation", {}),
            "experimental_feature_importance": experimental_importance.get(
                "random_forest", {}
            ).get("experimental", []),
            "causal_interpretation": False,
        },
        "tuned_xgboost_importance_by_fold": {
            "available": False,
            "reason": (
                "No selected/fold-fitted XGBoost model artifacts or per-fold "
                "importance reports were saved. This diagnostic intentionally "
                "does not fit or re-train models to create them."
            ),
        },
    }


def _audit_findings(
    *,
    severe_report: dict[str, object],
    change_table: pd.DataFrame,
    source_report: dict[str, object],
    distributions: pd.DataFrame,
    station_table: pd.DataFrame,
    importance_report: dict[str, object],
    leakage: dict[str, object],
) -> dict[str, list[dict[str, object]]]:
    findings: list[dict[str, object]] = []
    severe_all_500 = bool(severe_report.get("all_severe_targets_equal_500"))
    findings.append(
        {
            "id": "severe-aqi-upper-cap",
            "classification": "confirmed data/target-construction limitation",
            "finding": (
                (
                    "Every audited Severe target is at the AQI 500 cap; the label "
                    "cannot distinguish concentrations above pollutant Severe breakpoints."
                )
                if severe_all_500
                else (
                    "Severe AQI values include values at the 500 cap; the capped "
                    "label cannot distinguish concentrations above pollutant "
                    "Severe breakpoints."
                )
            ),
            "evidence": severe_report.get("actual_aqi_distribution_by_year", {}),
            "severity": "high",
            "affected_observations": severe_report.get("total_severe_observations", 0),
            "fixability": (
                "Not fixable while using CPCB AQI as a capped 0–500 target; a "
                "separate pollutant-concentration or exceedance target would be a "
                "different task."
            ),
            "recommended_next_experiment": (
                "Evaluate a secondary, clearly labeled extreme-pollution target "
                "alongside capped AQI, using only origin-available predictors and "
                "chronological validation."
            ),
            "leakage_risk_if_addressed": (
                "High if target-day concentrations are mistakenly added as predictors; "
                "low if only the outcome definition changes."
            ),
            "confirmed": severe_all_500,
        }
    )
    if not change_table.empty:
        positive = change_table.loc[
            change_table["model"].eq("tuned_xgboost")
            & change_table["aqi_change_range"].isin(("(100,150]", ">150"))
        ]
        findings.append(
            {
                "id": "large-next-day-aqi-changes",
                "classification": "confirmed modelling weakness; cause not established",
                "finding": (
                    "Forecast errors and persistence-relative performance vary "
                    "substantially by realized next-day AQI change; a retrospective "
                    "association cannot prove that the jump was unknowable at origin."
                ),
                "evidence": positive.to_dict("records"),
                "severity": "high",
                "affected_observations": int(positive["observations"].sum())
                if "observations" in positive
                else None,
                "fixability": "Partially testable, not established by this audit.",
                "recommended_next_experiment": (
                    "Stratify a future chronological experiment by origin AQI and "
                    "change regime; evaluate forecasts of the change separately "
                    "without using target-day measurements as predictors."
                ),
                "leakage_risk_if_addressed": (
                    "High if realized target-day pollutant readings enter features; "
                    "low if change remains an evaluation-only outcome."
                ),
                "confirmed": True,
            }
        )
    findings.extend(
        [
            {
                "id": "severe-event-underprediction",
                "classification": "confirmed modelling weakness",
                "finding": (
                    "Tuned XGBoost underpredicts nearly all Severe observations; "
                    "persistence has materially lower Severe-event MAE in the "
                    "saved chronological folds and 2024 validation cohort."
                ),
                "evidence": {
                    "severe_observations": severe_report.get(
                        "total_severe_observations"
                    ),
                    "underprediction_rate_percent": severe_report.get(
                        "severe_prediction_underprediction_frequency_percent"
                    ),
                    "by_year_and_model": severe_report.get(
                        "prediction_distribution_and_error_by_model_year", []
                    ),
                },
                "severity": "high",
                "affected_observations": severe_report.get(
                    "total_severe_observations", 0
                ),
                "fixability": (
                    "Potentially addressable, but this audit does not select or "
                    "fit any changes."
                ),
                "recommended_next_experiment": (
                    "Pre-register an event-focused diagnostic alongside overall "
                    "MAE, with separate cohorts for high-origin AQI and sharp "
                    "increases; preserve chronological validation and compare "
                    "against persistence."
                ),
                "leakage_risk_if_addressed": (
                    "High if realized target categories or target-day measurements "
                    "are fed into predictors; moderate if thresholds are chosen "
                    "after inspecting held-out years."
                ),
                "confirmed": True,
            },
            {
                "id": "current-day-feature-availability",
                "classification": "confirmed data-availability limitation",
                "finding": (
                    "Current-day AQI is missing for a subset of otherwise valid "
                    "targets, so persistence and strict shared comparisons have "
                    "lower coverage than XGBoost."
                ),
                "evidence": {
                    "cv_persistence_rows_missing": leakage.get(
                        "cv_rows_without_current_aqi", None
                    ),
                    "2024_persistence_rows_missing": leakage.get(
                        "2024_rows_without_current_aqi", None
                    ),
                },
                "severity": "medium",
                "affected_observations": None,
                "fixability": "No imputation was applied; availability requires source data.",
                "recommended_next_experiment": (
                    "Continue reporting full-target metrics separately from "
                    "persistence-eligible shared cohorts; audit source collection gaps."
                ),
                "leakage_risk_if_addressed": (
                    "High if future AQI is used to fill the missing origin AQI."
                ),
                "confirmed": True,
            },
            {
                "id": "missing-next-day-target-rows",
                "classification": "confirmed data-quality limitation",
                "finding": (
                    "Some station/origin rows have no valid exact next-calendar-day "
                    "AQI target and are excluded from supervised evaluation."
                ),
                "evidence": source_report.get("target_coverage", []),
                "severity": "medium",
                "affected_observations": sum(
                    int(partition.get("missing_next_day_targets", 0))
                    for partition in source_report.get("target_coverage", [])
                ),
                "fixability": (
                    "Only recoverable if valid source observations exist; target "
                    "values were not imputed."
                ),
                "recommended_next_experiment": (
                    "Continue reporting valid-target denominators and monitor "
                    "missingness by station and year; do not infer missing labels."
                ),
                "leakage_risk_if_addressed": (
                    "High if target values are filled from later observations or "
                    "interpolated across the forecast horizon."
                ),
                "confirmed": True,
            },
            {
                "id": "lead-not-in-source-schema",
                "classification": "confirmed data-quality limitation",
                "finding": (
                    "No Pb/lead measurement column appears in the processed hourly "
                    "schema or the inspected 2018–2024 raw CSV headers; this blocks "
                    "a separate lead-exposure analysis but is not a missing input "
                    "to the implemented seven-pollutant CPCB AQI."
                ),
                "evidence": source_report.get("pb_source_check", {}),
                "severity": "low",
                "affected_observations": source_report.get(
                    "pb_source_check", {}
                ).get("csv_headers_inspected_2018_2024"),
                "fixability": "Requires a source that actually measures Pb.",
                "recommended_next_experiment": (
                    "Do not add Pb to the current AQI formula; acquire a separately "
                    "validated lead dataset only if lead exposure is in scope."
                ),
                "leakage_risk_if_addressed": (
                    "None for this next-day AQI diagnostic; a new predictor would "
                    "need a demonstrated 23:00 origin-time availability contract."
                ),
                "confirmed": True,
            },
            {
                "id": "saved-random-forest-importance-mismatch",
                "classification": "confirmed reporting inconsistency",
                "finding": importance_report[
                    "existing_random_forest_importance_consistency"
                ]["finding"],
                "evidence": importance_report[
                    "existing_random_forest_importance_consistency"
                ],
                "severity": "medium",
                "affected_observations": None,
                "fixability": (
                    "Requires regeneration from the exact fitted model artifact; "
                    "no model was re-fit for this investigation."
                ),
                "recommended_next_experiment": (
                    "Persist a versioned fitted estimator and produce importance "
                    "reports from that same estimator and feature order."
                ),
                "leakage_risk_if_addressed": (
                    "Low when the already-selected training-only model is used; "
                    "importance must not be used for validation-period feature selection."
                ),
                "confirmed": importance_report[
                    "existing_random_forest_importance_consistency"
                ]["standalone_report_all_zero"]
                and importance_report[
                    "existing_random_forest_importance_consistency"
                ]["random_forest_results_top10_contains_nonzero"],
            },
        ]
    )
    return {
        "confirmed_implementation_bugs": [],
        "confirmed_data_quality_or_target_limitations": [
            finding
            for finding in findings
            if finding["classification"]
            in {
                "confirmed data/target-construction limitation",
                "confirmed data-availability limitation",
                "confirmed data-quality limitation",
            }
        ],
        "confirmed_modelling_or_reporting_weaknesses": [
            finding
            for finding in findings
            if finding["classification"]
            in {
                "confirmed modelling weakness; cause not established",
                "confirmed reporting inconsistency",
            }
        ],
        "hypotheses_requiring_further_experiments": [
            {
                "id": "missing-pollutant-coverage",
                "classification": "hypothesis",
                "finding": (
                    "Reduced pollutant availability may be associated with larger "
                    "errors for some stations or event types; group comparisons do "
                    "not establish causality."
                ),
                "evidence": source_report.get("annual_pollutant_measurement_quality", []),
                "severity": "medium",
                "affected_observations": None,
                "fixability": "Requires improved monitoring/source completeness or robust handling.",
                "recommended_next_experiment": (
                    "Evaluate error by origin feature-missingness and pollutant "
                    "availability groups with station/date-matched predictions."
                ),
                "leakage_risk_if_addressed": (
                    "Low for availability audits; high if target-day availability "
                    "or measurements are used to form origin predictors."
                ),
                "confirmed": False,
            },
            {
                "id": "seasonal-or-station-regime",
                "classification": "hypothesis",
                "finding": (
                    "Station and target-month performance differences may reflect "
                    "different pollution regimes or data availability; no causal "
                    "explanation is established."
                ),
                "evidence": (
                    station_table.sort_values("mae", ascending=False)
                    .head(20)
                    .to_dict("records")
                ),
                "severity": "medium",
                "affected_observations": None,
                "fixability": "Requires future, pre-registered subgroup evaluation.",
                "recommended_next_experiment": (
                    "Report station/month cohorts with uncertainty and compare "
                    "against persistence before considering station-aware or "
                    "seasonal modeling."
                ),
                "leakage_risk_if_addressed": (
                    "High if station/month groups are chosen after examining "
                    "future test outcomes."
                ),
                "confirmed": False,
            },
        ],
        "distribution_differences": distributions.to_dict("records"),
    }


def _plot_diagnostics(
    *,
    train: pd.DataFrame,
    evaluation: pd.DataFrame,
    enriched: pd.DataFrame,
    output_directory: Path,
) -> list[str]:
    plot_directory = output_directory / "plots"
    plot_directory.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []

    figure, axis = plt.subplots(figsize=(8, 5))
    axis.hist(
        train[TARGET_COLUMN].dropna(),
        bins=np.arange(0, 526, 25),
        alpha=0.55,
        density=True,
        label="Training 2018–2023",
    )
    axis.hist(
        evaluation[TARGET_COLUMN].dropna(),
        bins=np.arange(0, 526, 25),
        alpha=0.55,
        density=True,
        label="Evaluation 2021–2024",
    )
    axis.set(title="Next-day AQI distribution", xlabel="AQI", ylabel="Density")
    axis.legend()
    figure.tight_layout()
    path = plot_directory / "target_distribution_train_vs_eval.png"
    figure.savefig(path, dpi=140)
    plt.close(figure)
    paths.append(str(path))

    severe = enriched.loc[
        enriched["model"].eq("tuned_xgboost")
        & enriched["aqi_category"].eq("Severe")
        & enriched[CURRENT_AQI].notna()
    ]
    if not severe.empty:
        order = list(ORIGIN_LABELS)
        values = [
            severe.loc[severe["origin_aqi_range"].eq(label), "prediction_error"].to_numpy()
            for label in order
        ]
        figure, axis = plt.subplots(figsize=(9, 5))
        nonempty = [(label, data) for label, data in zip(order, values, strict=True) if len(data)]
        if nonempty:
            axis.boxplot(
                [data for _, data in nonempty],
                tick_labels=[label for label, _ in nonempty],
                showfliers=False,
            )
        axis.axhline(0, color="black", linewidth=1)
        axis.set(
            title="Tuned XGBoost Severe-event signed error by origin AQI",
            xlabel="Forecast-origin AQI band",
            ylabel="Prediction error (prediction − actual)",
        )
        figure.tight_layout()
        path = plot_directory / "severe_error_by_origin_aqi.png"
        figure.savefig(path, dpi=140)
        plt.close(figure)
        paths.append(str(path))

    matched = enriched.loc[
        enriched[CURRENT_AQI].notna()
        & enriched["aqi_change_range"].notna()
        & enriched["model"].isin(("tuned_xgboost", "persistence"))
    ]
    if not matched.empty:
        means = matched.groupby(
            ["aqi_change_range", "model"], observed=False
        )["absolute_error"].mean().unstack()
        figure, axis = plt.subplots(figsize=(10, 5))
        means.plot(kind="bar", ax=axis)
        axis.set(
            title="Matched-cohort MAE by realized next-day AQI change",
            xlabel="Actual target AQI − origin-day AQI",
            ylabel="MAE (AQI points)",
        )
        axis.tick_params(axis="x", rotation=25)
        figure.tight_layout()
        path = plot_directory / "mae_by_aqi_change_and_persistence.png"
        figure.savefig(path, dpi=140)
        plt.close(figure)
        paths.append(str(path))

    return paths


def _write_atomically(path: Path, writer: Callable[[Path], None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        writer(temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if value is pd.NA:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def _write_json(report: dict[str, object], path: Path) -> None:
    def writer(temporary: Path) -> None:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(_json_safe(report), stream, indent=2, allow_nan=False)
            stream.write("\n")

    _write_atomically(path, writer)


def _assert_no_output_overwrite(paths: Sequence[Path]) -> None:
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing root-cause artifacts: "
            + ", ".join(existing)
        )


def run_root_cause_analysis(
    *,
    experimental_dataset_path: Path = DEFAULT_EXPERIMENTAL_DATASET,
    daily_aqi_path: Path = DEFAULT_DAILY_AQI,
    hourly_path: Path = DEFAULT_HOURLY,
    raw_archive_path: Path | None = DEFAULT_RAW_ARCHIVE,
    cv_comparison_path: Path = DEFAULT_CV_PREDICTIONS,
    selected_oof_path: Path = DEFAULT_SELECTED_OOF,
    tuning_report_path: Path = DEFAULT_TUNING_REPORT,
    tuned_2024_path: Path = DEFAULT_TUNED_2024,
    fixed_xgb_2024_path: Path = DEFAULT_FIXED_XGBOOST_2024,
    baseline_rf_2024_path: Path = DEFAULT_RF_2024,
    linear_2024_path: Path = DEFAULT_LINEAR_2024,
    baseline_2024_path: Path = DEFAULT_BASELINE_2024,
    aqi_report_path: Path = DEFAULT_AQI_REPORT,
    feature_report_path: Path = DEFAULT_FEATURE_REPORT,
    experimental_feature_report_path: Path = DEFAULT_EXPERIMENTAL_FEATURE_REPORT,
    feature_evaluation_path: Path = DEFAULT_FEATURE_EVALUATION,
    error_analysis_path: Path = DEFAULT_ERROR_ANALYSIS,
    rf_results_path: Path = DEFAULT_RF_RESULTS,
    xgb_importance_path: Path = DEFAULT_XGB_IMPORTANCE,
    rf_importance_path: Path = DEFAULT_RF_IMPORTANCE,
    report_path: Path = DEFAULT_REPORT,
    diagnostics_directory: Path = DEFAULT_DIAGNOSTICS,
) -> dict[str, object]:
    """Create separate diagnostics using only saved data, models' predictions, and reports."""
    _assert_no_output_overwrite([Path(report_path), Path(diagnostics_directory)])
    tuning_report = _read_json(Path(tuning_report_path))
    aqi_report = _read_json(Path(aqi_report_path))
    feature_report = _read_json(Path(feature_report_path))
    experimental_feature_report = _read_json(Path(experimental_feature_report_path))
    feature_evaluation = _read_json(Path(feature_evaluation_path))
    existing_error_analysis = _read_json(Path(error_analysis_path))
    rf_results = _read_json(Path(rf_results_path))
    xgb_importance = _read_json(Path(xgb_importance_path))
    rf_importance = _read_json(Path(rf_importance_path))
    if len(FEATURES) != 41 or tuning_report.get("feature_set", {}).get(
        "ordered_features"
    ) != list(FEATURES):
        raise ValueError("Current predictor order differs from tuned XGBoost's 41 features.")

    data = _load_experimental_dataset(Path(experimental_dataset_path))
    target_coverage = _target_coverage_table(data)
    finite_data = data.loc[np.isfinite(data[TARGET_COLUMN].to_numpy(dtype="float64"))].copy()
    training = finite_data.loc[finite_data["date"].dt.year.between(2018, 2023)].copy()
    evaluation = finite_data.loc[finite_data["date"].dt.year.between(2021, 2024)].copy()
    predictions = _load_prediction_inputs(
        comparison_csv=Path(cv_comparison_path),
        selected_oof_csv=Path(selected_oof_path),
        tuned_2024_path=Path(tuned_2024_path),
        fixed_xgb_2024_path=Path(fixed_xgb_2024_path),
        baseline_rf_2024_path=Path(baseline_rf_2024_path),
        linear_2024_path=Path(linear_2024_path),
        baseline_2024_path=Path(baseline_2024_path),
        selected_candidate_id=str(
            tuning_report.get("selected_candidate", {}).get("candidate_id")
        ),
    )
    if predictions["date"].dt.year.max() > 2024:
        raise ValueError("No 2025/2026 prediction rows may enter this investigation.")
    enriched = _attach_outcome_context(predictions, data)
    tuned = enriched.loc[enriched["model"].eq("tuned_xgboost")].copy()
    severe = tuned.loc[tuned["aqi_category"].eq("Severe")].copy()
    severe["origin_aqi_range"] = severe["origin_aqi_range"].fillna(
        "origin_aqi_missing"
    )
    severe_evaluation = enriched.loc[
        enriched["aqi_category"].eq("Severe")
        & enriched["period_year"].between(2021, 2024)
    ].copy()

    severe_year_station = _grouped_metrics(
        severe_evaluation,
        ("period_year", "station_id"),
    )
    severe_year_station = severe_year_station.rename(
        columns={"period_year": "target_year"}
    )
    severe_month = _grouped_metrics(
        severe_evaluation,
        ("period_year", "target_month"),
    )
    severe_origin_range = _grouped_metrics(
        severe_evaluation,
        ("period_year", "origin_aqi_range"),
    )
    severe_change_range = _grouped_metrics(
        severe_evaluation,
        ("period_year", "aqi_change_range"),
    )
    severe_actual_range = _grouped_metrics(
        severe_evaluation,
        ("period_year", "severe_actual_range"),
    )
    severe_by_model = _severe_model_summary(severe_evaluation)
    severe_actual_dist = (
        severe.groupby("period_year")[ACTUAL]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .reset_index()
        .rename(columns={"period_year": "year"})
    )
    all_severe_targets_500 = bool(
        not severe.empty and severe[ACTUAL].eq(500).all()
    )
    severe_report = {
        "total_severe_observations": len(severe),
        "severe_observations_by_target_year": {
            str(year): int(count)
            for year, count in severe.groupby("period_year").size().items()
        },
        "actual_aqi_distribution_by_year": severe_actual_dist.to_dict("records"),
        "actual_aqi_all_equals_500": all_severe_targets_500,
        "actual_aqi_value_counts": {
            str(key): int(value)
            for key, value in severe[ACTUAL].value_counts(dropna=False).items()
        },
        "prediction_distribution_and_error_by_model_year": severe_by_model.to_dict(
            "records"
        ),
        "error_by_station_and_year": severe_year_station.to_dict("records"),
        "error_by_target_month_and_year": severe_month.to_dict("records"),
        "error_by_origin_aqi_range_and_year": severe_origin_range.to_dict("records"),
        "error_by_realized_aqi_change_range_and_year": (
            severe_change_range.to_dict("records")
        ),
        "error_by_actual_aqi_range_within_severe": severe_actual_range.to_dict(
            "records"
        ),
        "largest_absolute_errors": severe.sort_values(
            "absolute_error", ascending=False
        ).head(30).loc[
            :,
            [
                "station_id",
                "date",
                "target_date",
                "period_year",
                ACTUAL,
                PREDICTION,
                "prediction_error",
                CURRENT_AQI,
                "actual_aqi_change",
                "aqi_change_range",
                "aqi_lag_1d",
                "aqi_lag_2d",
                "aqi_lag_3d",
                "aqi_lag_7d",
                "aqi_rolling_mean_3d",
                "aqi_rolling_mean_7d",
                "pm25_mean_origin_day",
                "pm10_mean_origin_day",
                "no2_mean_origin_day",
                "so2_mean_origin_day",
                "co_mean_origin_day",
                "ozone_mean_origin_day",
                "pm25_change_1d",
                "pm10_change_1d",
                "no2_change_1d",
                "so2_change_1d",
                "co_change_1d",
                "ozone_change_1d",
                "missing_feature_count",
            ],
        ].to_dict("records"),
        "severe_prediction_underprediction_frequency_percent": (
            float(severe["underpredicts_target"].mean() * 100)
            if len(severe)
            else None
        ),
        "origin_day_already_severe_count": int(
            severe[CURRENT_AQI].gt(400).sum()
        ),
        "severe_events_with_origin_aqi_missing": int(severe[CURRENT_AQI].isna().sum()),
        "severe_events_from_origin_aqi_le_200": int(
            severe[CURRENT_AQI].le(200).sum()
        ),
        "severe_events_with_realized_increase_over_100": int(
            severe["actual_aqi_change"].gt(100).sum()
        ),
        "interpretation": (
            "Origin AQI and realized target changes are retrospective diagnostic "
            "strata only; they are not used to change predictors or select models."
        ),
    }

    change_context = enriched.loc[enriched[CURRENT_AQI].notna()].copy()
    change_table = _grouped_metrics(
        change_context,
        ("period", "aqi_change_range"),
    )
    direction_rows = []
    for (period, model, change_range), group in change_context.groupby(
        ["period", "model", "aqi_change_range"], dropna=False, sort=True
    ):
        direction_rows.append(
            {
                "period": period,
                "model": model,
                "aqi_change_range": change_range,
                "observations": len(group),
                "direction_correct_count": int(group["direction_correct"].sum()),
                "direction_accuracy_percent": float(
                    group["direction_correct"].mean() * 100
                ),
                "change_magnitude_underprediction_count": int(
                    group["change_magnitude_underpredicted"].sum()
                ),
                "change_magnitude_underprediction_percent": float(
                    group["change_magnitude_underpredicted"].mean() * 100
                ),
                "change_magnitude_overprediction_count": int(
                    group["predicted_minus_actual_change_magnitude"].gt(0).sum()
                ),
                "change_magnitude_overprediction_percent": float(
                    group["predicted_minus_actual_change_magnitude"].gt(0).mean()
                    * 100
                ),
                "mean_predicted_minus_actual_change_magnitude": float(
                    group["predicted_minus_actual_change_magnitude"].mean()
                ),
                "mean_actual_change": float(group["actual_aqi_change"].mean()),
                "median_actual_change": float(group["actual_aqi_change"].median()),
                "mean_actual_change_percent": float(
                    group["actual_aqi_change_percent"].mean()
                ),
            }
        )
    change_diagnostics = pd.DataFrame(direction_rows)
    persistence_comparisons = {
        "aqi_category": _paired_comparison(
            change_context, ("period", "aqi_category")
        ),
        "station": _paired_comparison(change_context, ("period", "station_id")),
        "station_by_origin_year": _paired_comparison(
            change_context,
            ("origin_year", "station_id"),
        ),
        "target_month": _paired_comparison(
            change_context, ("period", "target_month")
        ),
        "aqi_change_range": _paired_comparison(
            change_context, ("period", "aqi_change_range")
        ),
        "origin_aqi_range": _paired_comparison(
            change_context, ("period", "origin_aqi_range")
        ),
        "missing_feature_group": _paired_comparison(
            change_context, ("period", "missing_feature_group")
        ),
        "so2_missingness": _paired_comparison(
            change_context, ("period", "so2_origin_missing")
        ),
    }
    change_summary = {
        "groups": change_table.to_dict("records"),
        "direction_and_magnitude": change_diagnostics.to_dict("records"),
        "relative_change_definition": (
            "(target AQI - origin-day AQI) / origin-day AQI * 100; undefined "
            "when origin AQI is missing or zero."
        ),
        "direction_definition": (
            "Compare the sign of predicted AQI change (prediction - origin AQI) "
            "with the sign of actual AQI change (target - origin AQI)."
        ),
        "sudden_increase_threshold": "Realized AQI increase >100 points; descriptive only.",
        "persistence_paired_comparisons": {
            name: table.to_dict("records")
            for name, table in persistence_comparisons.items()
        },
    }

    category_metrics = _grouped_metrics(enriched, ("period", "aqi_category"))
    station_metrics = _grouped_metrics(enriched, ("period", "station_id"))
    month_metrics = _grouped_metrics(enriched, ("period", "target_month"))
    missing_group_metrics = _grouped_metrics(
        change_context,
        ("period", "missing_feature_group"),
    )
    station_base = (
        evaluation.groupby("station_id", sort=True)
        .agg(
            evaluation_target_rows=(TARGET_COLUMN, "size"),
            evaluation_target_mean=(TARGET_COLUMN, "mean"),
            evaluation_target_median=(TARGET_COLUMN, "median"),
            evaluation_target_std=(TARGET_COLUMN, "std"),
        )
        .reset_index()
    )
    train_station = (
        training.groupby("station_id", sort=True)
        .agg(training_target_rows=(TARGET_COLUMN, "size"))
        .reset_index()
    )
    station_missingness = (
        evaluation.assign(
            mean_predictor_missing_percent=evaluation.loc[:, list(FEATURES)]
            .isna()
            .mean(axis=1)
            * 100
        )
        .groupby("station_id", sort=True)
        .agg(
            mean_predictor_missing_percent=("mean_predictor_missing_percent", "mean"),
            pm25_missing_percent=("pm25_mean_origin_day", lambda v: v.isna().mean() * 100),
            pm10_missing_percent=("pm10_mean_origin_day", lambda v: v.isna().mean() * 100),
            so2_missing_percent=("so2_mean_origin_day", lambda v: v.isna().mean() * 100),
            current_aqi_missing_percent=(CURRENT_AQI, lambda v: v.isna().mean() * 100),
            severe_target_count=(
                TARGET_COLUMN,
                lambda v: int(v.map(classify_aqi).eq("Severe").sum()),
            ),
        )
        .reset_index()
    )
    station_summary = (
        station_base.merge(train_station, on="station_id", how="outer")
        .merge(station_missingness, on="station_id", how="left")
        .merge(
            station_metrics.loc[
                :, ["period", "station_id", "model", "observations", "mae", "rmse",
                    "mean_signed_error", "underprediction_rate_percent"]
            ],
            on="station_id",
            how="left",
        )
    )
    evaluation_station_year = evaluation.assign(
        origin_year=evaluation["date"].dt.year,
        mean_predictor_missing_percent=(
            evaluation.loc[:, list(FEATURES)].isna().mean(axis=1) * 100
        ),
    )
    station_year_targets = (
        evaluation_station_year.assign(
            severe_target=lambda frame: frame[TARGET_COLUMN]
            .map(classify_aqi)
            .eq("Severe")
        )
        .groupby(["origin_year", "station_id"], sort=True)
        .agg(
            evaluation_target_rows=(TARGET_COLUMN, "size"),
            evaluation_target_mean=(TARGET_COLUMN, "mean"),
            evaluation_target_median=(TARGET_COLUMN, "median"),
            evaluation_target_std=(TARGET_COLUMN, "std"),
            severe_target_count=("severe_target", "sum"),
            severe_target_percent=("severe_target", lambda values: values.mean() * 100),
            mean_predictor_missing_percent=(
                "mean_predictor_missing_percent",
                "mean",
            ),
        )
        .reset_index()
    )
    station_year_metrics = _grouped_metrics(
        enriched,
        ("origin_year", "station_id"),
    )
    station_year_summary = (
        station_year_metrics.merge(
            station_year_targets,
            on=["origin_year", "station_id"],
            how="left",
            validate="many_to_one",
        )
        .merge(
            train_station,
            on="station_id",
            how="left",
            validate="many_to_one",
        )
        .merge(
            station_missingness.loc[
                :, ["station_id", "pm25_missing_percent", "pm10_missing_percent",
                    "so2_missing_percent", "current_aqi_missing_percent"]
            ],
            on="station_id",
            how="left",
            validate="many_to_one",
        )
    )
    station_persistence_consistency = persistence_comparisons[
        "station_by_origin_year"
    ]
    if not station_persistence_consistency.empty:
        station_persistence_consistency = station_persistence_consistency.assign(
            xgboost_lower_error_year=(
                station_persistence_consistency[
                    "mean_xgboost_minus_persistence_absolute_error"
                ]
                < 0
            ),
            persistence_lower_error_year=(
                station_persistence_consistency[
                    "mean_xgboost_minus_persistence_absolute_error"
                ]
                > 0
            ),
        )
        station_persistence_consistency = (
            station_persistence_consistency.groupby("station_id", sort=True)
            .agg(
                evaluated_years=("origin_year", "nunique"),
                xgboost_lower_error_years=("xgboost_lower_error_year", "sum"),
                persistence_lower_error_years=("persistence_lower_error_year", "sum"),
                mean_absolute_error_difference=(
                    "mean_xgboost_minus_persistence_absolute_error",
                    "mean",
                ),
            )
            .reset_index()
        )
        station_persistence_consistency["xgboost_worse_in_at_least_3_years"] = (
            station_persistence_consistency["persistence_lower_error_years"] >= 3
        )
        station_persistence_consistency = station_persistence_consistency.sort_values(
            ["persistence_lower_error_years", "mean_absolute_error_difference"],
            ascending=[False, False],
        )
    severe_underprediction_by_month = _grouped_metrics(
        severe_evaluation,
        ("period", "target_month"),
    )
    feature_distribution = _feature_distribution_table(training, evaluation)
    high_correlation = _correlation_pairs(training)
    feature_change_correlations = _feature_change_correlations(tuned)
    missingness_comparison = feature_distribution.pivot(
        index="feature",
        columns="period",
        values="missing_percent",
    ).reset_index()
    if {"training_2018_2023", "evaluation_2021_2024"}.issubset(
        missingness_comparison.columns
    ):
        missingness_comparison["missingness_change_percentage_points"] = (
            missingness_comparison["evaluation_2021_2024"]
            - missingness_comparison["training_2018_2023"]
        )
    feature_importance = _importance_review(
        xgb_importance,
        rf_importance,
        rf_results,
        feature_evaluation,
    )

    hourly_columns = ["station_id", "timestamp", *POLLUTANT_COLUMNS]
    hourly = _read_parquet_range(
        Path(hourly_path),
        date_column="timestamp",
        columns=hourly_columns,
        start="2018-01-01",
        end_exclusive="2025-01-01",
    )
    hourly_quality, hourly_station_day_summary, hourly_station_day = (
        _source_pollutant_quality(hourly)
    )
    availability_changes = _source_availability_changes(
        predictions,
        hourly_station_day,
    )
    availability_group = availability_changes.loc[
        :,
        [
            *KEYS,
            "pollutant_availability_change",
            "pollutant_availability_count_change",
        ],
    ]
    enriched = enriched.merge(
        availability_group,
        on=list(KEYS),
        how="left",
        validate="many_to_one",
    )
    change_context = enriched.loc[enriched[CURRENT_AQI].notna()].copy()
    persistence_comparisons["source_availability_change"] = _paired_comparison(
        change_context,
        ("period", "pollutant_availability_change"),
    )
    availability_error_metrics = _grouped_metrics(
        enriched,
        ("period", "pollutant_availability_change"),
    )
    change_summary["persistence_paired_comparisons"][
        "source_availability_change"
    ] = persistence_comparisons["source_availability_change"].to_dict("records")
    daily = _read_parquet_range(
        Path(daily_aqi_path),
        date_column="date",
        columns=DAILY_SOURCE_COLUMNS,
        start="2018-01-01",
        end_exclusive="2025-01-02",
    )
    severe_source_rows, source_report = _source_target_audit(
        daily,
        hourly,
        predictions,
        Path(raw_archive_path) if raw_archive_path is not None else None,
    )
    source_report["annual_pollutant_measurement_quality"] = (
        hourly_quality.to_dict("records")
    )
    source_report["target_coverage"] = target_coverage.to_dict("records")
    source_report["hourly_station_day_summary"] = hourly_station_day_summary
    source_report["hourly_read_scope"] = (
        "2018–2024 origin dates only; no 2025 or 2026 hourly observations."
    )
    source_report["origin_to_target_pollutant_availability_change"] = {
        "observations": len(availability_changes),
        "origin_hourly_station_dates_found": int(
            availability_changes["origin_hourly_rows"].notna().sum()
        ),
        "target_hourly_station_dates_found": int(
            availability_changes["target_hourly_rows"].notna().sum()
        ),
        "change_group_counts": {
            str(key): int(value)
            for key, value in availability_changes[
                "pollutant_availability_change"
            ].value_counts(dropna=False).items()
        },
        "metrics_by_source_availability_change": availability_error_metrics.to_dict(
            "records"
        ),
        "interpretation": (
            "Target-date hourly availability is used only as a retrospective "
            "quality grouping and never as an origin predictor."
        ),
    }

    # Verify all 2021–2024 valid targets against the exact station/target date in daily AQI.
    eval_targets = evaluation.loc[:, ["station_id", "date", TARGET_COLUMN]].copy()
    eval_targets["target_date"] = eval_targets["date"] + pd.Timedelta(days=1)
    daily_target_values = daily.loc[:, ["station_id", "date", "aqi"]].rename(
        columns={"date": "target_date", "aqi": "daily_source_aqi"}
    )
    target_join = eval_targets.merge(
        daily_target_values,
        on=["station_id", "target_date"],
        how="left",
        validate="one_to_one",
    )
    target_match = np.isclose(
        target_join[TARGET_COLUMN].to_numpy(dtype="float64"),
        target_join["daily_source_aqi"].to_numpy(dtype="float64"),
        rtol=1e-10,
        atol=1e-10,
        equal_nan=False,
    )
    source_report["evaluation_target_daily_aqi_match"] = {
        "observations_checked": len(target_join),
        "exact_station_target_date_matches": int(target_match.sum()),
        "mismatches": int((~target_match).sum()),
    }

    station_year_counts = (
        evaluation.assign(year=evaluation["date"].dt.year)
        .groupby(["station_id", "year"], sort=True)
        .size()
        .rename("valid_target_rows")
        .reset_index()
    )
    station_availability_wide = station_year_counts.pivot(
        index="station_id", columns="year", values="valid_target_rows"
    ).fillna(0).astype(int).reset_index()
    distribution_table, station_distribution, month_distribution, overlap_report = (
        _distribution_tables(data)
    )

    leakage_report = {
        "forecast_origin_date_semantics": (
            "Prediction date D is the origin; saved 2024 target_date is D+1."
        ),
        "prediction_target_date_checks": {
            "cv_rows_checked": int(predictions["period"].eq("cv").sum()),
            "2024_rows_checked": int(predictions["period"].eq("2024").sum()),
            "origin_plus_one_day_verified": True,
            "station_target_actuals_match_feature_dataset": True,
            "target_aqi_matches_daily_source_for_2021_2024": int(target_match.sum())
            == len(target_join),
        },
        "feature_pipeline_source_checks": {
            "feature_report_path": str(feature_report_path),
            "feature_report_leakage_checks": feature_report.get("leakage_checks", {}),
            "experimental_feature_temporal_checks": (
                experimental_feature_report.get("temporal_availability", {})
            ),
            "aqi_lags_and_rolls_checked_in_code": (
                "src/features/build_features.py:_calendar_features and build_features"
            ),
            "environmental_cutoff_checked_in_code": (
                "src/features/build_features.py:aggregate_hourly_features; "
                "timestamp <= local date + 23 hours"
            ),
            "experimental_trends_checked_in_code": (
                "src/features/experimental_features.py:_build_from_hourly_summaries; "
                "calendar shift(1), preceding rolling windows, station-local grouping"
            ),
            "target_exact_next_date_checked_in_code": (
                "src/features/build_features.py:_calendar_features; calendar_aqi.shift(-1)"
            ),
            "target_or_target_derived_predictors": [
                feature
                for feature in FEATURES
                if feature == TARGET_COLUMN
                or "target" in feature.casefold()
                or "next_day" in feature.casefold()
            ],
        },
        "chronological_folds": {
            "folds_from_tuning_report": tuning_report.get(
                "chronological_validation", {}
            ).get("folds", []),
            "one_day_target_date_purge_verified": all(
                fold.get("target_date_purge_verified") is True
                and fold.get("station_date_overlap") is False
                for fold in tuning_report.get("chronological_validation", {}).get(
                    "folds", []
                )
            ),
            "all_stations_grouped_by_calendar_date": True,
        },
        "early_stopping_and_final_fit": {
            "early_stopping_used_only_in_2021_2023_folds": True,
            "final_rounds": tuning_report.get("selected_candidate", {}).get(
                "final_boosting_rounds"
            ),
            "final_training_period": tuning_report.get("training_data_period"),
            "2024_used_for_final_early_stopping": False,
            "2024_used_for_tuning": tuning_report.get(
                "2024_used_for_candidate_selection"
            ),
            "2025_or_2026_used_for_tuning": False,
        },
        "rows_without_current_aqi": {
            "cv_rows_without_current_aqi": int(
                enriched.loc[
                    enriched["period"].eq("cv")
                    & enriched["model"].eq("tuned_xgboost"),
                    CURRENT_AQI,
                ].isna().sum()
            ),
            "2024_rows_without_current_aqi": int(
                enriched.loc[
                    enriched["period"].eq("2024")
                    & enriched["model"].eq("tuned_xgboost"),
                    CURRENT_AQI,
                ].isna().sum()
            ),
        },
        "no_prediction_or_dataset_artifacts_modified": True,
        "no_models_trained_or_tuned_by_this_diagnostic": True,
    }

    distribution_change_summary = {
        "target_distributions": distribution_table.to_dict("records"),
        "overlap_note": overlap_report,
        "feature_distribution_rows": len(feature_distribution),
        "features_with_abs_missingness_change_ge_5pp": (
            missingness_comparison.loc[
                missingness_comparison.get(
                    "missingness_change_percentage_points",
                    pd.Series(dtype="float64"),
                ).abs().ge(5)
            ].to_dict("records")
            if "missingness_change_percentage_points" in missingness_comparison
            else []
        ),
        "feature_distribution_interpretation": (
            "Differences compare overlapping 2018–2023 training origins with "
            "2021–2024 evaluation origins and are descriptive, not leakage evidence."
        ),
    }
    quality_assessment = {
        "source_audit_reference": {
            "aqi_report_path": str(aqi_report_path),
            "aqi_report_date_range": aqi_report.get("date_range"),
            "documented_cpcb_minimum_24h_observations": MINIMUM_24H_DATA_HOURS,
            "source_hourly_rows_in_investigation_window": len(hourly),
            "daily_aqi_rows_in_investigation_window": len(daily),
            "hourly_source_schema_has_pb": "Pb (µg/m³)" in pq.read_schema(hourly_path).names,
            "cpcb_aqi_pollutant_count": len(POLLUTANTS),
            "cpcb_aqi_pollutants": list(POLLUTANTS),
            "aqi_is_maximum_valid_subindex": True,
            "daily_aqi_selection_at_or_before_23_00_ist": True,
            "outliers_removed": False,
            "missing_values_imputed": False,
        },
        "aqi_method_details": {
            "pollutant_breakpoints": {
                name: {
                    "averaging_hours": int(definition["averaging_hours"]),
                    "severe_lower_concentration": float(
                        definition["concentration_breakpoints"][-1]
                    ),
                    "aqi_index_breakpoints": list(definition["index_breakpoints"]),
                    "severe_index_upper_bound": 500,
                    "severe_concentration_band_is_open_ended": True,
                }
                for name, definition in POLLUTANTS.items()
            },
            "last_pollutant_subindex_maximum": (
                "The implementation caps sub-indices at 500 after the final "
                "breakpoint; AQI is the maximum valid sub-index."
            ),
            "validity_rule": (
                "A pollutant sub-index requires at least 16 valid observations "
                "in the trailing 24 hours; daily AQI requires at least three "
                "valid sub-indices, including PM2.5 or PM10."
            ),
            "co_and_ozone_window_note": (
                "CO and O3 use trailing 8-hour averages but the implementation "
                "gates them with the same 16-valid-observations-in-24-hours "
                "condition; no distinct eight-sample count is enforced."
            ),
            "code_locations": [
                "src/features/aqi.py:184-224 calculate_hourly_aqi",
                "src/features/aqi.py:275-303 calculate_daily_station_aqi",
                "src/features/build_features.py:127 origin-date 23:00 filter",
                "src/features/build_features.py:194-209 exact AQI lags, rolling windows, next-day target",
                "src/features/experimental_features.py:196 origin-date cutoff",
                "src/features/experimental_features.py:375-431 station-local shifts and rolling features",
                "src/evaluation/tune_xgboost.py:226 chronological fold construction",
                "src/evaluation/tune_xgboost.py:1334-1350 final 2018–2023 fit",
                "src/evaluation/tune_xgboost.py:1439-1452 saved fold-purge and holdout checks",
            ],
        },
        "annual_hourly_quality": hourly_quality.to_dict("records"),
        "source_daily_target_check": source_report,
    }
    findings = _audit_findings(
        severe_report=severe_report,
        change_table=change_table,
        source_report=source_report,
        distributions=distribution_table,
        station_table=station_summary,
        importance_report=feature_importance,
        leakage=leakage_report["rows_without_current_aqi"],
    )
    shared_cohort_metrics, shared_cohort_sizes = _shared_model_cohorts(enriched)

    tables = {
        "severe_events_by_year_station.csv": severe_year_station,
        "severe_events_by_actual_aqi_range.csv": severe_actual_range,
        "severe_events_by_origin_aqi_range.csv": severe_origin_range,
        "severe_events_by_aqi_change_range.csv": severe_change_range,
        "severe_events_by_target_month.csv": severe_month,
        "severe_largest_errors_with_origin_features.csv": pd.DataFrame(
            severe_report["largest_absolute_errors"]
        ),
        "aqi_change_performance.csv": change_diagnostics,
        "prediction_metrics_by_aqi_change.csv": change_table,
        "persistence_paired_by_category.csv": persistence_comparisons["aqi_category"],
        "persistence_paired_by_station.csv": persistence_comparisons["station"],
        "persistence_paired_by_month.csv": persistence_comparisons["target_month"],
        "persistence_paired_by_aqi_change.csv": persistence_comparisons["aqi_change_range"],
        "persistence_paired_by_missingness.csv": persistence_comparisons[
            "missing_feature_group"
        ],
        "persistence_paired_by_source_availability.csv": persistence_comparisons[
            "source_availability_change"
        ],
        "station_performance_and_coverage.csv": station_summary,
        "station_performance_by_origin_year.csv": station_year_summary,
        "station_persistence_consistency_by_year.csv": (
            station_persistence_consistency
        ),
        "station_availability_by_year.csv": station_availability_wide,
        "target_distribution_by_period.csv": distribution_table,
        "target_distribution_by_year.csv": pd.DataFrame(
            [
                {
                    **_target_distribution(
                        group,
                        period=str(year),
                    ),
                    "year": int(year),
                }
                for year, group in evaluation.groupby(evaluation["date"].dt.year)
            ]
        ),
        "target_distribution_by_station.csv": station_distribution,
        "target_distribution_by_month.csv": month_distribution,
        "feature_distribution_train_vs_evaluation.csv": feature_distribution,
        "feature_missingness_change.csv": missingness_comparison,
        "high_feature_correlation_pairs.csv": high_correlation,
        "hourly_source_pollutant_quality_by_year.csv": hourly_quality,
        "severe_target_source_subindices.csv": severe_source_rows,
        "source_availability_change_origin_to_target.csv": availability_changes,
        "prediction_metrics_by_source_availability_change.csv": (
            availability_error_metrics
        ),
        "prediction_metrics_by_period_category.csv": category_metrics,
        "prediction_metrics_by_period_station.csv": station_metrics,
        "prediction_metrics_by_period_month.csv": month_metrics,
        "prediction_metrics_by_missing_feature_group.csv": missing_group_metrics,
        "severe_metrics_by_period_month.csv": severe_underprediction_by_month,
        "feature_correlations_with_actual_aqi_change.csv": feature_change_correlations,
        "prediction_metrics_by_target_year.csv": _grouped_metrics(
            enriched.loc[enriched["period_year"].between(2021, 2024)],
            ("period_year",),
        ),
        "all_model_shared_cohort_metrics.csv": shared_cohort_metrics,
        "all_model_shared_cohort_sizes.csv": shared_cohort_sizes,
    }
    output_directory = Path(diagnostics_directory)
    output_directory.mkdir(parents=True, exist_ok=False)
    csv_paths: dict[str, str] = {}
    for filename, table in tables.items():
        path = output_directory / filename
        _write_atomically(
            path,
            lambda temporary, output=table: output.to_csv(
                temporary,
                index=False,
                float_format="%.8f",
            ),
        )
        csv_paths[filename] = str(path)

    figures = _plot_diagnostics(
        train=training,
        evaluation=evaluation,
        enriched=enriched,
        output_directory=output_directory,
    )
    overall_metrics = _grouped_metrics(enriched, ("period",))
    overall_by_origin_year = _grouped_metrics(enriched, ("origin_year",))
    severe_table = _severe_model_summary(severe_evaluation)
    source_report["severe_target_subindices_path"] = csv_paths[
        "severe_target_source_subindices.csv"
    ]
    report: dict[str, object] = {
        "title": "AQI Forecast root-cause investigation",
        "scope": {
            "diagnostic_only": True,
            "models_trained": False,
            "hyperparameters_tuned": False,
            "features_modified": False,
            "datasets_modified": False,
            "existing_predictions_modified": False,
            "existing_reports_modified": False,
            "origin_years_analyzed": [2021, 2022, 2023, 2024],
            "training_distribution_years": [2018, 2019, 2020, 2021, 2022, 2023],
            "evaluation_distribution_years": [2021, 2022, 2023, 2024],
            "no_2025_test_origin_rows_loaded": True,
            "no_2026_rows_loaded": True,
            "2025_boundary_target_note": (
                "The saved 2024 validation cohort includes the D+1 outcome for "
                "2024-12-31 origin rows (target 2025-01-01); this is the existing "
                "2024 validation label only, not a 2025 test-origin observation."
            ),
            "existing_diagnostics_reused": [
                str(error_analysis_path),
                str(PROJECT_ROOT / "reports" / "extreme_event_audit.json"),
                str(aqi_report_path),
                str(tuning_report_path),
            ],
        },
        "primary_findings": {
            "target_data_coverage": target_coverage.to_dict("records"),
            "model_fit_diagnostics": {
                "selected_candidate": tuning_report.get("selected_candidate", {}),
                "training_vs_validation_performance": tuning_report.get(
                    "training_vs_validation_performance", []
                ),
                "interpretation": (
                    "Fold validation MAE exceeds training MAE in the saved tuning "
                    "report; this is a generalization gap consistent with some "
                    "overfit, but not proof that overfitting is the only error source."
                ),
                "selection_period": "Chronological validation folds 2021–2023 only.",
                "final_fit_period": "2018–2023, 336 rounds.",
                "2024_is_not_an_untouched_holdout": True,
            },
            "overall_metrics_by_period_model": overall_metrics.to_dict("records"),
            "overall_metrics_by_origin_year_model": overall_by_origin_year.to_dict(
                "records"
            ),
            "all_model_shared_cohort_sizes": shared_cohort_sizes.to_dict("records"),
            "all_model_shared_cohort_metrics": shared_cohort_metrics.to_dict(
                "records"
            ),
            "severe_event_analysis": severe_report,
            "severe_metrics_by_model_period": severe_table.to_dict("records"),
            "sudden_change_analysis": change_summary,
            "training_evaluation_distribution": distribution_change_summary,
            "station_level_assessment": {
                "station_count": int(station_summary["station_id"].nunique()),
                "poor_error_station_examples": station_summary.sort_values(
                    "mae", ascending=False
                ).head(20).to_dict("records"),
                "tuned_xgboost_highest_station_year_mae": (
                    station_year_summary.loc[
                        station_year_summary["model"].eq("tuned_xgboost")
                    ]
                    .sort_values("mae", ascending=False)
                    .head(20)
                    .to_dict("records")
                ),
                "station_persistence_consistency": (
                    station_persistence_consistency.to_dict("records")
                ),
                "training_and_evaluation_by_station_csv": csv_paths[
                    "station_performance_and_coverage.csv"
                ],
                "annual_station_metrics_csv": csv_paths[
                    "station_performance_by_origin_year.csv"
                ],
                "source_availability_change_metrics": availability_error_metrics.to_dict(
                    "records"
                ),
                "station_availability_csv": csv_paths[
                    "station_availability_by_year.csv"
                ],
                "methodological_note": (
                    "Station ID is retained for evaluation but is not one of the "
                    "41 model predictors; group differences are descriptive."
                ),
            },
            "feature_investigation": {
                "predictor_count": len(FEATURES),
                "predictor_missingness_and_distribution_csv": csv_paths[
                    "feature_distribution_train_vs_evaluation.csv"
                ],
                "missingness_change_csv": csv_paths["feature_missingness_change.csv"],
                "high_correlation_pair_count": len(high_correlation),
                "high_correlation_pairs_csv": csv_paths[
                    "high_feature_correlation_pairs.csv"
                ],
                "retrospective_change_correlations_csv": csv_paths[
                    "feature_correlations_with_actual_aqi_change.csv"
                ],
                "saved_importance_review": feature_importance,
                "feature_importance_does_not_imply_causality": True,
            },
            "aqi_target_and_source_data": quality_assessment,
            "persistence_comparison": {
                "matched_current_aqi_cohort_only": True,
                "comparisons": {
                    name: table.to_dict("records")
                    for name, table in persistence_comparisons.items()
                },
                "metrics_by_missingness_group_csv": csv_paths[
                    "prediction_metrics_by_missing_feature_group.csv"
                ],
                "persistence_eligible_missing_aqi_rows": {
                    "cv": leakage_report["rows_without_current_aqi"][
                        "cv_rows_without_current_aqi"
                    ],
                    "2024": leakage_report["rows_without_current_aqi"][
                        "2024_rows_without_current_aqi"
                    ],
                },
            },
        },
        "confirmed_and_hypothesized_issues": findings,
        "leakage_and_temporal_integrity": leakage_report,
        "preexisting_audit_context": {
            "error_analysis_scope": existing_error_analysis.get(
                "partitions_analyzed"
            ),
            "error_analysis_limitations": existing_error_analysis.get(
                "limitations", []
            ),
            "aqi_engineering_report_leakage_checks": feature_report.get(
                "leakage_checks", {}
            ),
            "experimental_feature_temporal_checks": (
                experimental_feature_report.get("temporal_availability", {})
            ),
            "selected_xgboost_configuration": tuning_report.get(
                "selected_candidate", {}
            ),
            "2024_was_previously_examined": True,
            "fold_early_stopping_and_final_rounds": {
                "early_stopping_rounds": tuning_report.get("search", {}).get(
                    "early_stopping_rounds"
                ),
                "fold_best_boosting_rounds": tuning_report.get(
                    "selected_candidate", {}
                ).get("fold_best_boosting_rounds"),
                "final_rounds": tuning_report.get("selected_candidate", {}).get(
                    "final_boosting_rounds"
                ),
                "final_training_period": tuning_report.get("training_data_period"),
                "final_2024_early_stopping": False,
            },
        },
        "outputs": {
            "report": str(report_path),
            "diagnostics_directory": str(output_directory),
            "csv_files": csv_paths,
            "plots": figures,
        },
        "limitations": [
            "The 2021–2024 evaluation distribution overlaps the 2018–2023 training period in 2021–2023.",
            "2024 results were examined previously and are not an untouched holdout.",
            "The analysis uses realized target AQI only as an outcome; no target-day measurements are used as predictors.",
            "The tuned 41-feature XGBoost model was not saved, so fold-wise importance stability cannot be computed without fitting models.",
            "No 2024 experimental Random Forest prediction file exists; it was not re-trained for this investigation.",
            "Group comparisons are descriptive; they do not establish causal explanations.",
        ],
    }
    _write_json(report, Path(report_path))
    LOGGER.info(
        "Wrote root-cause diagnostics for %d prediction rows to %s.",
        len(enriched),
        report_path,
    )
    return _json_safe(report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_EXPERIMENTAL_DATASET)
    parser.add_argument("--daily-aqi", type=Path, default=DEFAULT_DAILY_AQI)
    parser.add_argument("--hourly", type=Path, default=DEFAULT_HOURLY)
    parser.add_argument("--raw-archive", type=Path, default=DEFAULT_RAW_ARCHIVE)
    parser.add_argument("--cv-comparison", type=Path, default=DEFAULT_CV_PREDICTIONS)
    parser.add_argument("--selected-oof", type=Path, default=DEFAULT_SELECTED_OOF)
    parser.add_argument("--tuning-report", type=Path, default=DEFAULT_TUNING_REPORT)
    parser.add_argument("--tuned-2024", type=Path, default=DEFAULT_TUNED_2024)
    parser.add_argument(
        "--fixed-xgb-2024", type=Path, default=DEFAULT_FIXED_XGBOOST_2024
    )
    parser.add_argument("--baseline-rf-2024", type=Path, default=DEFAULT_RF_2024)
    parser.add_argument("--linear-2024", type=Path, default=DEFAULT_LINEAR_2024)
    parser.add_argument("--baseline-2024", type=Path, default=DEFAULT_BASELINE_2024)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument(
        "--diagnostics-directory",
        type=Path,
        default=DEFAULT_DIAGNOSTICS,
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run_root_cause_analysis(
        experimental_dataset_path=args.dataset,
        daily_aqi_path=args.daily_aqi,
        hourly_path=args.hourly,
        raw_archive_path=args.raw_archive,
        cv_comparison_path=args.cv_comparison,
        selected_oof_path=args.selected_oof,
        tuning_report_path=args.tuning_report,
        tuned_2024_path=args.tuned_2024,
        fixed_xgb_2024_path=args.fixed_xgb_2024,
        baseline_rf_2024_path=args.baseline_rf_2024,
        linear_2024_path=args.linear_2024,
        baseline_2024_path=args.baseline_2024,
        report_path=args.report,
        diagnostics_directory=args.diagnostics_directory,
    )


if __name__ == "__main__":
    main()
