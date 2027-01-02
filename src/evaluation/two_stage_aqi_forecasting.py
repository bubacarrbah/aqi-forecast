"""Evaluate classifier-assisted AQI regression with chronological validation."""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from xgboost import XGBClassifier, XGBRegressor

from src.evaluation.error_analysis import classify_aqi
from src.evaluation.tune_xgboost import (
    ACTUAL_COLUMN,
    CURRENT_AQI_COLUMN,
    DATE_COLUMN,
    FIXED_XGBOOST_PARAMETERS,
    KEY_COLUMNS,
    PREDICTOR_COLUMNS,
    PREDICTION_COLUMN,
    TARGET_COLUMN,
    TemporalFold,
    _load_date_range,
    build_temporal_folds,
)
from src.features.build_features import get_feature_names
from src.features.experimental_features import EXPERIMENTAL_FEATURE_NAMES
from src.models.baseline import DEFAULT_VALIDATION_PREDICTIONS
from src.models.random_forest import train_random_forest


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TUNING_REPORT = PROJECT_ROOT / "reports" / "xgboost_tuning_results.json"
DEFAULT_CV_COMPARISON = (
    PROJECT_ROOT
    / "reports"
    / "diagnostics"
    / "xgboost_tuning"
    / "cv_model_comparison.csv"
)
DEFAULT_TUNED_2024_PREDICTIONS = (
    PROJECT_ROOT / "data" / "processed" / "tuned_xgboost_2024_predictions.parquet"
)
DEFAULT_PERSISTENCE_2024_PREDICTIONS = DEFAULT_VALIDATION_PREDICTIONS
DEFAULT_CV_PREDICTIONS = (
    PROJECT_ROOT / "data" / "processed" / "two_stage_aqi_cv_predictions.parquet"
)
DEFAULT_2024_PREDICTIONS = (
    PROJECT_ROOT / "data" / "processed" / "two_stage_aqi_2024_predictions.parquet"
)
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "two_stage_aqi_evaluation.json"
DEFAULT_DIAGNOSTICS = (
    PROJECT_ROOT / "reports" / "diagnostics" / "two_stage_aqi"
)
DEFAULT_EXPERIMENTAL_DATASET = (
    PROJECT_ROOT / "data" / "processed" / "experimental_forecasting_dataset.parquet"
)

CATEGORY_ORDER = (
    "Good",
    "Satisfactory",
    "Moderate",
    "Poor",
    "Very Poor",
    "Severe",
)
CATEGORY_CODES = {category: code for code, category in enumerate(CATEGORY_ORDER)}
PROBABILITY_COLUMNS = tuple(
    f"probability_{category.lower().replace(' ', '_')}"
    for category in CATEGORY_ORDER
)
REGRESSION_PREDICTORS = (*PREDICTOR_COLUMNS, *PROBABILITY_COLUMNS)
MODEL_COLUMNS = {
    "two_stage_direct_regression": "direct_regression_prediction",
    "two_stage_category_aware_regression": "category_aware_regression_prediction",
    "existing_tuned_xgboost": "existing_tuned_xgboost_prediction",
    "existing_experimental_random_forest": (
        "existing_experimental_random_forest_prediction"
    ),
    "persistence": "persistence_prediction",
}
CV_MODEL_NAMES = {
    "tuned_xgboost_candidate": "existing_tuned_xgboost",
    "experimental_random_forest": "existing_experimental_random_forest",
    "persistence": "persistence",
}
EXPECTED_FEATURES = (*get_feature_names(), *EXPERIMENTAL_FEATURE_NAMES)


@dataclass(frozen=True)
class FittedCategoryClassifier:
    """Classifier plus the global category codes represented by its local classes."""

    estimator: XGBClassifier
    category_codes: tuple[int, ...]
    training_keys: pd.MultiIndex


def _read_json(path: Path) -> dict[str, object]:
    if not Path(path).is_file():
        raise FileNotFoundError(f"Tuning report not found: {path}")
    with Path(path).open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Tuning report must contain a JSON object: {path}")
    return value


def _selected_configuration(
    tuning_report: dict[str, object],
) -> tuple[dict[str, object], int, str]:
    selected = tuning_report.get("selected_candidate")
    if not isinstance(selected, dict):
        raise ValueError("Tuning report has no selected candidate.")
    parameters = selected.get("hyperparameters")
    rounds = selected.get("final_boosting_rounds")
    if not isinstance(parameters, dict) or not isinstance(rounds, int) or rounds < 1:
        raise ValueError("Tuning report has invalid selected model settings.")
    selected_id = selected.get("candidate_id")
    if not isinstance(selected_id, str) or not selected_id:
        raise ValueError("Tuning report has no selected candidate ID.")
    if selected.get("final_round_selection") != (
        "Median of fold-specific best boosting-round counts."
    ):
        raise ValueError("Tuning report uses an unexpected final-round policy.")
    return dict(parameters), rounds, selected_id


def _validate_feature_order() -> None:
    expected = (*get_feature_names(), *EXPERIMENTAL_FEATURE_NAMES)
    if len(expected) != 41 or tuple(PREDICTOR_COLUMNS) != expected:
        raise ValueError("Two-stage models require the ordered 41-feature set.")
    forbidden = [
        name
        for name in expected
        if name == TARGET_COLUMN
        or "target" in name.lower()
        or "next_day" in name.lower()
        or name in {"station_id", "station_name", "agency", DATE_COLUMN}
    ]
    if forbidden:
        raise ValueError(f"Forbidden model predictors: {forbidden}")


def _target_category_codes(target: pd.Series) -> np.ndarray:
    categories = target.map(classify_aqi)
    invalid = categories.isna() | ~categories.isin(CATEGORY_CODES)
    if invalid.any():
        values = target.loc[invalid].head(5).tolist()
        raise ValueError(f"Targets outside CPCB category bounds: {values}")
    return categories.map(CATEGORY_CODES).to_numpy(dtype="int32")


def _classifier_parameters(
    selected_parameters: dict[str, object],
    boosting_rounds: int,
) -> dict[str, object]:
    parameters = {
        key: value
        for key, value in FIXED_XGBOOST_PARAMETERS.items()
        if key not in {"objective", "eval_metric", "n_estimators"}
    }
    parameters.update(selected_parameters)
    parameters.update(
        {
            "n_estimators": boosting_rounds,
            "objective": "multi:softprob",
            "eval_metric": "mlogloss",
            "num_class": len(CATEGORY_ORDER),
        }
    )
    return parameters


def _regressor_parameters(
    selected_parameters: dict[str, object],
    boosting_rounds: int,
) -> dict[str, object]:
    parameters = dict(FIXED_XGBOOST_PARAMETERS)
    parameters.update(selected_parameters)
    parameters["n_estimators"] = boosting_rounds
    return parameters


def _fit_category_classifier(
    training: pd.DataFrame,
    parameters: dict[str, object],
) -> FittedCategoryClassifier:
    if training.empty:
        raise ValueError("Cannot fit the category classifier on an empty set.")
    global_codes = _target_category_codes(training[TARGET_COLUMN])
    class_codes = tuple(int(code) for code in np.unique(global_codes))
    if len(class_codes) < 2:
        raise ValueError("Category classifier training requires at least two classes.")
    local_codes = np.searchsorted(np.asarray(class_codes), global_codes)
    estimator_parameters = dict(parameters)
    estimator_parameters["num_class"] = len(class_codes)
    estimator = XGBClassifier(**estimator_parameters)
    estimator.fit(
        training.loc[:, list(PREDICTOR_COLUMNS)],
        local_codes.astype("int32"),
    )
    training_keys = pd.MultiIndex.from_frame(training.loc[:, list(KEY_COLUMNS)])
    return FittedCategoryClassifier(estimator, class_codes, training_keys)


def _category_probabilities(
    classifier: FittedCategoryClassifier,
    rows: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    local_probabilities = classifier.estimator.predict_proba(
        rows.loc[:, list(PREDICTOR_COLUMNS)]
    )
    if local_probabilities.ndim != 2 or local_probabilities.shape[1] != len(
        classifier.category_codes
    ):
        raise ValueError("Classifier returned an unexpected probability shape.")
    probabilities = np.zeros(
        (len(rows), len(CATEGORY_ORDER)),
        dtype="float64",
    )
    for local_index, category_code in enumerate(classifier.category_codes):
        probabilities[:, category_code] = local_probabilities[:, local_index]
    if (
        not np.isfinite(probabilities).all()
        or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
    ):
        raise ValueError("Classifier returned invalid category probabilities.")
    predicted_codes = probabilities.argmax(axis=1)
    return probabilities, predicted_codes


def _assert_temporal_separation(
    training: pd.DataFrame,
    validation: pd.DataFrame,
    *,
    description: str,
) -> None:
    if training.empty or validation.empty:
        raise ValueError(f"{description} has an empty chronological partition.")
    training_target_dates = training[DATE_COLUMN] + pd.Timedelta(days=1)
    validation_target_dates = validation[DATE_COLUMN] + pd.Timedelta(days=1)
    if training_target_dates.max() >= validation_target_dates.min():
        raise ValueError(f"{description} violates the one-day target-date purge.")
    train_keys = pd.MultiIndex.from_frame(training[list(KEY_COLUMNS)])
    validation_keys = pd.MultiIndex.from_frame(validation[list(KEY_COLUMNS)])
    if len(train_keys.intersection(validation_keys)):
        raise ValueError(f"{description} reuses station/date observations.")


def _prediction_rows(
    rows: pd.DataFrame,
    probabilities: np.ndarray,
    predicted_codes: np.ndarray,
    *,
    period: str,
) -> pd.DataFrame:
    if len(rows) != len(probabilities) or len(rows) != len(predicted_codes):
        raise ValueError("Classifier outputs do not align with station/date rows.")
    result = rows.loc[:, list(KEY_COLUMNS)].copy()
    result["target_date"] = result[DATE_COLUMN] + pd.Timedelta(days=1)
    result[ACTUAL_COLUMN] = rows[TARGET_COLUMN].to_numpy(dtype="float64")
    result[CURRENT_AQI_COLUMN] = rows[CURRENT_AQI_COLUMN].to_numpy(
        dtype="float64",
        na_value=np.nan,
    )
    result["actual_category"] = rows[TARGET_COLUMN].map(classify_aqi).to_numpy()
    result["predicted_category"] = [
        CATEGORY_ORDER[int(code)] for code in predicted_codes
    ]
    for column_index, column in enumerate(PROBABILITY_COLUMNS):
        result[column] = probabilities[:, column_index]
    result["period"] = period
    return result


def _chronological_oof_category_probabilities(
    training: pd.DataFrame,
    parameters: dict[str, object],
) -> tuple[
    pd.DataFrame,
    list[dict[str, object]],
    dict[int, FittedCategoryClassifier],
]:
    """Predict each training year's category using only earlier origin years."""
    data = training.sort_values(list(KEY_COLUMNS), kind="stable").reset_index(drop=True)
    if data.empty:
        raise ValueError("No training rows are available for category OOF.")
    years = sorted(int(year) for year in data[DATE_COLUMN].dt.year.unique())
    if len(years) < 2:
        raise ValueError("At least two origin years are required for category OOF.")
    oof_frames: list[pd.DataFrame] = []
    fold_reports: list[dict[str, object]] = []
    classifiers: dict[int, FittedCategoryClassifier] = {}
    timezone = data[DATE_COLUMN].dt.tz
    for validation_year in years[1:]:
        train_end = pd.Timestamp(
            f"{validation_year - 1}-12-30",
            tz=timezone,
        )
        inner_training = data.loc[data[DATE_COLUMN].le(train_end)].copy()
        inner_validation = data.loc[
            data[DATE_COLUMN].dt.year.eq(validation_year)
        ].copy()
        _assert_temporal_separation(
            inner_training,
            inner_validation,
            description=f"category OOF for {validation_year}",
        )
        classifier = _fit_category_classifier(inner_training, parameters)
        classifiers[validation_year] = classifier
        probabilities, predicted_codes = _category_probabilities(
            classifier,
            inner_validation,
        )
        output = _prediction_rows(
            inner_validation,
            probabilities,
            predicted_codes,
            period=f"oof_{validation_year}",
        )
        oof_frames.append(output)
        fold_reports.append(
            {
                "validation_year": validation_year,
                "training_origin_date_range": [
                    inner_training[DATE_COLUMN].min().date().isoformat(),
                    inner_training[DATE_COLUMN].max().date().isoformat(),
                ],
                "validation_origin_date_range": [
                    inner_validation[DATE_COLUMN].min().date().isoformat(),
                    inner_validation[DATE_COLUMN].max().date().isoformat(),
                ],
                "training_target_date_precedes_validation_target_date": True,
                "evaluated_rows": len(inner_validation),
            }
        )
    oof = pd.concat(oof_frames, ignore_index=True)
    if oof.duplicated(list(KEY_COLUMNS)).any():
        raise ValueError("Chronological category OOF contains duplicate rows.")
    return oof, fold_reports, classifiers


def _attach_training_probabilities(
    training: pd.DataFrame,
    oof_probabilities: pd.DataFrame,
) -> pd.DataFrame:
    columns = [*KEY_COLUMNS, *PROBABILITY_COLUMNS]
    probability_keys = pd.MultiIndex.from_frame(
        oof_probabilities.loc[:, list(KEY_COLUMNS)]
    )
    training_keys = pd.MultiIndex.from_frame(training.loc[:, list(KEY_COLUMNS)])
    eligible = probability_keys.isin(training_keys)
    eligible_probabilities = oof_probabilities.loc[eligible]
    result = training.merge(
        eligible_probabilities.loc[:, columns],
        on=list(KEY_COLUMNS),
        how="inner",
        validate="one_to_one",
    )
    if len(result) != len(eligible_probabilities):
        raise ValueError("Not every OOF probability row aligned with training data.")
    return result


def _fit_regression_pair(
    training_with_oof: pd.DataFrame,
    validation: pd.DataFrame,
    validation_probabilities: np.ndarray,
    regressor_parameters: dict[str, object],
) -> tuple[np.ndarray, np.ndarray]:
    if tuple(REGRESSION_PREDICTORS[: len(PREDICTOR_COLUMNS)]) != tuple(
        PREDICTOR_COLUMNS
    ):
        raise ValueError("Regression feature order is inconsistent.")
    category_aware_training = training_with_oof.loc[
        :, list(REGRESSION_PREDICTORS)
    ]
    direct_training = training_with_oof.loc[:, list(PREDICTOR_COLUMNS)]
    training_target = training_with_oof[TARGET_COLUMN].to_numpy(dtype="float64")
    direct_model = XGBRegressor(**regressor_parameters)
    direct_model.fit(direct_training, training_target)
    aware_model = XGBRegressor(**regressor_parameters)
    aware_model.fit(category_aware_training, training_target)

    direct_prediction = direct_model.predict(
        validation.loc[:, list(PREDICTOR_COLUMNS)]
    )
    validation_with_probabilities = validation.loc[
        :, list(PREDICTOR_COLUMNS)
    ].copy()
    for column_index, column in enumerate(PROBABILITY_COLUMNS):
        validation_with_probabilities[column] = validation_probabilities[
            :, column_index
        ]
    aware_prediction = aware_model.predict(
        validation_with_probabilities.loc[:, list(REGRESSION_PREDICTORS)]
    )
    if not np.isfinite(direct_prediction).all() or not np.isfinite(
        aware_prediction
    ).all():
        raise ValueError("A two-stage regressor produced non-finite predictions.")
    return direct_prediction, aware_prediction


def _load_cv_comparison_predictions(
    path: Path,
    *,
    selected_candidate_id: str,
) -> pd.DataFrame:
    if not Path(path).is_file():
        raise FileNotFoundError(f"Chronological comparison predictions not found: {path}")
    saved = pd.read_csv(path, low_memory=False)
    required = {
        "fold",
        "station_id",
        "date",
        ACTUAL_COLUMN,
        PREDICTION_COLUMN,
        "model",
        "cohort",
    }
    missing = sorted(required - set(saved.columns))
    if missing:
        raise ValueError(f"CV comparison predictions are missing columns: {missing}")
    full = saved.loc[saved["cohort"].eq("full_valid_target_cohort")].copy()
    full = full.loc[full["fold"].isin(("fold_1", "fold_2", "fold_3"))].copy()
    tuned_mask = full["model"].eq("tuned_xgboost_candidate")
    tuned = full.loc[
        tuned_mask & full["candidate_id"].eq(selected_candidate_id)
    ].copy()
    other = full.loc[~tuned_mask].copy()
    selected = pd.concat([tuned, other], ignore_index=True)
    selected["model"] = selected["model"].map(CV_MODEL_NAMES)
    selected = selected.loc[selected["model"].notna()].copy()
    selected["station_id"] = selected["station_id"].astype("string")
    selected[DATE_COLUMN] = pd.to_datetime(selected[DATE_COLUMN], errors="raise")
    for column in (ACTUAL_COLUMN, PREDICTION_COLUMN):
        selected[column] = pd.to_numeric(selected[column], errors="raise")
    if selected.duplicated(["model", "fold", *KEY_COLUMNS]).any():
        raise ValueError("Saved CV comparisons contain duplicate fold station/date rows.")
    return selected.loc[
        :, ["fold", *KEY_COLUMNS, ACTUAL_COLUMN, PREDICTION_COLUMN, "model"]
    ].reset_index(drop=True)


def _assert_saved_predictions_match(
    predictions: pd.DataFrame,
    reference: pd.DataFrame,
    *,
    description: str,
) -> None:
    keys = list(KEY_COLUMNS)
    reference = reference.copy()
    predictions = predictions.copy()
    reference["station_id"] = reference["station_id"].astype("string")
    predictions["station_id"] = predictions["station_id"].astype("string")
    reference[DATE_COLUMN] = pd.to_datetime(reference[DATE_COLUMN], errors="raise")
    predictions[DATE_COLUMN] = pd.to_datetime(
        predictions[DATE_COLUMN], errors="raise"
    )
    required_prediction_columns = {*keys, ACTUAL_COLUMN}
    missing = sorted(required_prediction_columns - set(predictions.columns))
    if missing:
        raise ValueError(f"{description} is missing columns: {missing}")
    if predictions.duplicated(keys).any():
        raise ValueError(f"{description} contains duplicate station/date rows.")
    expected = reference.loc[:, [*keys, TARGET_COLUMN, CURRENT_AQI_COLUMN]].rename(
        columns={
            TARGET_COLUMN: "expected_actual_aqi",
            CURRENT_AQI_COLUMN: "expected_current_aqi",
        }
    )
    joined = expected.merge(
        predictions,
        on=keys,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if not joined["_merge"].eq("both").all() or len(joined) != len(reference):
        raise ValueError(f"{description} does not cover the expected station/date cohort.")
    if not np.allclose(
        joined[ACTUAL_COLUMN].to_numpy(dtype="float64"),
        joined["expected_actual_aqi"].to_numpy(dtype="float64"),
        rtol=1e-12,
        atol=1e-8,
    ):
        raise ValueError(f"{description} has mismatching actual target AQI.")
    if CURRENT_AQI_COLUMN in predictions and not np.allclose(
        joined[CURRENT_AQI_COLUMN].to_numpy(dtype="float64"),
        joined["expected_current_aqi"].to_numpy(dtype="float64"),
        rtol=1e-12,
        atol=1e-8,
        equal_nan=True,
    ):
        raise ValueError(f"{description} has mismatching current-day AQI.")


def _load_2024_comparison(
    *,
    validation: pd.DataFrame,
    tuned_predictions_path: Path,
    persistence_predictions_path: Path,
    training: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    tuned_path = Path(tuned_predictions_path)
    persistence_path = Path(persistence_predictions_path)
    for path, model_name in (
        (tuned_path, "tuned XGBoost"),
        (persistence_path, "persistence"),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{model_name} predictions not found: {path}")

    tuned = pd.read_parquet(tuned_path, engine="pyarrow")
    if ACTUAL_COLUMN not in tuned and TARGET_COLUMN in tuned:
        tuned = tuned.rename(columns={TARGET_COLUMN: ACTUAL_COLUMN})
    if PREDICTION_COLUMN not in tuned and "prediction" in tuned:
        tuned = tuned.rename(columns={"prediction": PREDICTION_COLUMN})
    _assert_saved_predictions_match(
        tuned,
        validation,
        description="Saved tuned XGBoost 2024 predictions",
    )

    persistence = pd.read_parquet(persistence_path, engine="pyarrow")
    if ACTUAL_COLUMN not in persistence and TARGET_COLUMN in persistence:
        persistence = persistence.rename(columns={TARGET_COLUMN: ACTUAL_COLUMN})
    if PREDICTION_COLUMN not in persistence and "prediction" in persistence:
        persistence = persistence.rename(columns={"prediction": PREDICTION_COLUMN})
    required = {*KEY_COLUMNS, ACTUAL_COLUMN, PREDICTION_COLUMN, CURRENT_AQI_COLUMN}
    missing = sorted(required - set(persistence.columns))
    if missing:
        raise ValueError(f"Persistence predictions are missing columns: {missing}")
    persistence["station_id"] = persistence["station_id"].astype("string")
    persistence[DATE_COLUMN] = pd.to_datetime(
        persistence[DATE_COLUMN], errors="raise"
    )
    _assert_saved_predictions_match(
        persistence,
        validation.loc[
            validation[CURRENT_AQI_COLUMN].notna()
        ],
        description="Saved persistence 2024 predictions",
    )
    if not np.allclose(
        persistence[PREDICTION_COLUMN].to_numpy(dtype="float64"),
        persistence[CURRENT_AQI_COLUMN].to_numpy(dtype="float64"),
        rtol=1e-12,
        atol=1e-8,
    ):
        raise ValueError("Saved persistence values do not equal current-day AQI.")

    tuned = tuned.loc[:, [*KEY_COLUMNS, ACTUAL_COLUMN, PREDICTION_COLUMN]].rename(
        columns={PREDICTION_COLUMN: MODEL_COLUMNS["existing_tuned_xgboost"]}
    )
    persistence = persistence.loc[
        :, [*KEY_COLUMNS, PREDICTION_COLUMN]
    ].rename(columns={PREDICTION_COLUMN: MODEL_COLUMNS["persistence"]})
    frame = validation.loc[
        :, [*KEY_COLUMNS, TARGET_COLUMN, CURRENT_AQI_COLUMN]
    ].rename(columns={TARGET_COLUMN: ACTUAL_COLUMN})
    frame = frame.merge(tuned, on=list(KEY_COLUMNS), how="left", suffixes=("", "_tuned"))
    if not np.allclose(
        frame[f"{ACTUAL_COLUMN}_tuned"].to_numpy(dtype="float64"),
        frame[ACTUAL_COLUMN].to_numpy(dtype="float64"),
        rtol=1e-12,
        atol=1e-8,
    ):
        raise ValueError("Tuned XGBoost targets differ from the 2024 feature dataset.")
    frame = frame.drop(columns=f"{ACTUAL_COLUMN}_tuned")
    frame = frame.merge(persistence, on=list(KEY_COLUMNS), how="left")
    if not np.allclose(
        frame[ACTUAL_COLUMN].to_numpy(dtype="float64"),
        validation[TARGET_COLUMN].to_numpy(dtype="float64"),
        rtol=1e-12,
        atol=1e-8,
    ):
        raise ValueError("2024 comparison targets differ from the feature dataset.")
    forest = train_random_forest(training, list(PREDICTOR_COLUMNS))
    forest_predictions = forest.predict(validation.loc[:, list(PREDICTOR_COLUMNS)])
    frame[MODEL_COLUMNS["existing_experimental_random_forest"]] = forest_predictions
    return frame, {
        "experimental_random_forest_source": (
            "Trained with the existing experimental 41-feature Random Forest "
            "implementation on 2018–2023 because no 2024 prediction artifact exists."
        ),
        "experimental_random_forest_training_rows": len(training),
    }


def _classification_metrics(frame: pd.DataFrame) -> dict[str, object]:
    actual = frame["actual_category"].astype(str)
    predicted = frame["predicted_category"].astype(str)
    confusion = confusion_matrix(
        actual,
        predicted,
        labels=list(CATEGORY_ORDER),
    )
    severe_true = actual.eq("Severe").to_numpy()
    severe_predicted = predicted.eq("Severe").to_numpy()
    return {
        "observations": len(frame),
        "accuracy": float(accuracy_score(actual, predicted)) if len(frame) else None,
        "macro_f1": (
            float(
                f1_score(
                    actual,
                    predicted,
                    labels=list(CATEGORY_ORDER),
                    average="macro",
                    zero_division=0,
                )
            )
            if len(frame)
            else None
        ),
        "severe_recall": (
            float(recall_score(severe_true, severe_predicted, zero_division=0))
            if severe_true.any()
            else None
        ),
        "severe_precision": (
            float(precision_score(severe_true, severe_predicted, zero_division=0))
            if severe_predicted.any()
            else None
        ),
        "confusion_matrix_labels": list(CATEGORY_ORDER),
        "confusion_matrix": confusion.astype(int).tolist(),
    }


def _regression_metrics(
    actual: Sequence[float],
    predicted: Sequence[float],
) -> dict[str, float | int | None]:
    actual_values = np.asarray(actual, dtype="float64").reshape(-1)
    predicted_values = np.asarray(predicted, dtype="float64").reshape(-1)
    valid = np.isfinite(actual_values) & np.isfinite(predicted_values)
    actual_values = actual_values[valid]
    predicted_values = predicted_values[valid]
    count = len(actual_values)
    if not count:
        return {
            "evaluated_rows": 0,
            "mae": None,
            "rmse": None,
            "r2": None,
            "mean_signed_error": None,
        }
    errors = predicted_values - actual_values
    return {
        "evaluated_rows": count,
        "mae": float(mean_absolute_error(actual_values, predicted_values)),
        "rmse": float(mean_squared_error(actual_values, predicted_values) ** 0.5),
        "r2": float(r2_score(actual_values, predicted_values)) if count > 1 else None,
        "mean_signed_error": float(errors.mean()),
    }


def _cohort_regression_summary(
    frame: pd.DataFrame,
    *,
    model_columns: dict[str, str] = MODEL_COLUMNS,
) -> dict[str, object]:
    valid_targets = int(np.isfinite(frame[ACTUAL_COLUMN].to_numpy(dtype="float64")).sum())
    full: dict[str, object] = {}
    eligible = np.ones(len(frame), dtype=bool)
    for name, column in model_columns.items():
        predictions = frame[column].to_numpy(dtype="float64", na_value=np.nan)
        finite = np.isfinite(predictions)
        eligible &= finite
        full[name] = {
            "valid_target_rows": valid_targets,
            "evaluated_rows": int(finite.sum()),
            "coverage_percent": (
                float(finite.sum() / valid_targets * 100) if valid_targets else 0.0
            ),
            **_regression_metrics(frame[ACTUAL_COLUMN], predictions),
        }
    shared = frame.loc[eligible]
    shared_models = {
        name: {
            "evaluated_rows": len(shared),
            **_regression_metrics(shared[ACTUAL_COLUMN], shared[column]),
        }
        for name, column in model_columns.items()
    }
    return {
        "full_valid_target_cohort": full,
        "shared_all_model_cohort": {
            "evaluated_rows": len(shared),
            "station_date_and_actual_values_verified": True,
            "models": shared_models,
        },
    }


def _severe_regression_metrics(
    frame: pd.DataFrame,
    *,
    period: str,
    cohort: str,
) -> pd.DataFrame:
    severe_targets = frame.loc[frame["actual_category"].eq("Severe")]
    severe = severe_targets
    if cohort == "shared_all_model_cohort":
        eligible = np.ones(len(severe), dtype=bool)
        for column in MODEL_COLUMNS.values():
            eligible &= np.isfinite(
                severe[column].to_numpy(dtype="float64", na_value=np.nan)
            )
        severe = severe.loc[eligible]
    records: list[dict[str, object]] = []
    for model_name, column in MODEL_COLUMNS.items():
        predictions = severe[column].to_numpy(dtype="float64", na_value=np.nan)
        metrics = _regression_metrics(severe[ACTUAL_COLUMN], predictions)
        records.append(
            {
                "period": period,
                "cohort": cohort,
                "model": model_name,
                "valid_severe_targets": len(severe_targets),
                "cohort_severe_targets": len(severe),
                **metrics,
            }
        )
    return pd.DataFrame(records)


def _grouped_regression_metrics(
    frame: pd.DataFrame,
    *,
    period: str,
    group_column: str,
) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for group_value, group in frame.groupby(group_column, dropna=False, sort=True):
        shared_mask = np.ones(len(group), dtype=bool)
        for prediction_column in MODEL_COLUMNS.values():
            shared_mask &= np.isfinite(
                group[prediction_column].to_numpy(
                    dtype="float64",
                    na_value=np.nan,
                )
            )
        for cohort, cohort_frame in (
            ("full_valid_target_cohort", group),
            ("shared_all_model_cohort", group.loc[shared_mask]),
        ):
            for model_name, prediction_column in MODEL_COLUMNS.items():
                records.append(
                    {
                        "period": period,
                        "cohort": cohort,
                        group_column: group_value,
                        "model": model_name,
                        "cohort_rows": len(cohort_frame),
                        **_regression_metrics(
                            cohort_frame[ACTUAL_COLUMN],
                            cohort_frame[prediction_column],
                        ),
                    }
                )
    return pd.DataFrame(records)


def _grouped_classification_metrics(
    frame: pd.DataFrame,
    *,
    period: str,
    group_column: str,
) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for group_value, group in frame.groupby(group_column, dropna=False, sort=True):
        metrics = _classification_metrics(group)
        records.append(
            {
                "period": period,
                group_column: group_value,
                **{
                    key: metrics[key]
                    for key in (
                        "observations",
                        "accuracy",
                        "macro_f1",
                        "severe_recall",
                        "severe_precision",
                    )
                },
            }
        )
    return pd.DataFrame(records)


def _confusion_matrix_frame(
    frame: pd.DataFrame,
    *,
    period: str,
) -> pd.DataFrame:
    matrix = confusion_matrix(
        frame["actual_category"],
        frame["predicted_category"],
        labels=list(CATEGORY_ORDER),
    )
    return pd.DataFrame(
        [
            {
                "period": period,
                "actual_category": CATEGORY_ORDER[actual_index],
                "predicted_category": CATEGORY_ORDER[predicted_index],
                "observations": int(matrix[actual_index, predicted_index]),
            }
            for actual_index in range(len(CATEGORY_ORDER))
            for predicted_index in range(len(CATEGORY_ORDER))
        ]
    )


def _merge_cv_comparisons(
    predictions: pd.DataFrame,
    saved_comparisons: pd.DataFrame,
) -> pd.DataFrame:
    output = predictions.copy()
    for saved_name, model_group in saved_comparisons.groupby("model", sort=False):
        column = MODEL_COLUMNS[saved_name]
        group = model_group.rename(columns={PREDICTION_COLUMN: column})
        reference = output.loc[
            :, ["fold", *KEY_COLUMNS, ACTUAL_COLUMN]
        ]
        merged = group.loc[:, ["fold", *KEY_COLUMNS, ACTUAL_COLUMN]].merge(
            reference,
            on=["fold", *KEY_COLUMNS],
            how="left",
            suffixes=("_saved", "_reference"),
            indicator=True,
            validate="one_to_one",
        )
        if not merged["_merge"].eq("both").all() or not np.allclose(
            merged[f"{ACTUAL_COLUMN}_reference"].to_numpy(dtype="float64"),
            merged[f"{ACTUAL_COLUMN}_saved"].to_numpy(dtype="float64"),
            rtol=1e-12,
            atol=1e-8,
        ):
            raise ValueError(f"CV {saved_name} actual AQI differs from source data.")
        output = output.merge(
            group.loc[:, ["fold", *KEY_COLUMNS, column]],
            on=["fold", *KEY_COLUMNS],
            how="left",
            validate="one_to_one",
        )
    output["period"] = "cv"
    return output


def _fold_metrics(
    predictions: pd.DataFrame,
    folds: list[TemporalFold],
) -> dict[str, object]:
    reports: dict[str, object] = {}
    for fold in folds:
        frame = predictions.loc[predictions["fold"].eq(fold.name)]
        reports[fold.name] = {
            "validation_origin_date_range": [
                fold.validation[DATE_COLUMN].min().date().isoformat(),
                fold.validation[DATE_COLUMN].max().date().isoformat(),
            ],
            "validation_target_date_range": [
                (fold.validation[DATE_COLUMN].min() + pd.Timedelta(days=1))
                .date()
                .isoformat(),
                (fold.validation[DATE_COLUMN].max() + pd.Timedelta(days=1))
                .date()
                .isoformat(),
            ],
            "training_target_date_precedes_validation_target_date": True,
            "station_date_observations_are_separated": True,
            "classification": _classification_metrics(frame),
            "regression": _cohort_regression_summary(frame),
            "severe_regression": _severe_regression_metrics(
                frame,
                period=fold.name,
                cohort="full_valid_target_cohort",
            ).to_dict(orient="records")
            + _severe_regression_metrics(
                frame,
                period=fold.name,
                cohort="shared_all_model_cohort",
            ).to_dict(orient="records"),
        }
    pooled = predictions.copy()
    reports["pooled_validation"] = {
        "classification": _classification_metrics(pooled),
        "regression": _cohort_regression_summary(pooled),
        "severe_regression": _severe_regression_metrics(
            pooled,
            period="pooled_validation",
            cohort="full_valid_target_cohort",
        ).to_dict(orient="records")
        + _severe_regression_metrics(
            pooled,
            period="pooled_validation",
            cohort="shared_all_model_cohort",
        ).to_dict(orient="records"),
    }
    return reports


def _atomic_write(path: Path, writer) -> None:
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
        numeric = float(value)
        return numeric if np.isfinite(numeric) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if value is pd.NA or value is pd.NaT:
        return None
    return value


def _write_json(report: dict[str, object], path: Path) -> None:
    def writer(temporary: Path) -> None:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(_json_safe(report), stream, indent=2, allow_nan=False)
            stream.write("\n")

    _atomic_write(path, writer)


def _write_outputs(
    *,
    report: dict[str, object],
    cv_predictions: pd.DataFrame,
    validation_predictions: pd.DataFrame,
    diagnostics: dict[str, pd.DataFrame],
    report_path: Path,
    cv_predictions_path: Path,
    validation_predictions_path: Path,
    diagnostics_directory: Path,
) -> None:
    output_paths = [
        report_path,
        cv_predictions_path,
        validation_predictions_path,
        diagnostics_directory,
    ]
    existing = [str(path) for path in output_paths if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing two-stage AQI artifacts: "
            + ", ".join(existing)
        )
    diagnostics_directory.mkdir(parents=True, exist_ok=False)
    for filename, table in diagnostics.items():
        _atomic_write(
            diagnostics_directory / filename,
            lambda temporary, output=table: output.to_csv(
                temporary,
                index=False,
                float_format="%.8f",
            ),
        )
    _atomic_write(
        cv_predictions_path,
        lambda temporary: cv_predictions.to_parquet(
            temporary,
            index=False,
            engine="pyarrow",
        ),
    )
    _atomic_write(
        validation_predictions_path,
        lambda temporary: validation_predictions.to_parquet(
            temporary,
            index=False,
            engine="pyarrow",
        ),
    )
    _write_json(report, report_path)


def run_two_stage_evaluation(
    *,
    dataset_path: Path = DEFAULT_EXPERIMENTAL_DATASET,
    tuning_report_path: Path = DEFAULT_TUNING_REPORT,
    cv_comparison_path: Path = DEFAULT_CV_COMPARISON,
    tuned_2024_predictions_path: Path = DEFAULT_TUNED_2024_PREDICTIONS,
    persistence_2024_predictions_path: Path = DEFAULT_PERSISTENCE_2024_PREDICTIONS,
    report_path: Path = DEFAULT_REPORT,
    cv_predictions_path: Path = DEFAULT_CV_PREDICTIONS,
    validation_predictions_path: Path = DEFAULT_2024_PREDICTIONS,
    diagnostics_directory: Path = DEFAULT_DIAGNOSTICS,
) -> dict[str, object]:
    """Run OOF category-probability regression and evaluate 2024 once."""
    _validate_feature_order()
    tuning_report = _read_json(Path(tuning_report_path))
    selected_parameters, boosting_rounds, selected_candidate_id = (
        _selected_configuration(tuning_report)
    )
    dataset = _load_date_range(
        Path(dataset_path),
        start="2018-01-01",
        end_exclusive="2025-01-01",
    )
    if dataset[DATE_COLUMN].dt.year.max() > 2024:
        raise ValueError("Rows after 2024 must not be loaded for this experiment.")
    supervised = dataset.loc[
        np.isfinite(
            dataset[TARGET_COLUMN].to_numpy(dtype="float64", na_value=np.nan)
        )
    ].copy()
    cv_data = supervised.loc[supervised[DATE_COLUMN].dt.year.between(2018, 2023)]
    folds = build_temporal_folds(cv_data)
    if len(folds) != 3:
        raise ValueError("Expected the three established 2021–2023 chronological folds.")
    training = supervised.loc[supervised[DATE_COLUMN].dt.year.between(2018, 2023)]
    validation = supervised.loc[supervised[DATE_COLUMN].dt.year.eq(2024)]
    if training.empty or validation.empty:
        raise ValueError("Training through 2023 and 2024 validation rows are required.")
    if training[DATE_COLUMN].dt.year.max() > 2023:
        raise ValueError("Final model training must end in 2023.")
    if validation[DATE_COLUMN].dt.year.nunique() != 1:
        raise ValueError("Final evaluation must contain 2024 only.")
    final_training_target_dates = training[DATE_COLUMN] + pd.Timedelta(days=1)
    validation_target_dates = validation[DATE_COLUMN] + pd.Timedelta(days=1)
    if final_training_target_dates.max() >= validation_target_dates.min():
        raise ValueError("Final 2024 evaluation violates target-date separation.")

    classifier_parameters = _classifier_parameters(
        selected_parameters,
        boosting_rounds,
    )
    regressor_parameters = _regressor_parameters(
        selected_parameters,
        boosting_rounds,
    )
    chronological_oof, oof_fold_reports, oof_classifiers = (
        _chronological_oof_category_probabilities(
            training,
            classifier_parameters,
        )
    )
    saved_cv = _load_cv_comparison_predictions(
        Path(cv_comparison_path),
        selected_candidate_id=selected_candidate_id,
    )
    cv_frames: list[pd.DataFrame] = []
    training_oof_reports: dict[str, object] = {}
    for fold in folds:
        training_with_oof = _attach_training_probabilities(
            fold.train,
            chronological_oof,
        )
        if training_with_oof.empty:
            raise ValueError(f"{fold.name} has no chronological OOF regression rows.")
        validation_year = int(fold.validation[DATE_COLUMN].dt.year.iloc[0])
        classifier = oof_classifiers.get(validation_year)
        expected_training_keys = pd.MultiIndex.from_frame(
            fold.train.loc[:, list(KEY_COLUMNS)]
        )
        if classifier is None or not classifier.training_keys.equals(
            expected_training_keys
        ):
            raise ValueError(
                f"{fold.name} has no matching chronological OOF classifier."
            )
        probabilities, predicted_codes = _category_probabilities(
            classifier,
            fold.validation,
        )
        direct, category_aware = _fit_regression_pair(
            training_with_oof,
            fold.validation,
            probabilities,
            regressor_parameters,
        )
        frame = _prediction_rows(
            fold.validation,
            probabilities,
            predicted_codes,
            period=fold.name,
        )
        frame.insert(0, "fold", fold.name)
        frame[MODEL_COLUMNS["two_stage_direct_regression"]] = direct
        frame[MODEL_COLUMNS["two_stage_category_aware_regression"]] = category_aware
        training_oof_reports[fold.name] = {
            "regression_training_rows": len(training_with_oof),
            "training_origin_date_range": [
                training_with_oof[DATE_COLUMN].min().date().isoformat(),
                training_with_oof[DATE_COLUMN].max().date().isoformat(),
            ],
            "chronological_oof_probability_rows": len(training_with_oof),
            "first_training_year_excluded_without_prior_oof_model": (
                int(fold.train[DATE_COLUMN].dt.year.min())
            ),
            "direct_and_category_aware_regressors_use_identical_training_rows": True,
        }
        cv_frames.append(frame)
    cv_predictions = pd.concat(cv_frames, ignore_index=True)
    cv_predictions = _merge_cv_comparisons(cv_predictions, saved_cv)

    final_oof_training = _attach_training_probabilities(
        training,
        chronological_oof,
    )
    final_classifier = _fit_category_classifier(training, classifier_parameters)
    validation_probabilities, validation_codes = _category_probabilities(
        final_classifier,
        validation,
    )
    final_direct, final_category_aware = _fit_regression_pair(
        final_oof_training,
        validation,
        validation_probabilities,
        regressor_parameters,
    )
    validation_predictions = _prediction_rows(
        validation,
        validation_probabilities,
        validation_codes,
        period="2024",
    )
    validation_predictions[MODEL_COLUMNS["two_stage_direct_regression"]] = (
        final_direct
    )
    validation_predictions[
        MODEL_COLUMNS["two_stage_category_aware_regression"]
    ] = final_category_aware
    comparison_2024, random_forest_info = _load_2024_comparison(
        validation=validation,
        tuned_predictions_path=Path(tuned_2024_predictions_path),
        persistence_predictions_path=Path(persistence_2024_predictions_path),
        training=training,
    )
    validation_predictions = validation_predictions.merge(
        comparison_2024.loc[
            :, [*KEY_COLUMNS, *[
                MODEL_COLUMNS["existing_tuned_xgboost"],
                MODEL_COLUMNS["existing_experimental_random_forest"],
                MODEL_COLUMNS["persistence"],
            ]]
        ],
        on=list(KEY_COLUMNS),
        how="left",
        validate="one_to_one",
    )
    if not np.allclose(
        validation_predictions[ACTUAL_COLUMN].to_numpy(dtype="float64"),
        comparison_2024[ACTUAL_COLUMN].to_numpy(dtype="float64"),
        rtol=1e-12,
        atol=1e-8,
    ):
        raise ValueError("2024 comparison cohort targets do not align.")

    cv_pooled = cv_predictions.copy()
    cv_report = _fold_metrics(cv_predictions, folds)
    validation_summary = {
        "classification": _classification_metrics(validation_predictions),
        "regression": _cohort_regression_summary(validation_predictions),
        "severe_regression": _severe_regression_metrics(
            validation_predictions,
            period="2024",
            cohort="full_valid_target_cohort",
        ).to_dict(orient="records")
        + _severe_regression_metrics(
            validation_predictions,
            period="2024",
            cohort="shared_all_model_cohort",
        ).to_dict(orient="records"),
    }
    direct_mae = cv_report["pooled_validation"]["regression"][
        "full_valid_target_cohort"
    ]["two_stage_direct_regression"]["mae"]
    category_aware_mae = cv_report["pooled_validation"]["regression"][
        "full_valid_target_cohort"
    ]["two_stage_category_aware_regression"]["mae"]
    selected_approach = (
        "two_stage_category_aware_regression"
        if category_aware_mae < direct_mae
        else "two_stage_direct_regression"
    )
    diagnostics = {
        "cv_regression_by_station.csv": pd.concat(
            [
                _grouped_regression_metrics(
                    cv_predictions,
                    period="cv_pooled",
                    group_column="station_id",
                ),
                _grouped_regression_metrics(
                    validation_predictions,
                    period="2024",
                    group_column="station_id",
                ),
            ],
            ignore_index=True,
        ),
        "cv_regression_by_target_month.csv": pd.concat(
            [
                _grouped_regression_metrics(
                    cv_predictions.assign(
                        target_month=pd.to_datetime(
                            cv_predictions["target_date"]
                        ).dt.month
                    ),
                    period="cv_pooled",
                    group_column="target_month",
                ),
                _grouped_regression_metrics(
                    validation_predictions.assign(
                        target_month=pd.to_datetime(
                            validation_predictions["target_date"]
                        ).dt.month
                    ),
                    period="2024",
                    group_column="target_month",
                ),
            ],
            ignore_index=True,
        ),
        "classifier_by_station.csv": pd.concat(
            [
                _grouped_classification_metrics(
                    cv_predictions,
                    period="cv_pooled",
                    group_column="station_id",
                ),
                _grouped_classification_metrics(
                    validation_predictions,
                    period="2024",
                    group_column="station_id",
                ),
            ],
            ignore_index=True,
        ),
        "classifier_by_target_month.csv": pd.concat(
            [
                _grouped_classification_metrics(
                    cv_predictions.assign(
                        target_month=pd.to_datetime(
                            cv_predictions["target_date"]
                        ).dt.month
                    ),
                    period="cv_pooled",
                    group_column="target_month",
                ),
                _grouped_classification_metrics(
                    validation_predictions.assign(
                        target_month=pd.to_datetime(
                            validation_predictions["target_date"]
                        ).dt.month
                    ),
                    period="2024",
                    group_column="target_month",
                ),
            ],
            ignore_index=True,
        ),
        "severe_regression_metrics.csv": pd.concat(
            [
                _severe_regression_metrics(
                    cv_predictions,
                    period="cv_pooled",
                    cohort="full_valid_target_cohort",
                ),
                _severe_regression_metrics(
                    cv_predictions,
                    period="cv_pooled",
                    cohort="shared_all_model_cohort",
                ),
                _severe_regression_metrics(
                    validation_predictions,
                    period="2024",
                    cohort="full_valid_target_cohort",
                ),
                _severe_regression_metrics(
                    validation_predictions,
                    period="2024",
                    cohort="shared_all_model_cohort",
                ),
            ],
            ignore_index=True,
        ),
        "classifier_confusion_matrices.csv": pd.concat(
            [
                *[
                    _confusion_matrix_frame(
                        cv_predictions.loc[cv_predictions["fold"].eq(fold.name)],
                        period=fold.name,
                    )
                    for fold in folds
                ],
                _confusion_matrix_frame(cv_pooled, period="cv_pooled"),
                _confusion_matrix_frame(validation_predictions, period="2024"),
            ],
            ignore_index=True,
        ),
        "pooled_model_comparison.csv": pd.concat(
            [
                pd.DataFrame(
                    [
                        {
                            "period": period_name,
                            "cohort": cohort_name,
                            "model": model_name,
                            **metrics,
                        }
                        for cohort_name, cohort_metrics in period_report[
                            "regression"
                        ].items()
                        for model_name, metrics in (
                            cohort_metrics.get("models", cohort_metrics).items()
                        )
                    ]
                )
                for period_name, period_report in (
                    ("cv_pooled", cv_report["pooled_validation"]),
                    ("2024", validation_summary),
                )
            ],
            ignore_index=True,
        ),
    }
    report: dict[str, object] = {
        "title": "Controlled two-stage AQI forecasting experiment",
        "scope": {
            "training_period": "2018–2023 only",
            "chronological_validation": "2021–2023 existing expanding-window folds",
            "final_evaluation": "2024 only; no tuning or selection based on 2024",
            "no_2025_or_2026_origin_rows_loaded": True,
            "target": TARGET_COLUMN,
            "target_date_convention": "Origin date D predicts exact next calendar date D+1.",
            "target_date_boundary_note": (
                "The 2024-12-31 origin is retained under the existing 2024 partition "
                "convention; its exact D+1 target falls on 2025-01-01. No 2025-origin "
                "predictor rows are loaded or used."
            ),
            "predictor_count": 41,
            "ordered_predictors": list(PREDICTOR_COLUMNS),
            "target_and_target_category_excluded_from_predictors": True,
            "missing_predictors": "Native XGBoost missing-value handling; no imputation.",
        },
        "model_configuration": {
            "selected_regression_candidate": selected_candidate_id,
            "selected_regression_hyperparameters": selected_parameters,
            "boosting_rounds": boosting_rounds,
            "direct_and_category_aware_regressors": regressor_parameters,
            "classifier": classifier_parameters,
            "classifier_uses_same_tree_settings_without_classifier_specific_tuning": True,
            "classifier_target": "CPCB AQI category derived from aqi_next_day.",
            "category_order": list(CATEGORY_ORDER),
            "probability_features": list(PROBABILITY_COLUMNS),
            "xgboost_version": xgboost.__version__,
            "scikit_learn_version": sklearn.__version__,
        },
        "training_category_oof": {
            "method": (
                "Expanding-window category probabilities: each origin-year row is "
                "predicted by an XGBoost classifier fit only on earlier origin years, "
                "with the existing one-day target-date purge."
            ),
            "folds": oof_fold_reports,
            "rows_by_year": {
                str(year): int(
                    chronological_oof["period"].eq(f"oof_{year}").sum()
                )
                for year in sorted(
                    int(value)
                    for value in chronological_oof["period"]
                    .str.removeprefix("oof_")
                    .unique()
                )
            },
            "first_origin_year_omitted_from_regression_training": 2018,
            "reason": (
                "No strictly prior-year classifier can generate out-of-fold "
                "probabilities for the first available origin year."
            ),
            "regressors_share_identical_training_rows": True,
            "fold_training_row_counts": training_oof_reports,
            "actual_target_categories_used_as_regression_predictors": False,
        },
        "selection_policy": {
            "metric": "Pooled chronological validation MAE across 2021–2023.",
            "rule": (
                "Select the lower pooled MAE between direct and category-aware "
                "regression; exact ties select direct regression."
            ),
            "selected_approach": selected_approach,
            "direct_regression_pooled_cv_mae": direct_mae,
            "category_aware_regression_pooled_cv_mae": category_aware_mae,
            "severe_event_metrics_used_for_selection": False,
        },
        "chronological_validation": cv_report,
        "final_2024_evaluation": {
            **validation_summary,
            "selected_approach": selected_approach,
            "selected_approach_metrics": validation_summary["regression"][
                "full_valid_target_cohort"
            ][selected_approach],
            "training_period": "2018–2023",
            "validation_year": 2024,
            "2024_previously_examined_in_project_evaluations": True,
            "validation_examined_for_selection": False,
            **random_forest_info,
        },
        "comparison_cohort_policy": {
            "full_valid_target_rows_reported_separately": True,
            "all_model_shared_cohort_requires_finite_persistence": True,
            "station_date_and_actual_aqi_alignment_verified": True,
            "persistence_missing_current_aqi_not_imputed": True,
        },
        "diagnostics": {
            "csv_files": {
                filename: str(Path(diagnostics_directory) / filename)
                for filename in diagnostics
            },
            "cv_prediction_file": str(cv_predictions_path),
            "2024_prediction_file": str(validation_predictions_path),
        },
    }
    _write_outputs(
        report=report,
        cv_predictions=cv_predictions,
        validation_predictions=validation_predictions,
        diagnostics=diagnostics,
        report_path=Path(report_path),
        cv_predictions_path=Path(cv_predictions_path),
        validation_predictions_path=Path(validation_predictions_path),
        diagnostics_directory=Path(diagnostics_directory),
    )
    LOGGER.info(
        "Wrote two-stage AQI evaluation report to %s; selected %s.",
        report_path,
        selected_approach,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_EXPERIMENTAL_DATASET)
    parser.add_argument("--tuning-report", type=Path, default=DEFAULT_TUNING_REPORT)
    parser.add_argument("--cv-comparison", type=Path, default=DEFAULT_CV_COMPARISON)
    parser.add_argument(
        "--tuned-2024-predictions",
        type=Path,
        default=DEFAULT_TUNED_2024_PREDICTIONS,
    )
    parser.add_argument(
        "--persistence-2024-predictions",
        type=Path,
        default=DEFAULT_PERSISTENCE_2024_PREDICTIONS,
    )
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--cv-predictions", type=Path, default=DEFAULT_CV_PREDICTIONS)
    parser.add_argument(
        "--validation-predictions",
        type=Path,
        default=DEFAULT_2024_PREDICTIONS,
    )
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
    run_two_stage_evaluation(
        dataset_path=args.dataset,
        tuning_report_path=args.tuning_report,
        cv_comparison_path=args.cv_comparison,
        tuned_2024_predictions_path=args.tuned_2024_predictions,
        persistence_2024_predictions_path=args.persistence_2024_predictions,
        report_path=args.report,
        cv_predictions_path=args.cv_predictions,
        validation_predictions_path=args.validation_predictions,
        diagnostics_directory=args.diagnostics_directory,
    )


if __name__ == "__main__":
    main()
