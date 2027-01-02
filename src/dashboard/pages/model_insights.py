"""Candidate 03 metadata and verified historical evaluation context."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from src.dashboard.api_client import APIClient, APIClientError
from src.dashboard.components.empty_states import model_not_ready
from src.dashboard.config import DashboardConfig
from src.dashboard.utils.visualization import TEAL, apply_chart_theme


PROJECT_ROOT = Path(__file__).resolve().parents[3]
EVALUATION_REPORT = PROJECT_ROOT / "reports" / "xgboost_tuning_2024_evaluation.json"
SHAP_REPORT = PROJECT_ROOT / "reports" / "interpretability" / "shap" / "methodology_and_findings.json"
SHAP_IMPORTANCE = PROJECT_ROOT / "reports" / "interpretability" / "shap" / "global_shap_importance.csv"

FEATURE_GROUPS = (
    ("Current AQI", lambda name: name == "aqi_current_day"),
    ("Historical AQI lags", lambda name: name.startswith("aqi_lag_")),
    ("Rolling AQI statistics", lambda name: name.startswith("aqi_rolling_mean_")),
    (
        "Origin-day pollutant and environmental means",
        lambda name: name.endswith("_mean_origin_day"),
    ),
    ("Calendar variables", lambda name: name in {"month", "day_of_week", "day_of_year"}),
    ("AQI trend features", lambda name: name.startswith("aqi_") and "change" in name),
    ("Pollutant trend features", lambda name: "_change_" in name and not name.startswith("aqi_")),
    ("Hourly variability features", lambda name: name.endswith("_std_origin_day")),
)


@st.cache_data(ttl=300, show_spinner=False)
def _cached_model_info(
    base_url: str, connect_timeout: float, read_timeout: float
) -> dict[str, Any]:
    return APIClient(
        base_url,
        connect_timeout_seconds=connect_timeout,
        read_timeout_seconds=read_timeout,
    ).model_info()


def render(config: DashboardConfig, api_status: dict[str, Any]) -> None:
    st.subheader("Serving model metadata")
    if not api_status.get("api_available"):
        st.error("Model metadata is unavailable because the API process cannot be reached.")
        return
    if api_status.get("model_ready") is False:
        model_not_ready()
        return
    if api_status.get("model_ready") is not True:
        st.warning("Model readiness could not be verified by the API.")
        return
    try:
        metadata = _cached_model_info(
            config.api_base_url,
            config.connect_timeout_seconds,
            config.read_timeout_seconds,
        )
    except APIClientError as error:
        st.error(f"Could not retrieve model metadata: {error}")
        return

    first, second, third = st.columns(3)
    first.metric("Model", metadata["model_name"])
    second.metric("Candidate", metadata["candidate_id"])
    third.metric("Version", metadata["model_version"])
    info_left, info_right = st.columns(2)
    info_left.markdown(
        f"- **Target:** `{metadata['target_column']}`\n"
        f"- **Ordered predictor count:** {metadata['feature_count']}\n"
        f"- **Serving source:** FastAPI `/model/info`"
    )
    training = metadata.get("training_date_range")
    if training:
        info_right.markdown(
            f"- **Training origins:** {training['origin_start']} through "
            f"{training['origin_end']}\n"
            f"- **Target dates:** {training['target_start']} through "
            f"{training['target_end']}"
        )
    configuration = metadata["estimator_configuration"]
    with st.expander("Frozen estimator configuration"):
        st.dataframe(
            pd.DataFrame(
                [{"Parameter": name, "Value": value} for name, value in configuration.items()]
            ),
            hide_index=True,
        )

    st.subheader("The 41 ordered predictors")
    feature_names = metadata["ordered_feature_names"]
    grouped = {label: [] for label, _matcher in FEATURE_GROUPS}
    ungrouped = []
    for name in feature_names:
        match = next(
            (label for label, matcher in FEATURE_GROUPS if matcher(name)), None
        )
        (grouped[match] if match else ungrouped).append(name)
    columns = st.columns(2)
    for index, (label, names) in enumerate(grouped.items()):
        if not names:
            continue
        with columns[index % 2].expander(f"{label} · {len(names)}", expanded=False):
            st.markdown("\n".join(f"- `{name}`" for name in names))
    if ungrouped:
        with st.expander(f"Other predictors · {len(ungrouped)}"):
            st.markdown("\n".join(f"- `{name}`" for name in ungrouped))
    if len(feature_names) != 41:
        st.warning(
            f"The serving metadata reports {len(feature_names)} ordered predictors; "
            "the project documentation describes Candidate 03 as a 41-feature model."
        )

    st.subheader("Model benchmarking")
    tuning = _read_json(PROJECT_ROOT / "reports" / "xgboost_tuning_2024_evaluation.json")
    if tuning is None:
        st.info("The saved 2024 model benchmark report is unavailable.")
    else:
        cohort = tuning.get("shared_all_models_cohort", {})
        models = cohort.get("models", {}) if isinstance(cohort, dict) else {}
        benchmark_names = {
            "tuned_xgboost": "Candidate 03 tuned XGBoost",
            "fixed_experimental_xgboost": "Fixed experimental XGBoost",
            "experimental_random_forest": "Experimental Random Forest",
            "baseline_random_forest": "Baseline Random Forest",
            "linear_regression": "Linear Regression",
            "persistence": "Persistence baseline",
        }
        rows = []
        for key, label in benchmark_names.items():
            result = models.get(key)
            if not isinstance(result, dict):
                continue
            metrics = result.get("metrics", {})
            if not isinstance(metrics, dict):
                continue
            rows.append(
                {
                    "Model": label,
                    "MAE": metrics.get("mae"),
                    "RMSE": metrics.get("rmse"),
                    "R²": metrics.get("r2"),
                }
            )
        if rows:
            benchmark = pd.DataFrame(rows)
            st.caption(
                "Shared 2024 validation cohort: "
                f"{cohort.get('evaluated_rows', 'unknown'):,} rows. "
                "Training: 2018–2023. This is a validation comparison, not an untouched holdout."
            )
            st.dataframe(
                benchmark,
                hide_index=True,
                alt="Comparable model MAE, RMSE and R squared on the shared 2024 validation cohort",
            )
            st.echarts_chart(
                {
                    "dataset": {"source": benchmark[["Model", "MAE"]]},
                    "tooltip": {"trigger": "axis"},
                    "xAxis": {"type": "category", "axisLabel": {"rotate": 35}},
                    "yAxis": {"type": "value", "name": "MAE (AQI points)"},
                    "series": [{"type": "bar", "encode": {"x": "Model", "y": "MAE"}}],
                },
                alt="MAE comparison for models on the shared 2024 validation cohort",
            )
            st.caption(
                "Candidate 03 was selected from this chronological model-development "
                "process, with hyperparameters selected using 2021–2023 chronological "
                "folds and the saved 2024 report used for final comparison. The 2024 "
                "period was previously examined and is not described as an untouched holdout."
            )

    severe = tuning.get("severe_event_shared_cohort_metrics", {}) if tuning else {}
    if isinstance(severe, dict) and severe:
        severe_rows = []
        for model, result in severe.items():
            metrics = result.get("metrics", {}) if isinstance(result, dict) else {}
            severe_rows.append(
                {
                    "Model": benchmark_names.get(model, model),
                    "Severe MAE": metrics.get("mae"),
                    "Severe RMSE": metrics.get("rmse"),
                    "Severe observations": result.get("evaluated_observations"),
                }
            )
        st.subheader("Severe-pollution weakness")
        st.dataframe(
            pd.DataFrame(severe_rows),
            hide_index=True,
            alt="Severe-event MAE and RMSE by model on the 2024 shared cohort",
        )
        st.warning(
            "The saved 2024 severe-event cohort shows substantial underprediction "
            "and is not evidence for a reliable severe-day alert system."
        )

    st.subheader("Historical evaluation")
    evaluation = _read_json(EVALUATION_REPORT)
    if evaluation is None:
        st.info("The verified 2024 evaluation report is unavailable in this checkout.")
    else:
        cohort = evaluation.get("shared_all_models_cohort")
        metrics = (
            cohort.get("models", {}).get("tuned_xgboost", {}).get("metrics")
            if isinstance(cohort, dict)
            else None
        )
        if not isinstance(metrics, dict) or not all(
            isinstance(metrics.get(name), (int, float))
            for name in ("mae", "rmse", "r2")
        ):
            st.info(
                "The evaluation report does not contain the expected shared 2024 "
                "validation metrics."
            )
            metrics = None
        if metrics is not None:
            _render_evaluation_metrics(evaluation, cohort, metrics)

    st.subheader("Global SHAP context")
    shap_method = _read_json(SHAP_REPORT)
    if shap_method is None or not SHAP_IMPORTANCE.is_file():
        st.info(
            "No verified SHAP artifact is available. Feature importance is not "
            "invented for this dashboard."
        )
    else:
        importance = pd.read_csv(SHAP_IMPORTANCE).head(10).sort_values(
            "mean_abs_shap", ascending=True
        )
        figure = px.bar(
            importance,
            x="mean_abs_shap",
            y="feature",
            orientation="h",
            color_discrete_sequence=[TEAL],
            title="Top global mean absolute SHAP values · historical 2024 validation",
            labels={
                "mean_abs_shap": "Mean absolute contribution (AQI points)",
                "feature": "Predictor",
            },
        )
        st.plotly_chart(
            apply_chart_theme(figure, height=430),
            key="global_shap_importance",
        )
        st.caption(
            f"TreeSHAP artifact covers {shap_method['methodology']['validation_target_rows']:,} "
            "valid 2024 target rows. Global SHAP summaries describe model attribution "
            "patterns on that evaluation cohort; they are not causal explanations "
            "and do not explain an individual live request."
        )

    with st.expander("Limitations and interpretation"):
        st.markdown(
            "- The model is trained on historical Delhi station data and cannot fully "
            "anticipate changing environmental conditions.\n"
            "- Missing observations can make individual stations ineligible.\n"
            "- Severe AQI events remain challenging, especially when forecasts "
            "underpredict.\n"
            "- Historical validation does not guarantee future accuracy.\n"
            "- SHAP explanations describe model attribution, not causation.\n"
            "- This application does not establish a live CPCB ingestion service."
        )


def _render_evaluation_metrics(
    evaluation: dict[str, Any],
    cohort: dict[str, Any],
    metrics: dict[str, float],
) -> None:
    metric_columns = st.columns(3)
    metric_columns[0].metric("MAE", f"{metrics['mae']:.3f} AQI points")
    metric_columns[1].metric("RMSE", f"{metrics['rmse']:.3f} AQI points")
    metric_columns[2].metric("R²", f"{metrics['r2']:.4f}")
    st.caption(
        f"2024 validation cohort · {cohort['evaluated_rows']:,} valid target rows. "
        f"{evaluation['evaluation_period']} Training origins: "
        f"{evaluation['training_period']}."
    )
    st.markdown(
        "- **MAE** is the average absolute forecast error in AQI points.\n"
        "- **RMSE** gives larger errors more influence because errors are squared "
        "before averaging.\n"
        "- **R²** summarizes explained variation relative to a mean-only reference; "
        "it is not a guarantee of individual forecast accuracy."
    )
    st.warning(
        "Severe-event underprediction is important because large misses can "
        "obscure the most concerning conditions. These historical validation "
        "results are not future-performance guarantees and the 2024 period is "
        "not an untouched holdout."
    )


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        with path.open(encoding="utf-8") as report_file:
            report = json.load(report_file)
    except (OSError, json.JSONDecodeError):
        return None
    return report if isinstance(report, dict) else None
