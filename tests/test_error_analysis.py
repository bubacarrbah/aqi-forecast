"""Tests for comparative AQI forecast error diagnostics."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.evaluation.error_analysis import (
    MODEL_NAMES,
    analyze_prediction_frames,
    calculate_error_metrics,
    category_performance_table,
    classify_aqi,
    largest_error_table,
    monthly_performance_table,
    normalize_prediction_frame,
    station_performance_table,
    validate_identical_cohorts,
)


def _prediction_frame(
    model: str,
    stations: list[str] | None = None,
    dates: list[str] | None = None,
    actual: list[float | None] | None = None,
    predicted: list[float | None] | None = None,
) -> pd.DataFrame:
    stations = stations or ["station-1", "station-2"]
    dates = dates or ["2024-01-01", "2024-01-02"]
    actual = actual or [45.0, 150.0]
    predicted = predicted or [50.0, 130.0]
    frame = pd.DataFrame(
        {
            "station_id": stations,
            "date": dates,
        }
    )
    if model == "persistence":
        frame["aqi_next_day"] = actual
        frame["prediction"] = predicted
    else:
        frame["actual_aqi"] = actual
        frame["predicted_aqi"] = predicted
    return frame


def _normalized_frames():
    return {
        model: normalize_prediction_frame(
            model, "validation", _prediction_frame(model)
        )[0]
        for model in MODEL_NAMES
    }


def test_cpcb_aqi_categories_cover_boundaries_and_out_of_range_values() -> None:
    assert [classify_aqi(value) for value in [0, 50, 51, 100, 101, 200, 201, 300, 301, 400, 401, 500]] == [
        "Good",
        "Good",
        "Satisfactory",
        "Satisfactory",
        "Moderate",
        "Moderate",
        "Poor",
        "Poor",
        "Very Poor",
        "Very Poor",
        "Severe",
        "Severe",
    ]
    assert classify_aqi(-1) == "Outside CPCB range"
    assert classify_aqi(501) == "Outside CPCB range"
    assert classify_aqi(np.inf) is None


def test_error_metrics_and_prediction_error_sign_are_correct() -> None:
    metrics = calculate_error_metrics([100, 200, 300], [110, 180, 330])
    assert metrics["mae"] == pytest.approx(20)
    assert metrics["rmse"] == pytest.approx(np.sqrt(1400 / 3))
    assert metrics["mean_prediction_error"] == pytest.approx(20 / 3)
    assert metrics["median_absolute_error"] == pytest.approx(20)
    assert metrics["p90_absolute_error"] == pytest.approx(28)
    assert metrics["p95_absolute_error"] == pytest.approx(29)
    assert metrics["maximum_absolute_error"] == pytest.approx(30)

    normalized, _ = normalize_prediction_frame(
        "linear_regression",
        "validation",
        _prediction_frame(
            "linear_regression",
            actual=[100],
            predicted=[110],
            stations=["station-1"],
            dates=["2024-01-01"],
        ),
    )
    assert normalized.iloc[0]["prediction_error"] == 10


def test_station_grouping_and_largest_error_selection() -> None:
    normalized = {}
    for model in MODEL_NAMES:
        frame = _prediction_frame(
            model,
            stations=["station-1", "station-1", "station-2"],
            dates=["2024-01-01", "2024-01-02", "2024-01-03"],
            actual=[100, 200, 300],
            predicted=[105, 240, 280],
        )
        normalized[model] = normalize_prediction_frame(
            model, "validation", frame
        )[0]
    normalized_all = {
        "validation": normalized,
        "test": normalized,
    }

    station_table = station_performance_table(
        normalized_all, comparative_analysis_available=True
    )
    assert len(
        station_table.loc[
            (station_table["partition"] == "validation")
            & (station_table["model"] == "persistence")
        ]
    ) == 2
    station_one = station_table.loc[
        (station_table["model"] == "persistence")
        & (station_table["station_id"] == "station-1")
    ].iloc[0]
    assert station_one["observation_count"] == 2
    assert station_one["mae"] == pytest.approx(22.5)

    errors = largest_error_table(normalized_all, limit=1)
    persistence_error = errors.loc[errors["model"] == "persistence"].iloc[0]
    assert persistence_error["station_id"] == "station-1"
    assert persistence_error["absolute_error"] == 40


def test_month_groups_by_target_month_and_preserves_month_order() -> None:
    normalized = {}
    frame = _prediction_frame(
        "persistence",
        stations=["station-1", "station-1"],
        dates=["2024-12-31", "2024-01-31"],
        actual=[100, 150],
        predicted=[110, 160],
    )
    for model in MODEL_NAMES:
        if model != "persistence":
            frame = frame.rename(
                columns={"aqi_next_day": "actual_aqi", "prediction": "predicted_aqi"}
            )
        normalized[model] = normalize_prediction_frame(
            model, "validation", frame
        )[0]
    table = monthly_performance_table(
        {"validation": normalized, "test": normalized}
    )
    val = table.loc[
        (table["partition"] == "validation")
        & (table["model"] == "persistence")
        & (table["observation_count"] > 0),
        "target_month",
    ].tolist()
    assert val == [1, 2]
    assert table.loc[table["partition"] == "validation", "target_month"].tolist()[:12] == list(
        range(1, 13)
    )


def test_cohort_validation_reports_row_and_actual_mismatches() -> None:
    frames = _normalized_frames()
    mismatch = _prediction_frame(
        "xgboost",
        stations=["station-1", "station-3"],
        actual=[46.0, 150.0],
        predicted=[50.0, 130.0],
    )
    frames["xgboost"] = normalize_prediction_frame(
        "xgboost", "validation", mismatch
    )[0]

    result = validate_identical_cohorts(frames)

    assert result["identical_across_all_models"] is False
    assert result["comparative_metrics_available"] is False
    assert result["models"]["xgboost"]["missing_rows_vs_persistence"] == 1
    assert result["models"]["xgboost"]["extra_rows_vs_persistence"] == 1
    assert result["models"]["xgboost"]["actual_value_mismatches"] == 1


def test_normalization_counts_missing_and_invalid_values() -> None:
    frame = _prediction_frame(
        "linear_regression",
        stations=["station-1", None, "station-3"],
        dates=["2024-01-01", "bad-date", "2024-01-03"],
        actual=[100, 200, np.nan],
        predicted=[110, np.inf, 30],
    )
    normalized, summary = normalize_prediction_frame(
        "linear_regression", "validation", frame
    )

    assert summary["input_rows"] == 3
    assert summary["valid_rows"] == 1
    assert summary["invalid_rows_excluded_from_metrics"] == 2
    assert summary["invalid_value_counts"]["missing_station_id"] == 1
    assert summary["invalid_value_counts"]["invalid_date"] == 1
    assert normalized["valid_for_metrics"].tolist() == [True, False, False]


def test_empty_inputs_return_empty_metrics_and_write_diagnostics(tmp_path) -> None:
    required_frames = {
        "persistence": pd.DataFrame(
            columns=["station_id", "date", "aqi_next_day", "prediction"]
        ),
        **{
            model: pd.DataFrame(
                columns=["station_id", "date", "actual_aqi", "predicted_aqi"]
            )
            for model in ("linear_regression", "random_forest", "xgboost")
        },
    }
    report_path = tmp_path / "model_error_analysis.json"
    diagnostics = tmp_path / "diagnostics"
    figures = tmp_path / "figures"

    report = analyze_prediction_frames(
        {"validation": required_frames, "test": required_frames},
        report_path=report_path,
        diagnostics_dir=diagnostics,
        figures_dir=figures,
    )

    assert report["comparative_metrics_available"] is True
    assert report["overall_performance"]["validation"]["persistence"]["mae"] is None
    assert report_path.is_file()
    assert len(list(diagnostics.glob("*.csv"))) == 4
    assert len(list(figures.glob("*.png"))) == 5
    saved_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved_report["partitions_analyzed"] == ["validation", "test"]


def test_category_performance_marks_low_count_groups_insufficient() -> None:
    normalized = _normalized_frames()
    table = category_performance_table(
        {"validation": normalized, "test": normalized}
    )
    good = table.loc[
        (table["partition"] == "validation")
        & (table["model"] == "persistence")
        & (table["aqi_category"] == "Good")
    ].iloc[0]
    assert good["observation_count"] == 1
    assert bool(good["insufficient_observations"])


def test_empty_metric_inputs_are_reported_without_errors() -> None:
    assert calculate_error_metrics([], []) == {
        "mae": None,
        "rmse": None,
        "r2": None,
        "mean_prediction_error": None,
        "median_absolute_error": None,
        "p90_absolute_error": None,
        "p95_absolute_error": None,
        "maximum_absolute_error": None,
    }
