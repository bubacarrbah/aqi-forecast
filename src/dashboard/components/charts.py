"""Interactive, consistently styled Plotly charts."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.dashboard.utils.aqi_display import (
    AQI_CATEGORIES,
    OUT_OF_RANGE_LABEL,
    aqi_category,
    category_color_map,
)
from src.dashboard.utils.visualization import (
    NAVY,
    TEAL,
    apply_chart_theme,
    downsample,
)


def forecast_comparison(predictions: pd.DataFrame):
    frame = predictions.sort_values("predicted_aqi", ascending=True)
    frame["category"] = frame["predicted_aqi"].map(aqi_category)
    colors = category_color_map()
    frame["color"] = frame["category"].map(colors).fillna("#6D7885")
    frame["station_label"] = frame.apply(
        lambda row: f"{row['station_name']} · {row['station_id']}", axis=1
    )
    figure = go.Figure(
        go.Bar(
            x=frame["predicted_aqi"],
            y=frame["station_label"],
            orientation="h",
            marker={"color": frame["color"]},
            text=frame["category"],
            textposition="outside",
            customdata=frame[["station_id", "target_date"]].to_numpy(),
            hovertemplate=(
                "<b>%{y}</b><br>Predicted AQI: %{x:.1f}<br>"
                "Target date: %{customdata[1]}<br>Category: %{text}<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        title="Station forecasts · predicted, not observed",
        xaxis_title="Predicted AQI (points)",
        yaxis_title="Monitoring station",
    )
    figure.update_layout(showlegend=False)
    return apply_chart_theme(figure, height=max(360, min(780, 34 * len(frame) + 100)))


def category_distribution(predictions: pd.DataFrame):
    frame = predictions.copy()
    frame["category"] = frame["predicted_aqi"].map(aqi_category)
    order = [label for label, _upper, _color in AQI_CATEGORIES]
    if (frame["category"] == OUT_OF_RANGE_LABEL).any():
        order.append(OUT_OF_RANGE_LABEL)
    counts = frame["category"].value_counts().reindex(order, fill_value=0)
    colors = category_color_map()
    figure = go.Figure(
        go.Bar(
            x=counts.values,
            y=counts.index,
            orientation="h",
            marker_color=[colors.get(name, "#6D7885") for name in counts.index],
            text=counts.values,
            textposition="outside",
            hovertemplate="%{y}: %{x} stations<extra></extra>",
        )
    )
    figure.update_layout(title="Forecast distribution by CPCB AQI category")
    figure.update_xaxes(title="Stations", dtick=1)
    figure.update_yaxes(title="CPCB display category")
    return apply_chart_theme(figure)


def historical_pollutant_series(
    frame: pd.DataFrame, pollutant: str, station_name: str
):
    sampled = downsample(frame.sort_values("timestamp"))
    figure = px.line(
        sampled,
        x="timestamp",
        y=pollutant,
        title=f"{pollutant} · {station_name}",
        labels={"timestamp": "Observation time (IST)", pollutant: pollutant},
        color_discrete_sequence=[TEAL],
    )
    figure.update_traces(connectgaps=False)
    return apply_chart_theme(figure)


def historical_aqi_series(frame: pd.DataFrame, station_name: str):
    figure = px.line(
        frame,
        x="date",
        y="aqi",
        title=f"Historical daily AQI · {station_name}",
        labels={"date": "Date", "aqi": "CPCB AQI"},
        color_discrete_sequence=[NAVY],
        hover_data=["aqi_status", "dominant_pollutant"],
    )
    figure.update_traces(connectgaps=False)
    return apply_chart_theme(figure)


def missingness_chart(
    missingness: dict[str, int],
    row_count: int,
    invalidity: dict[str, int] | None = None,
):
    invalidity = invalidity or {}
    frame = pd.DataFrame(
        [
            {
                "Measurement": name,
                "Missing observations": missing,
                "Invalid observations": invalidity.get(name, 0),
                "Completeness (%)": (
                    100.0
                    * (row_count - missing - invalidity.get(name, 0))
                    / row_count
                    if row_count
                    else 0
                ),
            }
            for name, missing in missingness.items()
        ]
    ).sort_values("Completeness (%)")
    figure = px.bar(
        frame,
        x="Completeness (%)",
        y="Measurement",
        orientation="h",
        color_discrete_sequence=[TEAL],
        hover_data=["Missing observations", "Invalid observations"],
        title="Usable measurement coverage in uploaded observations",
    )
    figure.update_xaxes(range=[0, 100], ticksuffix="%")
    figure.update_yaxes(title=None)
    return apply_chart_theme(figure, height=max(350, len(frame) * 28 + 100))


def observation_coverage(frame: pd.DataFrame):
    coverage = (
        frame.assign(local_date=frame["timestamp"].dt.date)
        .groupby("local_date", sort=True)
        .size()
        .rename("Observation rows")
        .reset_index()
    )
    figure = px.bar(
        coverage,
        x="local_date",
        y="Observation rows",
        title="Uploaded observation coverage by day",
        labels={"local_date": "Date (IST)"},
        color_discrete_sequence=[TEAL],
    )
    return apply_chart_theme(figure)
