"""Shared Plotly layout and sampling conventions."""

from __future__ import annotations

import math

import pandas as pd


NAVY = "#172A3A"
TEAL = "#167D83"
MUTED = "#657584"
GRID = "#E8EDF0"
SURFACE = "#FFFFFF"


def apply_chart_theme(figure, *, height: int = 360):
    """Apply a consistent light theme and accessible chart spacing."""
    figure.update_layout(
        height=height,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font={"family": "Inter, Segoe UI, sans-serif", "color": NAVY, "size": 12},
        margin={"l": 8, "r": 18, "t": 48, "b": 12},
        title={"x": 0, "xanchor": "left", "font": {"size": 16, "color": NAVY}},
        legend={"orientation": "h", "y": 1.04, "x": 1, "xanchor": "right"},
        hoverlabel={"bgcolor": SURFACE, "font_color": NAVY},
    )
    figure.update_xaxes(showgrid=False, linecolor=GRID, zeroline=False)
    figure.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False)
    return figure


def downsample(frame: pd.DataFrame, maximum_points: int = 5_000) -> pd.DataFrame:
    """Keep ordered data readable and responsive for large station histories."""
    if len(frame) <= maximum_points:
        return frame
    step = math.ceil(len(frame) / maximum_points)
    sampled = frame.iloc[::step].copy()
    if sampled.index[-1] != frame.index[-1]:
        sampled = pd.concat([sampled, frame.iloc[[-1]]])
    return sampled
