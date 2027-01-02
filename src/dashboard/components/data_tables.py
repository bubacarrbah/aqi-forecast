"""Reusable forecast and quality table rendering."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st


def render_dataframe(frame: pd.DataFrame, *, height: int = 400) -> None:
    st.dataframe(
        frame,
        hide_index=True,
        height=height,
    )


def download_csv(
    rows: list[dict[str, Any]],
    *,
    label: str,
    filename: str,
    key: str,
) -> None:
    frame = pd.DataFrame(rows)
    st.download_button(
        label=label,
        data=frame.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        key=key,
        disabled=frame.empty,
    )
