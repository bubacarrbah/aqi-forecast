"""Dashboard runtime configuration."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlparse

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError


DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"
INDIA_TIMEZONE = "Asia/Kolkata"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_UPLOAD_ROWS = 200_000
MAX_API_OBSERVATIONS = 10_000


@dataclass(frozen=True)
class DashboardConfig:
    api_base_url: str
    connect_timeout_seconds: float
    read_timeout_seconds: float
    max_upload_bytes: int = MAX_UPLOAD_BYTES
    max_upload_rows: int = MAX_UPLOAD_ROWS
    max_api_observations: int = MAX_API_OBSERVATIONS

    @classmethod
    def from_environment(cls) -> DashboardConfig:
        """Read and validate API endpoint and timeout environment settings."""
        configured_url = os.getenv("AQI_API_BASE_URL")
        if configured_url is None:
            configured_url = _streamlit_api_base_url()
        base_url = (configured_url or DEFAULT_API_BASE_URL).strip().rstrip("/")
        parsed = urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("AQI_API_BASE_URL must be an absolute HTTP(S) URL.")
        if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
            raise ValueError("AQI_API_BASE_URL must not include a path or query.")

        connect_timeout = _positive_float(
            os.getenv("AQI_API_CONNECT_TIMEOUT_SECONDS", "3"),
            "AQI_API_CONNECT_TIMEOUT_SECONDS",
        )
        read_timeout = _positive_float(
            os.getenv("AQI_API_READ_TIMEOUT_SECONDS", "30"),
            "AQI_API_READ_TIMEOUT_SECONDS",
        )
        return cls(
            api_base_url=base_url,
            connect_timeout_seconds=connect_timeout,
            read_timeout_seconds=read_timeout,
        )


def _streamlit_api_base_url() -> str | None:
    """Read the Community Cloud setting when no environment variable is set."""
    try:
        settings = st.secrets.get("aqi", {})
    except StreamlitSecretNotFoundError:
        return None
    if not isinstance(settings, Mapping):
        raise ValueError("Streamlit secrets section [aqi] must be a table.")
    value = settings.get("api_base_url")
    if value is not None and not isinstance(value, str):
        raise ValueError("Streamlit secret aqi.api_base_url must be a string.")
    return value


def _positive_float(raw_value: str, setting: str) -> float:
    try:
        value = float(raw_value)
    except ValueError as error:
        raise ValueError(f"{setting} must be a positive number.") from error
    if value <= 0 or value == float("inf") or value != value:
        raise ValueError(f"{setting} must be a finite positive number.")
    return value
