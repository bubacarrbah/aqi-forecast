from __future__ import annotations

from src.dashboard import config


def test_dashboard_config_reads_streamlit_secret_when_environment_is_unset(
    monkeypatch,
) -> None:
    monkeypatch.delenv("AQI_API_BASE_URL", raising=False)
    monkeypatch.setattr(
        config, "_streamlit_api_base_url", lambda: "https://api.example.test"
    )

    dashboard = config.DashboardConfig.from_environment()

    assert dashboard.api_base_url == "https://api.example.test"


def test_dashboard_environment_url_takes_precedence_over_streamlit_secret(
    monkeypatch,
) -> None:
    monkeypatch.setenv("AQI_API_BASE_URL", "https://env.example.test/")
    monkeypatch.setattr(
        config, "_streamlit_api_base_url", lambda: "https://secret.example.test"
    )

    dashboard = config.DashboardConfig.from_environment()

    assert dashboard.api_base_url == "https://env.example.test"
