"""Health and readiness endpoint tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api import __version__
from src.api.main import app as asgi_app
from src.api.main import create_app


def test_health_reports_application_identity_and_version_without_model() -> None:
    with TestClient(create_app()) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "application": "AQI Forecast API",
        "version": __version__,
    }


def test_importing_asgi_app_does_not_load_model() -> None:
    assert not hasattr(asgi_app.state, "prediction_service")


def test_readiness_is_503_when_service_has_not_initialized() -> None:
    with TestClient(create_app()) as client:
        response = client.get("/ready")

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "model_not_ready"


def test_readiness_succeeds_after_service_factory_initializes_once(
    fake_service,
) -> None:
    calls = []

    def factory():
        calls.append("load")
        return fake_service

    with TestClient(create_app(service_factory=factory)) as client:
        response = client.get("/ready")
        health = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"ready": True, "model_initialized": True}
    assert health.status_code == 200
    assert calls == ["load"]


def test_failed_initialization_fails_startup_and_does_not_mark_ready(caplog) -> None:
    def failing_factory():
        raise RuntimeError("artifact checksum mismatch")

    app = create_app(service_factory=failing_factory)

    try:
        with TestClient(app):
            raise AssertionError("startup should fail")
    except RuntimeError as error:
        assert str(error) == "artifact checksum mismatch"

    assert app.state.prediction_service is None
    assert "application initialization failed" in caplog.text


def test_openapi_documents_api_routes(client_for, fake_service) -> None:
    with client_for(fake_service) as client:
        response = client.get("/openapi.json")

    assert response.status_code == 200
    paths = response.json()["paths"]
    assert {"/health", "/ready", "/model/info", "/predictions"} <= set(paths)
