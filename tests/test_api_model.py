"""Model metadata endpoint tests."""

from __future__ import annotations

from src.models.candidate_03 import (
    CANDIDATE_ID,
    ESTIMATOR_CONFIGURATION,
    FEATURE_NAMES,
    MODEL_NAME,
    MODEL_VERSION,
    TARGET_COLUMN,
)
from src.api.schemas import ModelInfoResponse, TrainingDateRange


def test_model_info_reports_frozen_model_definition_without_paths(
    client_for, fake_service
) -> None:
    with client_for(fake_service) as client:
        response = client.get("/model/info")

    assert response.status_code == 200
    info = response.json()
    assert info["model_name"] == MODEL_NAME
    assert info["model_version"] == MODEL_VERSION
    assert info["candidate_id"] == CANDIDATE_ID
    assert info["target_column"] == TARGET_COLUMN
    assert info["feature_count"] == 41
    assert info["ordered_feature_names"] == list(FEATURE_NAMES)
    assert info["estimator_configuration"] == dict(ESTIMATOR_CONFIGURATION)
    assert info["training_date_range"] is None
    assert "path" not in response.text.lower()


def test_model_info_is_unavailable_until_model_is_ready(client_for) -> None:
    with client_for() as client:
        response = client.get("/model/info")

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "model_not_ready"


def test_available_training_date_range_is_reported_without_artifact_path(
    client_for, fake_service
) -> None:
    from src.api.main import create_app
    from fastapi.testclient import TestClient

    model_info = ModelInfoResponse(
        model_name=MODEL_NAME,
        model_version=MODEL_VERSION,
        candidate_id=CANDIDATE_ID,
        target_column=TARGET_COLUMN,
        feature_count=len(FEATURE_NAMES),
        ordered_feature_names=list(FEATURE_NAMES),
        estimator_configuration=dict(ESTIMATOR_CONFIGURATION),
        training_date_range=TrainingDateRange(
            origin_start="2018-01-01",
            origin_end="2023-12-31",
            target_start="2018-01-02",
            target_end="2024-01-01",
        ),
    )
    with TestClient(
        create_app(
            service_factory=lambda: fake_service,
            model_info_loader=lambda: model_info,
        )
    ) as client:
        response = client.get("/model/info")

    assert response.status_code == 200
    assert response.json()["training_date_range"] == {
        "origin_start": "2018-01-01",
        "origin_end": "2023-12-31",
        "target_start": "2018-01-02",
        "target_end": "2024-01-01",
    }
    assert "path" not in response.text.lower()
