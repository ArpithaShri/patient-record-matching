"""Unit and API tests for the Phase 1 FastAPI application."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from api.config import Settings
from api.dependencies import get_database_dependency, get_settings_dependency
from api.main import app


class FakeDatabase:
    def __init__(self, *, configured: bool, healthy: bool = True) -> None:
        self.configured = configured
        self.healthy = healthy
        self.calls = 0

    def check(self) -> bool:
        self.calls += 1
        return self.healthy


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_health_reports_development_without_claiming_database_connection(
    client: TestClient,
) -> None:
    database = FakeDatabase(configured=False)
    app.dependency_overrides[get_database_dependency] = lambda: database
    app.dependency_overrides[get_settings_dependency] = lambda: Settings(
        app_environment="development", database_required=None
    )

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "mode": "development",
        "database": "not_configured",
    }
    assert database.calls == 0


def test_health_reports_database_connection_when_configured(client: TestClient) -> None:
    database = FakeDatabase(configured=True)
    app.dependency_overrides[get_database_dependency] = lambda: database

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["mode"] == "database_connected"
    assert response.json()["database"] == "connected"
    assert database.calls == 1


def test_health_returns_503_when_required_database_is_unavailable(
    client: TestClient,
) -> None:
    database = FakeDatabase(configured=True, healthy=False)
    app.dependency_overrides[get_database_dependency] = lambda: database

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {
        "status": "not_ready",
        "mode": "database_unavailable",
        "database": "unavailable",
    }


def test_health_returns_503_when_database_is_explicitly_required_but_unconfigured(
    client: TestClient,
) -> None:
    app.dependency_overrides[get_database_dependency] = lambda: FakeDatabase(
        configured=False
    )
    app.dependency_overrides[get_settings_dependency] = lambda: Settings(
        database_required=True
    )

    response = client.get("/health")

    assert response.status_code == 503


def test_health_production_without_database_is_not_ready(client: TestClient) -> None:
    app.dependency_overrides[get_database_dependency] = lambda: FakeDatabase(
        configured=False
    )
    app.dependency_overrides[get_settings_dependency] = lambda: Settings(
        app_environment="production", database_required=None
    )

    response = client.get("/health")

    assert response.status_code == 503


def test_version_returns_real_build_metadata_fields(client: TestClient) -> None:
    app.dependency_overrides[get_settings_dependency] = lambda: Settings(
        app_version="0.4.2",
        model_version=None,
        matcher_mode="stub",
    )

    response = client.get("/version")

    assert response.status_code == 200
    body = response.json()
    assert body["application_version"] == "0.4.2"
    assert body["model_version"] is None
    assert body["matcher_mode"] == "stub"
    assert body["git_commit_sha"] is None or len(body["git_commit_sha"]) == 40


def test_swagger_documentation_is_available(client: TestClient) -> None:
    response = client.get("/docs")

    assert response.status_code == 200
    assert "PatientGraph AI" in response.text
