"""Unit and API tests for the Phase 1 FastAPI application."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from api.config import Settings
from api.dependencies import (
    get_database_dependency,
    get_matcher_dependency,
    get_settings_dependency,
)
from api.main import app
from api.schemas import CandidateEvidence
from api.services.reason_codes import ReasonCode


class FakeDatabase:
    def __init__(self, *, configured: bool, healthy: bool = True) -> None:
        self.configured = configured
        self.healthy = healthy
        self.calls = 0

    def check(self) -> bool:
        self.calls += 1
        return self.healthy


class FakeMatcher:
    def __init__(
        self,
        results: list[dict[str, object]] | None = None,
        *,
        mode: str = "stub",
        model_version: str | None = None,
        error: Exception | None = None,
    ) -> None:
        self.results = results or []
        self.mode = mode
        self.model_version = model_version
        self.error = error
        self.last_record: object | None = None

    def find_matches(self, record: object, k: int) -> list[dict[str, object]]:
        self.last_record = record
        if self.error:
            raise self.error
        return self.results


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


def test_openapi_documents_match_endpoint(client: TestClient) -> None:
    response = client.get("/openapi.json")

    assert response.status_code == 200
    assert "post" in response.json()["paths"]["/match"]


def test_match_returns_stub_fixture_with_explicit_mode(client: TestClient) -> None:
    response = client.post(
        "/match",
        json={"record_id": "SYN_QUERY_HIGH", "first_name": "Synthetic", "k": 5},
    )

    assert response.status_code == 200
    assert response.json() == {
        "matcher_mode": "stub",
        "model_version": None,
        "total_matches": 1,
        "matches": [
            {
                "record_id": "SYN_REC_001",
                "score": 0.97,
                "band": "auto_match",
                "features": {
                    "name_similarity": 0.98,
                    "dob_match": True,
                    "phone_match": True,
                },
                "reasons": [
                    {
                        "code": "NAME_HIGH_SIMILARITY",
                        "message": "Patient names are highly similar.",
                        "category": "positive",
                    },
                    {
                        "code": "DOB_EXACT_MATCH",
                        "message": "Dates of birth are identical.",
                        "category": "positive",
                    },
                    {
                        "code": "PHONE_EXACT_MATCH",
                        "message": "Phone numbers match.",
                        "category": "positive",
                    },
                ],
                "requires_review": False,
                "safety_flags": [],
                "recommended_action": "auto_match_eligible",
            }
        ],
    }


def test_match_returns_ambiguous_and_no_match_fixtures(client: TestClient) -> None:
    ambiguous = client.post("/match", json={"record_id": "SYN_QUERY_AMBIGUOUS"})
    none = client.post("/match", json={"record_id": "SYN_QUERY_NONE"})

    assert ambiguous.status_code == 200
    assert ambiguous.json()["total_matches"] == 2
    assert ambiguous.json()["matches"][0]["band"] == "review"
    assert ambiguous.json()["matches"][0]["recommended_action"] == "manual_review"
    assert (
        ambiguous.json()["matches"][0]["score"]
        > ambiguous.json()["matches"][1]["score"]
    )
    assert none.status_code == 200
    assert none.json()["total_matches"] == 0
    assert none.json()["matches"] == []


def test_match_returns_low_confidence_band(client: TestClient) -> None:
    response = client.post("/match", json={"record_id": "SYN_QUERY_LOW"})

    assert response.status_code == 200
    candidate = response.json()["matches"][0]
    assert candidate["score"] == 0.36
    assert candidate["band"] == "no_match"
    assert candidate["recommended_action"] == "no_match"


def test_conflicting_stub_candidate_keeps_score_but_requires_review(
    client: TestClient,
) -> None:
    response = client.post("/match", json={"record_id": "SYN_QUERY_CONFLICT"})

    assert response.status_code == 200
    candidate = response.json()["matches"][0]
    assert candidate["score"] == 0.98
    assert candidate["band"] == "auto_match"
    assert candidate["requires_review"] is True
    assert candidate["recommended_action"] == "manual_review"


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"first_name": "   "},
        {"record_id": "SYN_QUERY_HIGH", "last_name": " \t "},
        {"first_name": "Alice", "date_of_birth": "2023-02-29"},
        {"first_name": "Alice", "date_of_birth": "2999-01-01"},
        {"first_name": "Alice", "k": 0},
        {"first_name": "Alice", "k": 51},
        {"first_name": "Alice", "k": 1.5},
        {"first_name": "Alice", "k": True},
    ],
)
def test_match_rejects_invalid_request_with_422(
    client: TestClient, payload: dict[str, object]
) -> None:
    response = client.post("/match", json=payload)

    assert response.status_code == 422


def test_match_accepts_missing_optional_fields(client: TestClient) -> None:
    response = client.post("/match", json={"record_id": "SYN_QUERY_MINIMAL"})

    assert response.status_code == 200
    assert response.json()["total_matches"] == 1


def test_match_preserves_phone_and_postal_leading_zeroes(client: TestClient) -> None:
    matcher = FakeMatcher(
        [{"record_id": "SYN_REC_040", "score": 0.63, "band": "no_match"}]
    )
    app.dependency_overrides[get_matcher_dependency] = lambda: matcher
    response = client.post(
        "/match",
        json={
            "record_id": "SYN_QUERY_MINIMAL",
            "phone_number": "0012345678",
            "postal_code": "00501",
        },
    )

    assert response.status_code == 200
    assert response.json()["total_matches"] == 1
    assert matcher.last_record == {
        "record_id": "SYN_QUERY_MINIMAL",
        "phone_number": "0012345678",
        "postal_code": "00501",
    }


def test_match_sorts_candidates_and_enforces_limit(client: TestClient) -> None:
    matcher = FakeMatcher(
        [
            {"record_id": "SYN_REC_002", "score": 0.5, "band": "no_match"},
            {"record_id": "SYN_REC_001", "score": 0.9, "band": "review"},
            {"record_id": "SYN_REC_003", "score": 0.7, "band": "review"},
        ]
    )
    app.dependency_overrides[get_matcher_dependency] = lambda: matcher

    response = client.post("/match", json={"first_name": "Synthetic", "k": 2})

    assert response.status_code == 200
    assert [match["record_id"] for match in response.json()["matches"]] == [
        "SYN_REC_001",
        "SYN_REC_003",
    ]
    assert response.json()["total_matches"] == 2


def test_match_computes_safety_review_for_high_score_conflict(
    client: TestClient,
) -> None:
    matcher = FakeMatcher(
        [
            {
                "record_id": "SYN_REC_CONFLICT",
                "score": 0.97,
                "features": {
                    "name_exact_match": True,
                    "dob_match": True,
                    "identifier_conflict": True,
                },
            }
        ]
    )
    app.dependency_overrides[get_matcher_dependency] = lambda: matcher

    response = client.post("/match", json={"first_name": "Synthetic"})

    assert response.status_code == 200
    candidate = response.json()["matches"][0]
    assert candidate["score"] == 0.97
    assert candidate["band"] == "auto_match"
    assert candidate["requires_review"] is True
    assert candidate["recommended_action"] == "manual_review"
    assert ReasonCode.CONFLICTING_IDENTIFIERS.value in candidate["safety_flags"]
    assert ReasonCode.CONFLICTING_IDENTIFIERS.value in [
        reason["code"] for reason in candidate["reasons"]
    ]


def test_high_score_without_supporting_features_requires_review(
    client: TestClient,
) -> None:
    app.dependency_overrides[get_matcher_dependency] = lambda: FakeMatcher(
        [{"record_id": "SYN_REC_NO_EVIDENCE", "score": 0.98, "features": {}}]
    )

    response = client.post("/match", json={"first_name": "Synthetic"})

    assert response.status_code == 200
    candidate = response.json()["matches"][0]
    assert candidate["score"] == 0.98
    assert candidate["band"] == "auto_match"
    assert candidate["requires_review"] is True
    assert candidate["recommended_action"] == "manual_review"
    assert "INSUFFICIENT_INFORMATION" in candidate["safety_flags"]


def test_null_features_are_unknown_not_a_confirmed_mismatch(client: TestClient) -> None:
    app.dependency_overrides[get_matcher_dependency] = lambda: FakeMatcher(
        [
            {
                "record_id": "SYN_REC_UNKNOWN_FEATURES",
                "score": 0.80,
                "features": {"dob_match": None, "phone_match": None},
            }
        ]
    )

    response = client.post("/match", json={"first_name": "Synthetic"})

    assert response.status_code == 200
    candidate = response.json()["matches"][0]
    assert candidate["features"] == {"dob_match": None, "phone_match": None}
    assert candidate["requires_review"] is True
    assert [reason["code"] for reason in candidate["reasons"]] == [
        "INSUFFICIENT_INFORMATION"
    ]


def test_match_uses_configured_score_thresholds(client: TestClient) -> None:
    matcher = FakeMatcher(
        [
            {
                "record_id": "SYN_REC_CUSTOM",
                "score": 0.63,
                "features": {"name_exact_match": True},
            }
        ]
    )
    app.dependency_overrides[get_matcher_dependency] = lambda: matcher
    app.dependency_overrides[get_settings_dependency] = lambda: Settings(
        review_threshold=0.60, auto_match_threshold=0.90
    )

    response = client.post("/match", json={"first_name": "Synthetic"})

    assert response.status_code == 200
    assert response.json()["matches"][0]["band"] == "review"


def test_match_rejects_matcher_band_that_disagrees_with_thresholds(
    client: TestClient,
) -> None:
    app.dependency_overrides[get_matcher_dependency] = lambda: FakeMatcher(
        [{"record_id": "SYN_REC_BAD_BAND", "score": 0.97, "band": "review"}]
    )

    response = client.post("/match", json={"first_name": "Synthetic"})

    assert response.status_code == 500


@pytest.mark.parametrize(
    "candidate",
    [
        {"record_id": "SYN_REC_001", "score": 1.01, "band": "review"},
        {"record_id": "SYN_REC_001", "score": float("nan"), "band": "review"},
        {"record_id": "bad id", "score": 0.5, "band": "review"},
    ],
)
def test_match_hides_invalid_matcher_output(
    client: TestClient, candidate: dict[str, object]
) -> None:
    app.dependency_overrides[get_matcher_dependency] = lambda: FakeMatcher([candidate])

    response = client.post("/match", json={"first_name": "Synthetic"})

    assert response.status_code == 500
    assert response.json()["detail"] == "Matching failed due to an internal error."


def test_match_hides_unexpected_matcher_exception(client: TestClient) -> None:
    app.dependency_overrides[get_matcher_dependency] = lambda: FakeMatcher(
        error=RuntimeError("sensitive internal detail")
    )

    response = client.post("/match", json={"first_name": "Synthetic"})

    assert response.status_code == 500
    assert "sensitive internal detail" not in response.text


def test_match_returns_503_without_silent_stub_fallback(client: TestClient) -> None:
    app.dependency_overrides[get_settings_dependency] = lambda: Settings(
        matcher_mode="ml"
    )

    response = client.post("/match", json={"record_id": "SYN_QUERY_HIGH"})

    assert response.status_code == 503
    assert "SYN_REC_001" not in response.text


def test_matcher_dependency_can_be_overridden_with_fake_real_matcher(
    client: TestClient,
) -> None:
    app.dependency_overrides[get_matcher_dependency] = lambda: FakeMatcher(
        [{"record_id": "SYN_REAL_001", "score": 0.88, "band": "review"}],
        mode="ml",
        model_version="team-build-7",
    )

    response = client.post("/match", json={"first_name": "Synthetic"})

    assert response.status_code == 200
    assert response.json()["matcher_mode"] == "ml"
    assert response.json()["model_version"] == "team-build-7"


def test_candidate_schema_rejects_non_finite_feature_values() -> None:
    with pytest.raises(ValueError):
        CandidateEvidence.model_validate(
            {
                "record_id": "SYN_REC_001",
                "score": 0.8,
                "band": "review",
                "features": {"name_similarity": float("inf")},
            }
        )
