"""Unit and API tests for the Phase 1 FastAPI application."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from api.config import Settings
from api.dependencies import (
    get_database_dependency,
    get_matcher_dependency,
    get_review_repository_dependency,
    get_settings_dependency,
)
from api.main import app
from api.repositories.review_repository import InMemoryReviewRepository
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
        app_environment="production",
        database_required=None,
        review_repository_mode="postgres",
        review_api_key="production-test-key",
        reviewer_id="health-check-reviewer",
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


def test_match_accepts_baseline_teammate_record_format(client: TestClient) -> None:
    matcher = FakeMatcher([{"record_id": "MATCHED_001", "score": 0.81}])
    app.dependency_overrides[get_matcher_dependency] = lambda: matcher
    payload = {
        "source_record_id": "CLIN_B_000027",
        "patient_name": "Mira Patel",
        "date_of_birth": "02/05/1980",
        "gender": "F",
        "phone_number": "555-123-4567",
        "address": "1 Main St",
        "insurance_member_number": "****1234",
        "source_system": "Clinic B",
        "record_date": "2024-01-01",
    }

    response = client.post("/match", json=payload)

    assert response.status_code == 200
    assert response.json()["total_matches"] == 1
    assert response.json()["matches"][0]["record_id"] == "MATCHED_001"
    assert matcher.last_record == {
        "record_id": "CLIN_B_000027",
        "patient_name": "Mira Patel",
        "source_record_id": "CLIN_B_000027",
        "full_name": "Mira Patel",
        "date_of_birth": "02/05/1980",
        "gender": "F",
        "phone_number": "555-123-4567",
        "address": "1 Main St",
        "insurance_member_number": "****1234",
        "source_system": "Clinic B",
        "record_date": "2024-01-01",
    }


def test_match_accepts_source_e_record_format_and_preserves_partial_identifier(
    client: TestClient,
) -> None:
    matcher = FakeMatcher([{"record_id": "MATCHED_001", "score": 0.81}])
    app.dependency_overrides[get_matcher_dependency] = lambda: matcher
    payload = {
        "source_record_id": "TELE_E_000027",
        "full_name": "Mira Patel",
        "dob": "1980-02-05",
        "sex": "female",
        "contact_phone": "+1-555-123-4567",
        "residential_address": "1 Main Street",
        "insurance_partial_id": "PR-XXXXXX",
        "visit_timestamp": "2024-01-01T12:00:00Z",
        "email_address": "mira@example.test",
    }

    response = client.post("/match", json=payload)

    assert response.status_code == 200
    assert response.json()["total_matches"] == 1
    assert response.json()["matches"][0]["record_id"] == "MATCHED_001"
    assert matcher.last_record["source_record_id"] == "TELE_E_000027"
    assert matcher.last_record["patient_name"] == "Mira Patel"
    assert matcher.last_record["date_of_birth"] == "1980-02-05"
    assert matcher.last_record["gender"] == "female"
    assert matcher.last_record["phone_number"] == "+1-555-123-4567"
    assert matcher.last_record["address"] == "1 Main Street"
    assert matcher.last_record["insurance_member_partial"] == "PR-XXXXXX"
    assert "insurance_member_number" not in matcher.last_record
    assert matcher.last_record["email_address"] == "mira@example.test"


def test_match_keeps_full_and_partial_insurance_inputs_separate(
    client: TestClient,
) -> None:
    matcher = FakeMatcher([{"record_id": "MATCHED_001", "score": 0.81}])
    app.dependency_overrides[get_matcher_dependency] = lambda: matcher

    response = client.post(
        "/match",
        json={
            "first_name": "Mira",
            "insurance_member_number": "MEMBER-123456",
            "insurance_member_partial": "****3456",
        },
    )

    assert response.status_code == 200
    assert response.json()["total_matches"] == 1
    assert response.json()["matches"][0]["record_id"] == "MATCHED_001"
    assert matcher.last_record["insurance_member_number"] == "MEMBER-123456"
    assert matcher.last_record["insurance_member_partial"] == "****3456"


@pytest.mark.parametrize(
    "payload",
    [
        {
            "record_id": "REC_A",
            "source_record_id": "REC_B",
        },
        {
            "full_name": "Mira Patel",
            "patient_name": "Mira Patil",
        },
        {
            "record_id": "REC_A",
            "date_of_birth": "1980-02-05",
            "dob": "1981-02-05",
        },
    ],
)
def test_match_rejects_conflicting_alias_values(
    client: TestClient, payload: dict[str, str]
) -> None:
    response = client.post("/match", json=payload)

    assert response.status_code == 422


def test_actual_numeric_feature_flags_produce_reasons_without_changing_score(
    client: TestClient,
) -> None:
    app.dependency_overrides[get_matcher_dependency] = lambda: FakeMatcher(
        [
            {
                "record_id": "CANDIDATE_001",
                "score": 0.973,
                "features": {
                    "name_jaro_winkler": 0.96,
                    "dob_exact_match": 1,
                    "dob_day_month_swapped_match": 0,
                    "dob_one_day_diff": 0,
                    "dob_ambiguous_either": 0,
                    "dob_missing_either": 0,
                    "phone_exact_match": 1,
                    "phone_last_7_match": 1,
                    "phone_missing_either": 0,
                },
            }
        ]
    )

    response = client.post("/match", json={"first_name": "Mira"})

    assert response.status_code == 200
    candidate = response.json()["matches"][0]
    assert candidate["score"] == 0.973
    assert candidate["features"]["dob_exact_match"] == 1.0
    reason_codes = {reason["code"] for reason in candidate["reasons"]}
    assert "DOB_EXACT_MATCH" in reason_codes
    assert "PHONE_EXACT_MATCH" in reason_codes
    assert "PHONE_CONFLICT" not in reason_codes


def test_post_match_does_not_enqueue_review_as_a_side_effect(client: TestClient) -> None:
    repository = InMemoryReviewRepository()
    app.dependency_overrides[get_review_repository_dependency] = lambda: repository
    app.dependency_overrides[get_matcher_dependency] = lambda: FakeMatcher(
        [
            {
                "record_id": "CANDIDATE_REVIEW",
                "score": 0.84,
                "features": {"name_similarity": 0.95},
            }
        ]
    )

    response = client.post("/match", json={"first_name": "Mira"})

    assert response.status_code == 200
    assert response.json()["matches"][0]["recommended_action"] == "manual_review"
    _, total = repository.list_reviews(status=None, limit=100, offset=0)
    assert total == 0
