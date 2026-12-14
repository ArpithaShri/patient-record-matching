"""Authenticated FastAPI tests for review queue and decision endpoints."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from api.config import Settings
from api.dependencies import (
    get_review_service_dependency,
    get_settings_dependency,
)
from api.main import app
from api.repositories.review_repository import InMemoryReviewRepository
from api.schemas import ReviewStatus
from api.services.reason_codes import generate_reasons
from api.services.review_service import ReviewService

API_KEY = "unit-test-review-key"
REVIEWER = "configured-reviewer-42"
AUTH_HEADERS = {"X-Review-API-Key": API_KEY}


def candidate_payload(**overrides: object) -> dict[str, object]:
    features: dict[str, object] = {"name_similarity": 0.94, "dob_match": True}
    payload: dict[str, object] = {
        "record_a": "SYN_API_REC_001",
        "record_b": "SYN_API_REC_002",
        "score": 0.84,
        "raw_band": "review",
        "recommended_action": "manual_review",
        "reasons": list(generate_reasons(features)),
        "safety_flags": [],
        "features": features,
        "model_version": "api-test-model",
        "matcher_mode": "ml",
        "is_synthetic": False,
    }
    payload.update(overrides)
    return payload


@pytest.fixture
def review_context() -> Iterator[
    tuple[TestClient, ReviewService, InMemoryReviewRepository]
]:
    repository = InMemoryReviewRepository()
    service = ReviewService(repository)
    app.dependency_overrides[get_review_service_dependency] = lambda: service
    app.dependency_overrides[get_settings_dependency] = lambda: Settings(
        review_api_key=API_KEY,
        reviewer_id=REVIEWER,
    )
    with TestClient(app) as client:
        yield client, service, repository
    app.dependency_overrides.clear()


def test_review_queue_requires_authentication(review_context) -> None:
    client, service, _ = review_context
    review = service.enqueue(candidate_payload())

    list_response = client.get("/review-queue")
    detail_response = client.get(f"/review-queue/{review.review_id}")
    decision_response = client.post(
        f"/review-queue/{review.review_id}/decision",
        json={"decision": "approve", "decision_reason": "Pair verified."},
    )

    assert list_response.status_code == 401
    assert detail_response.status_code == 401
    assert decision_response.status_code == 401


def test_empty_queue_is_reported_with_repository_mode(review_context) -> None:
    client, _, _ = review_context
    response = client.get("/review-queue", headers=AUTH_HEADERS)

    assert response.status_code == 200
    assert response.json() == {
        "items": [],
        "total": 0,
        "limit": 20,
        "offset": 0,
        "repository_mode": "memory",
    }


def test_invalid_api_key_is_rejected_and_valid_key_lists_memory_mode(
    review_context,
) -> None:
    client, service, _ = review_context
    review = service.enqueue(candidate_payload())

    invalid = client.get("/review-queue", headers={"X-Review-API-Key": "wrong-key"})
    valid = client.get("/review-queue", headers=AUTH_HEADERS)

    assert invalid.status_code == 401
    assert valid.status_code == 200
    body = valid.json()
    assert body["repository_mode"] == "memory"
    assert body["total"] == 1
    assert body["items"][0]["review_id"] == review.review_id
    assert body["items"][0]["is_synthetic"] is False


def test_list_filtering_pagination_and_validation(review_context) -> None:
    client, service, _ = review_context
    first = service.enqueue(candidate_payload())
    second = service.enqueue(
        candidate_payload(
            record_a="SYN_API_REC_003",
            record_b="SYN_API_REC_004",
        )
    )
    service.decide(
        first.review_id,
        {"decision": "reject", "decision_reason": "Evidence was insufficient."},
        reviewer_id=REVIEWER,
    )

    pending = client.get(
        "/review-queue?status=pending&limit=1&offset=0", headers=AUTH_HEADERS
    )
    rejected = client.get("/review-queue?status=rejected", headers=AUTH_HEADERS)
    page = client.get("/review-queue?limit=1&offset=1", headers=AUTH_HEADERS)

    assert pending.status_code == 200
    assert pending.json()["total"] == 1
    assert pending.json()["items"][0]["review_id"] == second.review_id
    assert rejected.json()["items"][0]["status"] == "rejected"
    assert page.json()["total"] == 2
    assert len(page.json()["items"]) == 1
    for query in ("limit=0", "limit=101", "offset=-1"):
        assert (
            client.get(f"/review-queue?{query}", headers=AUTH_HEADERS).status_code
            == 422
        )


def test_detail_returns_features_and_audit_without_extra_demographics(
    review_context,
) -> None:
    client, service, _ = review_context
    review = service.enqueue(candidate_payload())
    service.decide(
        review.review_id,
        {"decision": "reject", "decision_reason": "Records are not a pair."},
        reviewer_id=REVIEWER,
    )

    response = client.get(f"/review-queue/{review.review_id}", headers=AUTH_HEADERS)

    assert response.status_code == 200
    body = response.json()
    assert body["features"] == {"name_similarity": 0.94, "dob_match": True}
    assert body["status"] == "rejected"
    assert body["audit_history"][0]["reviewer_id"] == REVIEWER
    assert "first_name" not in body


@pytest.mark.parametrize("decision", ["approve", "reject"])
def test_approve_and_reject_record_reviewer_and_audit(
    review_context, decision: str
) -> None:
    client, service, _ = review_context
    review = service.enqueue(candidate_payload())
    response = client.post(
        f"/review-queue/{review.review_id}/decision",
        headers=AUTH_HEADERS,
        json={"decision": decision, "decision_reason": "Synthetic evidence reviewed."},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["reviewer_id"] == REVIEWER
    assert body["reviewed_at"].endswith("Z") or "+00:00" in body["reviewed_at"]
    assert len(body["audit_history"]) == 1
    assert body["audit_history"][0]["previous_status"] == "pending"
    if decision == "approve":
        assert body["status"] == "approved"
        assert body["merge_status"] == "link_pending"
    else:
        assert body["status"] == "rejected"
        assert body["merge_status"] == "not_applicable"


def test_missing_invalid_or_spoofed_decision_fields_are_rejected(
    review_context,
) -> None:
    client, service, _ = review_context
    review = service.enqueue(candidate_payload())
    url = f"/review-queue/{review.review_id}/decision"

    missing_reason = client.post(
        url, headers=AUTH_HEADERS, json={"decision": "approve", "decision_reason": " "}
    )
    invalid_decision = client.post(
        url,
        headers=AUTH_HEADERS,
        json={"decision": "merge", "decision_reason": "Try merge."},
    )
    spoofed_reviewer = client.post(
        url,
        headers=AUTH_HEADERS,
        json={
            "decision": "approve",
            "decision_reason": "Synthetic pair verified.",
            "reviewer_id": "attacker",
        },
    )

    assert missing_reason.status_code == 422
    assert invalid_decision.status_code == 422
    assert spoofed_reviewer.status_code == 422
    assert service.get_review(review.review_id).status is ReviewStatus.PENDING


def test_unknown_and_repeated_decisions_return_404_and_409(review_context) -> None:
    client, service, _ = review_context
    unknown = "00000000-0000-0000-0000-000000000000"
    missing = client.post(
        f"/review-queue/{unknown}/decision",
        headers=AUTH_HEADERS,
        json={"decision": "approve", "decision_reason": "Not present."},
    )
    review = service.enqueue(candidate_payload())
    url = f"/review-queue/{review.review_id}/decision"
    first = client.post(
        url,
        headers=AUTH_HEADERS,
        json={"decision": "approve", "decision_reason": "Approved synthetic pair."},
    )
    second = client.post(
        url,
        headers=AUTH_HEADERS,
        json={"decision": "reject", "decision_reason": "Conflicting attempt."},
    )

    assert missing.status_code == 404
    missing_detail = client.get(f"/review-queue/{unknown}", headers=AUTH_HEADERS)
    assert first.status_code == 200
    assert second.status_code == 409
    assert missing_detail.status_code == 404


def test_postgres_mode_returns_503_without_memory_fallback(review_context) -> None:
    client, _, repository = review_context
    app.dependency_overrides.pop(get_review_service_dependency, None)
    app.dependency_overrides[get_settings_dependency] = lambda: Settings(
        review_repository_mode="postgres",
        review_api_key=API_KEY,
        reviewer_id=REVIEWER,
    )

    response = client.get("/review-queue", headers=AUTH_HEADERS)

    assert response.status_code == 503
    assert response.json()["detail"].startswith("PostgreSQL review persistence")
    assert repository.list_reviews(None, 20, 0)[1] == 0


def test_production_settings_fail_without_persistence_and_auth_configuration() -> None:
    with pytest.raises(ValidationError):
        Settings(app_environment="production")
    with pytest.raises(ValidationError):
        Settings(
            app_environment="production",
            review_repository_mode="postgres",
            review_api_key="secret-test-only",
            reviewer_id=REVIEWER,
            review_load_demo_fixtures=True,
        )


def test_repository_failure_returns_safe_internal_error(review_context) -> None:
    client, _, _ = review_context

    class BrokenRepository(InMemoryReviewRepository):
        def list_reviews(self, status, limit, offset):
            raise RuntimeError("secret storage diagnostic")

    app.dependency_overrides[get_review_service_dependency] = lambda: ReviewService(
        BrokenRepository()
    )
    response = client.get("/review-queue", headers=AUTH_HEADERS)

    assert response.status_code == 500
    assert response.json()["detail"] == "The review request could not be completed."
    assert "secret storage diagnostic" not in response.text
