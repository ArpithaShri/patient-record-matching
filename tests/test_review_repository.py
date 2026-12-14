"""Thread-safety and ordering tests for the in-memory repository."""

from concurrent.futures import ThreadPoolExecutor

import pytest
from pydantic import ValidationError

from api.repositories.review_repository import (
    InMemoryReviewRepository,
    ReviewDecisionConflict,
    ReviewNotFound,
)
from api.schemas import ReviewDecisionRequest, ReviewStatus
from api.services.review_service import ReviewService
from tests.test_review_service import review_candidate


def test_empty_list_filtering_pagination_and_total_count() -> None:
    repository = InMemoryReviewRepository()
    service = ReviewService(repository)
    assert service.list_reviews(status=None, limit=10, offset=0).total == 0

    first = service.enqueue(review_candidate())
    second = service.enqueue(
        review_candidate(
            record_a="SYN_REC_003",
            record_b="SYN_REC_004",
            model_version="model-v2",
        )
    )
    service.decide(
        first.review_id,
        {"decision": "reject", "decision_reason": "Evidence did not support a link."},
        reviewer_id="reviewer-1",
    )

    pending = service.list_reviews(status=ReviewStatus.PENDING, limit=1, offset=0)
    rejected = service.list_reviews(status=ReviewStatus.REJECTED, limit=10, offset=0)
    page_two = service.list_reviews(status=None, limit=1, offset=1)

    assert pending.total == 1
    assert pending.items[0].review_id == second.review_id
    assert rejected.total == 1
    assert page_two.total == 2
    assert len(page_two.items) == 1
    assert page_two.items[0].review_id == second.review_id
    assert pending.repository_mode == "memory"


def test_unknown_review_and_audit_ids_raise_not_found() -> None:
    repository = InMemoryReviewRepository()

    with pytest.raises(ReviewNotFound):
        repository.get("00000000-0000-0000-0000-000000000000")
    with pytest.raises(ReviewNotFound):
        repository.audit_events("00000000-0000-0000-0000-000000000000")


def test_concurrent_decisions_allow_only_one_status_change_and_audit_event() -> None:
    repository = InMemoryReviewRepository()
    review = ReviewService(repository).enqueue(review_candidate())

    def submit(decision: str) -> str:
        request = ReviewDecisionRequest(
            decision=decision,
            decision_reason=f"Reviewer submitted {decision} decision.",
        )
        try:
            repository.decide(review.review_id, request, f"reviewer-{decision}")
            return "success"
        except ReviewDecisionConflict:
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as executor:
        outcomes = list(executor.map(submit, ("approve", "reject")))

    assert sorted(outcomes) == ["conflict", "success"]
    final = repository.get(review.review_id)
    events = repository.audit_events(review.review_id)
    assert final.status in {ReviewStatus.APPROVED, ReviewStatus.REJECTED}
    assert len(events) == 1
    assert events[0].previous_status is ReviewStatus.PENDING
    assert events[0].new_status is final.status
    with pytest.raises(ValidationError):
        events[0].reviewer_id = "changed"  # type: ignore[misc]


def test_repeated_or_conflicting_decision_never_overwrites_audit_history() -> None:
    repository = InMemoryReviewRepository()
    service = ReviewService(repository)
    review = service.enqueue(review_candidate())
    request = {"decision": "approve", "decision_reason": "Synthetic pair verified."}
    service.decide(review.review_id, request, reviewer_id="reviewer-1")

    with pytest.raises(ReviewDecisionConflict):
        service.decide(
            review.review_id,
            {"decision": "reject", "decision_reason": "Attempted later rejection."},
            reviewer_id="reviewer-2",
        )

    assert len(repository.audit_events(review.review_id)) == 1
    assert repository.get(review.review_id).status is ReviewStatus.APPROVED
