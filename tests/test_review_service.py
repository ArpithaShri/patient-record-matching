"""Review creation and business-rule tests."""

from datetime import UTC

import pytest
from pydantic import ValidationError

from api.repositories.review_repository import (
    DuplicatePendingReview,
    InMemoryReviewRepository,
)
from api.schemas import (
    DecisionBand,
    RecommendedAction,
    ReviewDecisionRequest,
    ReviewStatus,
)
from api.services.reason_codes import generate_reasons
from api.services.review_service import InvalidReviewOperation, ReviewService


def review_candidate(**overrides: object) -> dict[str, object]:
    features: dict[str, object] = {"name_similarity": 0.94, "dob_match": True}
    candidate: dict[str, object] = {
        "record_a": "SYN_REC_001",
        "record_b": "SYN_REC_002",
        "score": 0.84,
        "raw_band": DecisionBand.REVIEW,
        "recommended_action": RecommendedAction.MANUAL_REVIEW,
        "reasons": list(generate_reasons(features)),
        "safety_flags": [],
        "features": features,
        "model_version": "model-v1",
        "matcher_mode": "ml",
        "is_synthetic": False,
    }
    candidate.update(overrides)
    return candidate


def test_enqueue_preserves_matching_evidence_and_marks_pending() -> None:
    service = ReviewService(InMemoryReviewRepository())

    review = service.enqueue(review_candidate())

    assert review.review_id
    assert review.status is ReviewStatus.PENDING
    assert review.created_at.tzinfo is UTC
    assert review.record_a == "SYN_REC_001"
    assert review.score == 0.84
    assert review.features == {"name_similarity": 0.94, "dob_match": True}
    assert review.reason_codes == [reason.code for reason in review.reasons]
    assert review.matcher_mode == "ml"
    assert review.is_synthetic is False
    assert review.merge_status.value == "not_started"


def test_duplicate_and_reversed_pending_pairs_are_rejected() -> None:
    service = ReviewService(InMemoryReviewRepository())
    service.enqueue(review_candidate())

    with pytest.raises(DuplicatePendingReview):
        service.enqueue(review_candidate())
    with pytest.raises(DuplicatePendingReview):
        service.enqueue(
            review_candidate(record_a="SYN_REC_002", record_b="SYN_REC_001")
        )


def test_same_pair_can_be_queued_for_a_different_model_version() -> None:
    service = ReviewService(InMemoryReviewRepository())
    first = service.enqueue(review_candidate())
    second = service.enqueue(review_candidate(model_version="model-v2"))

    assert first.review_id != second.review_id


def test_self_pair_invalid_score_and_non_review_recommendation_are_rejected() -> None:
    service = ReviewService(InMemoryReviewRepository())

    invalid_candidates = [
        review_candidate(record_b="SYN_REC_001"),
        review_candidate(score=-0.1),
        review_candidate(score=float("nan")),
        review_candidate(recommended_action=RecommendedAction.NO_MATCH),
    ]
    for candidate in invalid_candidates:
        with pytest.raises(ValidationError):
            service.enqueue(candidate)


def test_stub_results_are_rejected_from_production_queue() -> None:
    service = ReviewService(InMemoryReviewRepository(), production=True)

    with pytest.raises(InvalidReviewOperation, match="stub"):
        service.enqueue(review_candidate(matcher_mode="stub", is_synthetic=True))


def test_approved_decision_is_audit_only_and_does_not_claim_a_merge() -> None:
    service = ReviewService(InMemoryReviewRepository())
    review = service.enqueue(review_candidate())

    updated = service.decide(
        review.review_id,
        ReviewDecisionRequest(
            decision="approve", decision_reason="Confirmed synthetic identity pair."
        ),
        reviewer_id="reviewer-7",
    )

    assert updated.status is ReviewStatus.APPROVED
    assert updated.reviewer_id == "reviewer-7"
    assert updated.reviewed_at is not None and updated.reviewed_at.tzinfo is UTC
    assert updated.merge_status.value == "link_pending"
    assert updated.score == review.score
    assert updated.features == review.features
    assert len(updated.audit_history) == 1
    assert updated.audit_history[0].previous_status is ReviewStatus.PENDING
    assert updated.audit_history[0].new_status is ReviewStatus.APPROVED


def test_demo_fixtures_are_labeled_and_disabled_for_production() -> None:
    service = ReviewService(InMemoryReviewRepository())
    fixtures = service.load_demo_fixtures()

    assert len(fixtures) == 2
    assert all(review.is_synthetic for review in fixtures)
    assert all(review.matcher_mode == "stub" for review in fixtures)
    with pytest.raises(InvalidReviewOperation):
        ReviewService(InMemoryReviewRepository(), production=True).load_demo_fixtures()
