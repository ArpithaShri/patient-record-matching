"""Review queue business rules independent of the backing repository."""

from datetime import UTC, datetime
from uuid import uuid4

from api.repositories.review_repository import (
    DuplicatePendingReview,
    ReviewRepository,
)
from api.schemas import (
    DecisionBand,
    RecommendedAction,
    ReviewDecisionRequest,
    ReviewEnqueueRequest,
    ReviewListResponse,
    ReviewRecord,
    ReviewStatus,
)
from api.services.reason_codes import generate_reasons


class InvalidReviewOperation(ValueError):
    """Review input is validly shaped but disallowed by business policy."""


class ReviewService:
    """Validate and coordinate review creation, listing, retrieval, and decisions."""

    def __init__(self, repository: ReviewRepository, *, production: bool = False):
        self._repository = repository
        self._production = production

    @property
    def repository_mode(self) -> str:
        return self._repository.mode

    def enqueue(
        self, candidate: ReviewEnqueueRequest | dict[str, object]
    ) -> ReviewRecord:
        """Queue a manual-review candidate without changing entity membership."""
        request = ReviewEnqueueRequest.model_validate(candidate)
        if self._production and (
            request.matcher_mode == "stub" or request.is_synthetic
        ):
            raise InvalidReviewOperation(
                "synthetic or stub matcher results cannot enter a production queue"
            )
        if self._production and self._repository.mode != "postgres":
            raise InvalidReviewOperation(
                "production review persistence must use PostgreSQL"
            )

        is_synthetic = request.is_synthetic or request.matcher_mode == "stub"
        review = ReviewRecord(
            review_id=str(uuid4()),
            record_a=request.record_a,
            record_b=request.record_b,
            target_entity_id=request.target_entity_id,
            run_id=request.run_id,
            score=request.score,
            raw_band=request.raw_band,
            recommended_action=request.recommended_action,
            reason_codes=[reason.code for reason in request.reasons],
            reasons=request.reasons,
            safety_flags=request.safety_flags,
            features=request.features,
            model_version=request.model_version,
            matcher_mode=request.matcher_mode,
            is_synthetic=is_synthetic,
            status=ReviewStatus.PENDING,
            created_at=datetime.now(UTC),
        )
        return self._repository.enqueue(review)

    def list_reviews(
        self, *, status: ReviewStatus | None, limit: int, offset: int
    ) -> ReviewListResponse:
        items, total = self._repository.list_reviews(status, limit, offset)
        return ReviewListResponse(
            items=items,
            total=total,
            limit=limit,
            offset=offset,
            repository_mode=self._repository.mode,
        )

    def get_review(self, review_id: str) -> ReviewRecord:
        review = self._repository.get(review_id)
        audit = self._repository.audit_events(review_id)
        return review.model_copy(update={"audit_history": list(audit)}, deep=True)

    def decide(
        self,
        review_id: str,
        request: ReviewDecisionRequest | dict[str, object],
        *,
        reviewer_id: str,
    ) -> ReviewRecord:
        decision = ReviewDecisionRequest.model_validate(request)
        if not reviewer_id.strip():
            raise InvalidReviewOperation("authenticated reviewer identity is required")
        return self._repository.decide(review_id, decision, reviewer_id)

    def update_reconciliation_state(
        self,
        review_id: str,
        *,
        reconciliation_status: str,
        assigned_entity_id: str | None = None,
        reconciled_at: datetime | None = None,
        reconciliation_error: str | None = None,
    ) -> ReviewRecord:
        return self._repository.update_reconciliation_state(
            review_id,
            reconciliation_status=reconciliation_status,
            assigned_entity_id=assigned_entity_id,
            reconciled_at=reconciled_at,
            reconciliation_error=reconciliation_error,
        )

    def list_reconciliation_pending(
        self, *, run_id: str | None = None
    ) -> list[ReviewRecord]:
        return self._repository.list_reconciliation_pending(run_id=run_id)

    def load_demo_fixtures(self) -> tuple[ReviewRecord, ...]:
        """Load labeled synthetic pending rows for development demonstrations."""
        if self._production:
            raise InvalidReviewOperation(
                "synthetic fixtures are disabled in production"
            )

        fixtures: tuple[dict[str, object], ...] = (
            {
                "record_a": "SYN_DEMO_REC_001",
                "record_b": "SYN_DEMO_REC_002",
                "score": 0.84,
                "raw_band": DecisionBand.REVIEW,
                "features": {"name_similarity": 0.94, "dob_match": True},
            },
            {
                "record_a": "SYN_DEMO_REC_003",
                "record_b": "SYN_DEMO_REC_004",
                "score": 0.98,
                "raw_band": DecisionBand.AUTO_MATCH,
                "features": {
                    "name_exact_match": True,
                    "identifier_conflict": True,
                },
                "safety_flags": ["CONFLICTING_IDENTIFIERS"],
            },
        )
        loaded: list[ReviewRecord] = []
        for fixture in fixtures:
            features = fixture["features"]
            reasons = generate_reasons(features)
            enqueue_request = {
                **fixture,
                "recommended_action": RecommendedAction.MANUAL_REVIEW,
                "reasons": list(reasons),
                "matcher_mode": "stub",
                "is_synthetic": True,
            }
            try:
                loaded.append(self.enqueue(enqueue_request))
            except DuplicatePendingReview:
                pass
        return tuple(loaded)
