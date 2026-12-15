"""Review repository interface and thread-safe in-memory implementation.

The PostgreSQL schema is not present in this checkout. This module intentionally
defines only the persistence contract and memory adapter until Person 1 confirms
table names, types, constraints, and transaction boundaries.
"""

from collections.abc import Sequence
from datetime import UTC, datetime
from threading import RLock
from typing import Protocol
from uuid import uuid4

from api.schemas import (
    ReviewAuditEvent,
    ReviewDecisionRequest,
    ReviewRecord,
    ReviewStatus,
)


class ReviewRepositoryError(RuntimeError):
    """Base class for safe review persistence errors."""


class ReviewNotFound(ReviewRepositoryError):
    """Requested review does not exist."""


class DuplicatePendingReview(ReviewRepositoryError):
    """An equivalent pair/model version is already pending."""


class ReviewDecisionConflict(ReviewRepositoryError):
    """A decision has already been recorded for this review."""


class ReviewRepositoryUnavailable(ReviewRepositoryError):
    """Selected persistence mode is not available in this deployment."""


class ReviewRepository(Protocol):
    """Storage contract; implementations must make ``decide`` atomic."""

    @property
    def mode(self) -> str: ...

    def enqueue(self, review: ReviewRecord) -> ReviewRecord: ...

    def list_reviews(
        self, status: ReviewStatus | None, limit: int, offset: int
    ) -> tuple[list[ReviewRecord], int]: ...

    def get(self, review_id: str) -> ReviewRecord: ...

    def audit_events(self, review_id: str) -> Sequence[ReviewAuditEvent]: ...

    def decide(
        self,
        review_id: str,
        request: ReviewDecisionRequest,
        reviewer_id: str,
    ) -> ReviewRecord: ...

    def update_reconciliation_state(
        self,
        review_id: str,
        *,
        reconciliation_status: str,
        assigned_entity_id: str | None = None,
        reconciled_at: datetime | None = None,
        reconciliation_error: str | None = None,
    ) -> ReviewRecord: ...

    def list_reconciliation_pending(
        self, *, run_id: str | None = None
    ) -> list[ReviewRecord]: ...


class InMemoryReviewRepository:
    """Temporary, process-local repository with atomic decision transitions."""

    mode = "memory"

    def __init__(self) -> None:
        self._lock = RLock()
        self._reviews: dict[str, ReviewRecord] = {}
        self._audit: dict[str, list[ReviewAuditEvent]] = {}

    @staticmethod
    def _pair_key(record_a: str, record_b: str) -> tuple[str, str]:
        return tuple(sorted((record_a, record_b)))

    def enqueue(self, review: ReviewRecord) -> ReviewRecord:
        with self._lock:
            pair_key = self._pair_key(review.record_a, review.record_b)
            for current in self._reviews.values():
                if (
                    current.status is ReviewStatus.PENDING
                    and self._pair_key(current.record_a, current.record_b) == pair_key
                    and current.model_version == review.model_version
                ):
                    raise DuplicatePendingReview(
                        "an equivalent review is already pending"
                    )
            self._reviews[review.review_id] = review.model_copy(deep=True)
            self._audit[review.review_id] = []
            return review.model_copy(deep=True)

    def list_reviews(
        self, status: ReviewStatus | None, limit: int, offset: int
    ) -> tuple[list[ReviewRecord], int]:
        with self._lock:
            filtered = [
                review
                for review in self._reviews.values()
                if status is None or review.status is status
            ]
            filtered.sort(key=lambda review: (review.created_at, review.review_id))
            total = len(filtered)
            page = filtered[offset : offset + limit]
            return [review.model_copy(deep=True) for review in page], total

    def get(self, review_id: str) -> ReviewRecord:
        with self._lock:
            review = self._reviews.get(review_id)
            if review is None:
                raise ReviewNotFound("review not found")
            return review.model_copy(deep=True)

    def audit_events(self, review_id: str) -> Sequence[ReviewAuditEvent]:
        with self._lock:
            if review_id not in self._reviews:
                raise ReviewNotFound("review not found")
            return tuple(self._audit[review_id])

    def decide(
        self,
        review_id: str,
        request: ReviewDecisionRequest,
        reviewer_id: str,
    ) -> ReviewRecord:
        """Atomically transition one pending review and append one audit event."""
        with self._lock:
            current = self._reviews.get(review_id)
            if current is None:
                raise ReviewNotFound("review not found")
            if current.status is not ReviewStatus.PENDING:
                raise ReviewDecisionConflict("review has already been decided")

            now = datetime.now(UTC)
            new_status = (
                ReviewStatus.APPROVED
                if request.decision == "approve"
                else ReviewStatus.REJECTED
            )
            merge_status = (
                "link_pending"
                if new_status is ReviewStatus.APPROVED
                else "not_applicable"
            )
            updated = ReviewRecord.model_validate(
                current.model_dump(
                    mode="python",
                    exclude={"audit_history"},
                )
                | {
                    "status": new_status,
                    "reviewed_at": now,
                    "reviewer_id": reviewer_id,
                    "decision_reason": request.decision_reason,
                    "merge_status": merge_status,
                    "target_entity_id": (
                        request.target_entity_id
                        if request.target_entity_id is not None
                        else current.target_entity_id
                    ),
                    "reconciliation_status": "pending",
                }
            )
            event = ReviewAuditEvent(
                event_id=str(uuid4()),
                review_id=review_id,
                previous_status=current.status,
                new_status=new_status,
                reviewer_id=reviewer_id,
                decision_reason=request.decision_reason,
                timestamp=now,
                model_version=current.model_version,
            )
            # Both writes happen under one lock, so a competing decision cannot
            # update status without the matching immutable audit event.
            self._reviews[review_id] = updated
            self._audit[review_id].append(event)
            return updated.model_copy(
                update={"audit_history": list(self._audit[review_id])}, deep=True
            )

    def update_reconciliation_state(
        self,
        review_id: str,
        *,
        reconciliation_status: str,
        assigned_entity_id: str | None = None,
        reconciled_at: datetime | None = None,
        reconciliation_error: str | None = None,
    ) -> ReviewRecord:
        with self._lock:
            current = self._reviews.get(review_id)
            if current is None:
                raise ReviewNotFound("review not found")
            updated = ReviewRecord.model_validate(
                current.model_dump(mode="python", exclude={"audit_history"})
                | {
                    "reconciliation_status": reconciliation_status,
                    "assigned_entity_id": (
                        assigned_entity_id
                        if assigned_entity_id is not None
                        else current.assigned_entity_id
                    ),
                    "reconciled_at": (
                        reconciled_at
                        if reconciled_at is not None
                        else current.reconciled_at
                    ),
                    "reconciliation_error": reconciliation_error,
                }
            )
            self._reviews[review_id] = updated
            return updated.model_copy(
                update={"audit_history": list(self._audit[review_id])}, deep=True
            )

    def list_reconciliation_pending(
        self, *, run_id: str | None = None
    ) -> list[ReviewRecord]:
        with self._lock:
            items = [
                review.model_copy(deep=True)
                for review in self._reviews.values()
                if review.status in {ReviewStatus.APPROVED, ReviewStatus.REJECTED}
                and review.reconciliation_status
                in {"not_started", "pending", "failed"}
                and (run_id is None or review.run_id == run_id)
            ]
            items.sort(
                key=lambda r: (r.reviewed_at or r.created_at, r.created_at, r.review_id)
            )
            return items
