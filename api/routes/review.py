"""Authenticated review queue, evidence retrieval, and decision endpoints."""

import logging
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status

from api.dependencies import (
    get_optional_linking_runtime_dependency,
    get_review_service_dependency,
    get_reviewer_identity,
)
from api.repositories.review_repository import ReviewDecisionConflict, ReviewNotFound
from api.schemas import (
    ReviewDecisionRequest,
    ReviewListResponse,
    ReviewRecord,
    ReviewStatus,
)
from api.services.linking_service import LinkingRuntimeService
from api.services.review_service import ReviewService

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/review-queue", tags=["review"])


def _unexpected_review_error(event: str, exc: Exception) -> HTTPException:
    logger.error(event, extra={"error_type": type(exc).__name__})
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="The review request could not be completed.",
    )


@router.get(
    "",
    response_model=ReviewListResponse,
    summary="List review requests",
)
def list_review_queue(
    _reviewer: Annotated[str, Depends(get_reviewer_identity)],
    service: Annotated[ReviewService, Depends(get_review_service_dependency)],
    review_status: Annotated[ReviewStatus | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> ReviewListResponse:
    """List records in deterministic creation order with optional pagination."""
    try:
        return service.list_reviews(status=review_status, limit=limit, offset=offset)
    except Exception as exc:  # noqa: BLE001 - return safe errors for repository failures.
        raise _unexpected_review_error("review_queue_list_failed", exc) from None


@router.get(
    "/{review_id}",
    response_model=ReviewRecord,
    summary="Get review evidence and audit history",
)
def get_review(
    review_id: UUID,
    _reviewer: Annotated[str, Depends(get_reviewer_identity)],
    service: Annotated[ReviewService, Depends(get_review_service_dependency)],
) -> ReviewRecord:
    """Return one review and its preserved features and decision history."""
    try:
        return service.get_review(str(review_id))
    except ReviewNotFound:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Review request not found.",
        ) from None
    except Exception as exc:  # noqa: BLE001 - return safe errors for repository failures.
        raise _unexpected_review_error("review_retrieval_failed", exc) from None


@router.post(
    "/{review_id}/decision",
    response_model=ReviewRecord,
    summary="Approve or reject a pending review",
    responses={
        401: {"description": "Missing or invalid review API key."},
        404: {"description": "Review request not found."},
        409: {"description": "Review has already been decided."},
        422: {"description": "Decision or justification is invalid."},
        503: {"description": "Review persistence or authentication is unavailable."},
    },
)
def decide_review(
    review_id: UUID,
    request: ReviewDecisionRequest,
    reviewer_id: Annotated[str, Depends(get_reviewer_identity)],
    service: Annotated[ReviewService, Depends(get_review_service_dependency)],
    linking_runtime: Annotated[
        LinkingRuntimeService | None, Depends(get_optional_linking_runtime_dependency)
    ] = None,
) -> ReviewRecord:
    """Record a reviewer decision and reconcile with EntityIndex when configured."""
    try:
        updated = service.decide(str(review_id), request, reviewer_id=reviewer_id)
    except ReviewNotFound:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Review request not found.",
        ) from None
    except ReviewDecisionConflict:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Review request has already been decided.",
        ) from None
    except Exception as exc:  # noqa: BLE001 - return safe errors for repository failures.
        raise _unexpected_review_error("review_decision_failed", exc) from None

    if linking_runtime is not None:
        updated, _ = linking_runtime.reconcile_review_record(
            updated,
            review_service=service,
        )
    return updated
