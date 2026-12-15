"""Endpoints for incremental entity linking, review reconciliation, entities, and evaluation."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status

from api.config import Settings
from api.dependencies import (
    get_linking_runtime_dependency,
    get_review_service_dependency,
    get_reviewer_identity,
    get_settings_dependency,
)
from api.repositories.review_repository import ReviewNotFound
from api.schemas import (
    BatchLinkRequest,
    BatchLinkResponse,
    EntityDetailResponse,
    EntityListResponse,
    ReconciliationRunRequest,
    ReconciliationRunResponse,
)
from api.services.linking_service import LinkingRuntimeService, load_evaluation_summary
from api.services.matcher import MatchingEngineUnavailable
from api.services.review_service import ReviewService
from incremental_linker import (
    BatchConflictError,
    DuplicateBatchRecordError,
    InvalidBatchRecordError,
)

logger = logging.getLogger(__name__)
router = APIRouter(tags=["linking"])


@router.post(
    "/link-batch",
    response_model=BatchLinkResponse,
    summary="Incrementally link an incoming batch of patient records",
    responses={
        409: {"description": "Batch conflict with a previously committed batch payload."},
        422: {"description": "Invalid or duplicate batch record payload."},
        503: {"description": "ML matcher or persistence backend is unavailable."},
    },
)
def link_batch(
    request: BatchLinkRequest,
    runtime: Annotated[LinkingRuntimeService, Depends(get_linking_runtime_dependency)],
    review_service: Annotated[ReviewService, Depends(get_review_service_dependency)],
) -> BatchLinkResponse:
    """Resolve incoming patient records into AUTO_LINK, MANUAL_REVIEW, or NEW_ENTITY."""
    try:
        return runtime.process_batch(request, review_service=review_service)
    except DuplicateBatchRecordError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from None
    except InvalidBatchRecordError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from None
    except BatchConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from None
    except MatchingEngineUnavailable as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from None
    except Exception as exc:  # noqa: BLE001
        logger.error("link_batch_failed", extra={"error_type": type(exc).__name__})
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Batch entity linking failed due to an internal error.",
        ) from None


@router.post(
    "/reviews/reconcile",
    response_model=ReconciliationRunResponse,
    summary="Reconcile approved and rejected review decisions into the EntityIndex",
)
def reconcile_reviews(
    request: ReconciliationRunRequest,
    _reviewer: Annotated[str, Depends(get_reviewer_identity)],
    runtime: Annotated[LinkingRuntimeService, Depends(get_linking_runtime_dependency)],
    review_service: Annotated[ReviewService, Depends(get_review_service_dependency)],
) -> ReconciliationRunResponse:
    """Apply pending or failed reviewer decisions idempotently to the EntityIndex."""
    try:
        return runtime.reconcile_pending(request, review_service=review_service)
    except ReviewNotFound:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="One or more requested review IDs were not found.",
        ) from None
    except Exception as exc:  # noqa: BLE001
        logger.error("review_reconcile_failed", extra={"error_type": type(exc).__name__})
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Review reconciliation could not be completed.",
        ) from None


@router.get(
    "/entities",
    response_model=EntityListResponse,
    summary="List resolved patient entities and assigned record IDs",
)
def list_entities(
    runtime: Annotated[LinkingRuntimeService, Depends(get_linking_runtime_dependency)],
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    run_id: Annotated[str | None, Query()] = None,
) -> EntityListResponse:
    """Return paginated resolved entities from active EntityIndex or PostgreSQL run."""
    try:
        return runtime.list_entities(limit=limit, offset=offset, run_id=run_id)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from None
    except MatchingEngineUnavailable as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from None


@router.get(
    "/entities/{entity_id}",
    response_model=EntityDetailResponse,
    summary="Get one resolved patient entity and its assigned records",
)
def get_entity(
    entity_id: str,
    runtime: Annotated[LinkingRuntimeService, Depends(get_linking_runtime_dependency)],
    run_id: Annotated[str | None, Query()] = None,
) -> EntityDetailResponse:
    """Inspect a patient entity, its record IDs, and linked record attributes."""
    try:
        return runtime.get_entity(entity_id, run_id=run_id)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from None
    except MatchingEngineUnavailable as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from None


@router.get(
    "/evaluation/summary",
    summary="Retrieve the latest non-sensitive development evaluation summary",
)
def get_evaluation_summary(
    settings: Annotated[Settings, Depends(get_settings_dependency)],
) -> dict[str, object]:
    """Return generated evaluation summary metrics without accessing sealed test data."""
    try:
        return load_evaluation_summary(settings)
    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No evaluation summary artifact found.",
        ) from None
