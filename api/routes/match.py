"""Read-only patient candidate matching endpoint."""

import logging
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import ValidationError

from api.config import Settings
from api.dependencies import get_matcher_dependency, get_settings_dependency
from api.schemas import CandidateEvidence, MatchCandidate, MatchRequest, MatchResponse
from api.services.feature_evidence import adapt_feature_evidence
from api.services.matcher import Matcher, MatchingEngineUnavailable
from api.services.reason_codes import assess_safety, generate_reasons
from api.services.score_bands import classify_score

logger = logging.getLogger(__name__)
router = APIRouter(tags=["matching"])


@router.post(
    "/match",
    response_model=MatchResponse,
    summary="Find candidate patient records",
    responses={
        422: {"description": "The request did not contain valid identifying data."},
        503: {"description": "The configured matching engine is unavailable."},
        500: {"description": "Matching failed unexpectedly."},
    },
)
def match(
    request: MatchRequest,
    matcher: Annotated[Matcher, Depends(get_matcher_dependency)],
    settings: Annotated[Settings, Depends(get_settings_dependency)],
) -> MatchResponse:
    """Return validated, score-sorted candidates without changing stored records."""
    request_id = str(uuid4())
    try:
        raw_candidates = matcher.find_matches(
            request.to_matcher_record(),
            request.k,
        )
        candidates: list[MatchCandidate] = []
        for item in raw_candidates:
            evidence = CandidateEvidence.model_validate(item)
            raw_band = classify_score(evidence.score, settings)
            if evidence.band is not None and evidence.band is not raw_band:
                raise ValueError("matcher supplied a band inconsistent with its score")
            adapted_features = adapt_feature_evidence(evidence.features)
            reasons = generate_reasons(adapted_features)
            safety = assess_safety(raw_band, adapted_features, reasons)
            candidates.append(
                MatchCandidate(
                    record_id=evidence.record_id,
                    score=evidence.score,
                    band=raw_band,
                    features=evidence.features,
                    reasons=list(reasons),
                    requires_review=safety.requires_review,
                    safety_flags=list(safety.safety_flags),
                    recommended_action=safety.recommended_action,
                )
            )
        candidates.sort(key=lambda candidate: candidate.score, reverse=True)
        selected = candidates[: request.k]
        result = MatchResponse(
            matcher_mode=matcher.mode,
            model_version=matcher.model_version if matcher.mode == "ml" else None,
            total_matches=len(selected),
            matches=selected,
        )
    except MatchingEngineUnavailable:
        logger.warning(
            "match_engine_unavailable",
            extra={"request_id": request_id, "matcher_mode": matcher.mode},
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The configured matching engine is unavailable.",
        ) from None
    except (ValidationError, TypeError, ValueError) as exc:
        logger.error(
            "match_output_invalid",
            extra={
                "request_id": request_id,
                "matcher_mode": matcher.mode,
                "error_type": type(exc).__name__,
            },
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Matching failed due to an internal error.",
        ) from None
    except Exception as exc:  # noqa: BLE001 - map unexpected failures to a safe 500.
        logger.error(
            "match_failed",
            extra={
                "request_id": request_id,
                "matcher_mode": matcher.mode,
                "error_type": type(exc).__name__,
            },
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Matching failed due to an internal error.",
        ) from None

    logger.info(
        "match_request_completed",
        extra={
            "request_id": request_id,
            "matcher_mode": result.matcher_mode,
            "requested_k": request.k,
            "returned_count": result.total_matches,
        },
    )
    return result
