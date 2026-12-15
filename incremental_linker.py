"""Module 5: Incremental Patient Entity Linking Engine.

Processes batches of incoming patient records against an existing
:class:`entity_index.EntityIndex` using Module 1–4 normalization, 5-strategy
blocking (with ``max_trigram_df`` pruning), 34-feature scoring, API score-band
and safety-evidence evaluation, and review queue hand-off.

Supports three mutually exclusive linking outcomes per incoming record:
- ``AUTO_LINK``: High-confidence, safety-clean link to an existing entity.
- ``MANUAL_REVIEW``: Uncertain, ambiguous, or safety-conflicting match held
  unlinked for human review.
- ``NEW_ENTITY``: No plausible match found; assigns a new stable entity ID.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import numpy as np

from api.config import Settings, get_settings
from api.repositories.review_repository import DuplicatePendingReview
from api.schemas import (
    DecisionBand,
    Reason,
    ReasonCode,
    RecommendedAction,
    ReviewDecisionRequest,
    ReviewEnqueueRequest,
    ReviewRecord,
    ReviewStatus,
)
from api.services.feature_evidence import adapt_feature_evidence
from api.services.reason_codes import assess_safety, generate_reasons
from api.services.review_service import ReviewService
from api.services.score_bands import classify_score
from classifier import (
    DEFAULT_ARTIFACT_PATH,
    FEATURE_NAMES,
    ModelArtifact,
    load_model_artifact,
    predict_probabilities,
)
from entity_index import DuplicateEntityRecordError, EntityIndex
from features import FeatureConfig, extract_pair_features
from matcher import adapt_query_record
from normalise import (
    normalize_address,
    normalize_dob,
    normalize_member_number,
    normalize_name,
    normalize_phone,
)

__all__ = [
    "BatchConflictError",
    "BatchLinkResult",
    "CandidateEvaluation",
    "DuplicateBatchRecordError",
    "IncrementalLinker",
    "InvalidBatchRecordError",
    "LinkDecision",
    "ModelArtifactValidationError",
    "RecordLinkResult",
    "ReviewReconciliationConflictError",
    "ReviewReconciliationError",
    "ReviewReconciliationItem",
    "ReviewReconciliationSummary",
]

logger = logging.getLogger(__name__)

_HARD_ENTITY_CONFLICTS: frozenset[ReasonCode] = frozenset(
    {
        ReasonCode.DOB_CONFLICT,
        ReasonCode.NAME_CONFLICT,
        ReasonCode.PHONE_CONFLICT,
        ReasonCode.INSURANCE_CONFLICT,
        ReasonCode.GENDER_CONFLICT,
        ReasonCode.CONFLICTING_IDENTIFIERS,
        ReasonCode.POSSIBLE_TWIN,
        ReasonCode.POSSIBLE_FAMILY_MEMBER,
    }
)


class InvalidBatchRecordError(ValueError):
    """Raised when an incoming batch record fails structural/identifying validation."""


class DuplicateBatchRecordError(ValueError):
    """Raised when a batch contains duplicate source_record_id values."""


class BatchConflictError(ValueError):
    """Raised when a batch_id is reused with a different record payload."""


class ModelArtifactValidationError(ValueError):
    """Raised when a loaded model artifact fails integrity or contract checks."""


class ReviewReconciliationError(ValueError):
    """Raised when applying a review decision fails validation or entity lookup."""


class ReviewReconciliationConflictError(ReviewReconciliationError):
    """Raised when a review decision conflicts with an already-reconciled outcome."""


class LinkDecision(StrEnum):
    """Final incremental linking decision for one incoming record."""

    AUTO_LINK = "auto_link"
    MANUAL_REVIEW = "manual_review"
    NEW_ENTITY = "new_entity"


@dataclass(frozen=True)
class ReviewReconciliationItem:
    """Reconciliation result for one human-reviewed candidate decision."""

    review_id: str | None
    status: ReviewStatus
    incoming_record_id: str
    matched_record_id: str
    assigned_entity_id: str | None
    rejected_entity_id: str | None
    action: Literal[
        "linked",
        "rejected_singleton",
        "rejected_preserved",
        "rejected_unlinked",
        "idempotent_replay",
    ]
    idempotent_replay: bool
    pending_removed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "review_id": self.review_id,
            "status": self.status.value,
            "incoming_record_id": self.incoming_record_id,
            "matched_record_id": self.matched_record_id,
            "assigned_entity_id": self.assigned_entity_id,
            "rejected_entity_id": self.rejected_entity_id,
            "action": self.action,
            "idempotent_replay": self.idempotent_replay,
            "pending_removed": self.pending_removed,
        }


@dataclass(frozen=True)
class ReviewReconciliationSummary:
    """Batch summary produced by :meth:`IncrementalLinker.apply_review_decisions`."""

    total_processed: int
    approved_linked_count: int
    rejected_count: int
    idempotent_replay_count: int
    persisted_to_postgres: bool
    items: tuple[ReviewReconciliationItem, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_processed": self.total_processed,
            "approved_linked_count": self.approved_linked_count,
            "rejected_count": self.rejected_count,
            "idempotent_replay_count": self.idempotent_replay_count,
            "persisted_to_postgres": self.persisted_to_postgres,
            "items": [item.to_dict() for item in self.items],
        }


@dataclass(frozen=True)
class CandidateEvaluation:
    """Scored and safety-evaluated candidate record from the existing index."""

    record_id: str
    entity_id: str
    score: float
    raw_band: DecisionBand
    recommended_action: RecommendedAction
    requires_review: bool
    safety_flags: tuple[ReasonCode, ...]
    reason_codes: tuple[ReasonCode, ...]
    reasons: tuple[Reason, ...]
    blocking_strategies: tuple[str, ...]
    features: dict[str, float | int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "entity_id": self.entity_id,
            "score": self.score,
            "raw_band": self.raw_band.value,
            "recommended_action": self.recommended_action.value,
            "requires_review": self.requires_review,
            "safety_flags": [flag.value for flag in self.safety_flags],
            "reason_codes": [code.value for code in self.reason_codes],
            "blocking_strategies": list(self.blocking_strategies),
        }


@dataclass(frozen=True)
class RecordLinkResult:
    """Decision record produced for one incoming patient record."""

    source_record_id: str
    decision: LinkDecision
    assigned_entity_id: str | None
    matched_record_id: str | None
    score: float | None
    raw_band: DecisionBand | None
    reason_codes: tuple[ReasonCode, ...]
    safety_flags: tuple[ReasonCode, ...]
    decision_reason: str
    candidate_count: int
    candidates: tuple[CandidateEvaluation, ...]
    review_id: str | None
    model_version: str
    retrieval_ms: float
    scoring_ms: float
    reused_from_checkpoint: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_record_id": self.source_record_id,
            "decision": self.decision.value,
            "assigned_entity_id": self.assigned_entity_id,
            "matched_record_id": self.matched_record_id,
            "score": self.score,
            "raw_band": self.raw_band.value if self.raw_band is not None else None,
            "reason_codes": [code.value for code in self.reason_codes],
            "safety_flags": [flag.value for flag in self.safety_flags],
            "decision_reason": self.decision_reason,
            "candidate_count": self.candidate_count,
            "candidates": [cand.to_dict() for cand in self.candidates],
            "review_id": self.review_id,
            "model_version": self.model_version,
            "retrieval_ms": round(self.retrieval_ms, 3),
            "scoring_ms": round(self.scoring_ms, 3),
            "reused_from_checkpoint": self.reused_from_checkpoint,
        }

    @classmethod
    def from_checkpoint_dict(cls, payload: Mapping[str, Any]) -> RecordLinkResult:
        raw_band_val = payload.get("raw_band")
        return cls(
            source_record_id=str(payload["source_record_id"]),
            decision=LinkDecision(str(payload["decision"])),
            assigned_entity_id=(
                str(payload["assigned_entity_id"])
                if payload.get("assigned_entity_id") is not None
                else None
            ),
            matched_record_id=(
                str(payload["matched_record_id"])
                if payload.get("matched_record_id") is not None
                else None
            ),
            score=(
                float(payload["score"])
                if payload.get("score") is not None
                else None
            ),
            raw_band=DecisionBand(raw_band_val) if raw_band_val else None,
            reason_codes=tuple(
                ReasonCode(str(c)) for c in payload.get("reason_codes", ())
            ),
            safety_flags=tuple(
                ReasonCode(str(c)) for c in payload.get("safety_flags", ())
            ),
            decision_reason=str(payload["decision_reason"]),
            candidate_count=int(payload["candidate_count"]),
            candidates=(),
            review_id=(
                str(payload["review_id"])
                if payload.get("review_id") is not None
                else None
            ),
            model_version=str(payload["model_version"]),
            retrieval_ms=float(payload.get("retrieval_ms", 0.0)),
            scoring_ms=float(payload.get("scoring_ms", 0.0)),
            reused_from_checkpoint=True,
        )


@dataclass(frozen=True)
class BatchLinkResult:
    """Batch-level incremental linking summary and per-record outputs."""

    batch_id: str
    status: Literal["completed", "resumed_completed"]
    model_version: str
    review_threshold: float
    auto_match_threshold: float
    total_records: int
    auto_linked_count: int
    manual_review_count: int
    new_entity_count: int
    resumed_skipped_count: int
    idempotent_replay: bool
    total_candidates_evaluated: int
    avg_candidates_per_record: float
    total_retrieval_ms: float
    total_scoring_ms: float
    total_elapsed_ms: float
    results: tuple[RecordLinkResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "status": self.status,
            "model_version": self.model_version,
            "review_threshold": self.review_threshold,
            "auto_match_threshold": self.auto_match_threshold,
            "total_records": self.total_records,
            "auto_linked_count": self.auto_linked_count,
            "manual_review_count": self.manual_review_count,
            "new_entity_count": self.new_entity_count,
            "resumed_skipped_count": self.resumed_skipped_count,
            "idempotent_replay": self.idempotent_replay,
            "total_candidates_evaluated": self.total_candidates_evaluated,
            "avg_candidates_per_record": round(self.avg_candidates_per_record, 4),
            "total_retrieval_ms": round(self.total_retrieval_ms, 3),
            "total_scoring_ms": round(self.total_scoring_ms, 3),
            "total_elapsed_ms": round(self.total_elapsed_ms, 3),
            "results": [res.to_dict() for res in self.results],
        }


def _validate_model_artifact(artifact: ModelArtifact) -> ModelArtifact:
    if not isinstance(artifact, ModelArtifact):
        raise ModelArtifactValidationError(
            f"Expected ModelArtifact, got {type(artifact).__name__}."
        )
    if not artifact.model_version or not str(artifact.model_version).strip():
        raise ModelArtifactValidationError("ModelArtifact.model_version must be non-empty.")
    if tuple(artifact.feature_names) != FEATURE_NAMES:
        raise ModelArtifactValidationError(
            "ModelArtifact.feature_names do not match canonical 34 FEATURE_NAMES."
        )
    if not hasattr(artifact.model, "predict_proba"):
        raise ModelArtifactValidationError(
            "ModelArtifact.model must expose predict_proba()."
        )
    return artifact


def _record_digest(preserved: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        dict(sorted(preserved.items())),
        sort_keys=True,
        ensure_ascii=True,
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _normalize_and_validate_record(
    raw_record: Mapping[str, Any],
    *,
    id_column: str,
) -> tuple[str, dict[str, Any], dict[str, Any], str]:
    """Validate identifier, normalize fields via ``normalise.py``, preserve raw values."""
    if not isinstance(raw_record, Mapping):
        raise InvalidBatchRecordError("Each batch record must be a mapping.")

    raw_id = raw_record.get(id_column) or raw_record.get("record_id")
    if raw_id is None or (isinstance(raw_id, float) and np.isnan(raw_id)):
        raise InvalidBatchRecordError(f"Batch record missing required '{id_column}'.")
    rec_id = str(raw_id).strip()
    if not rec_id:
        raise InvalidBatchRecordError(f"Batch record has empty '{id_column}'.")

    preserved: dict[str, Any] = {}
    for k, v in raw_record.items():
        if isinstance(v, float) and np.isnan(v):
            preserved[str(k)] = None
        else:
            preserved[str(k)] = v
    if id_column not in preserved or preserved[id_column] in (None, ""):
        preserved[id_column] = rec_id

    _, adapted = adapt_query_record(preserved, id_column=id_column)

    # Normalize via Module 1 safely without altering preserved raw fields.
    norm_name = normalize_name(adapted.get("patient_name"))
    raw_dob = adapted.get("date_of_birth")
    norm_dob = normalize_dob(
        str(raw_dob) if raw_dob is not None else None,
        errors="coerce",
    )
    norm_phone = normalize_phone(
        str(adapted["phone_number"]) if adapted.get("phone_number") is not None else None
    )
    norm_address = normalize_address(
        str(adapted["address"]) if adapted.get("address") is not None else None
    )
    norm_member = normalize_member_number(
        str(adapted["insurance_member_number"])
        if adapted.get("insurance_member_number") is not None
        else None
    )

    if (
        norm_name is None
        and norm_dob is None
        and norm_phone is None
        and norm_address is None
        and norm_member is None
    ):
        raise InvalidBatchRecordError(
            f"Record '{rec_id}' has no usable identifying fields after normalisation."
        )

    return rec_id, preserved, adapted, _record_digest(preserved)


class IncrementalLinker:
    """Safety-aware incremental patient entity linker."""

    def __init__(
        self,
        index: EntityIndex,
        artifact: ModelArtifact,
        *,
        settings: Settings | None = None,
        review_service: ReviewService | None = None,
        feature_config: FeatureConfig | None = None,
        ambiguity_margin: float = 0.10,
    ) -> None:
        if ambiguity_margin < 0.0 or ambiguity_margin > 1.0:
            raise ValueError("ambiguity_margin must be in [0.0, 1.0].")
        self.index = index
        self.artifact = _validate_model_artifact(artifact)
        self.settings = settings or get_settings()
        self.review_service = review_service
        self.feature_config = feature_config or FeatureConfig()
        self.ambiguity_margin = float(ambiguity_margin)

    @classmethod
    def from_artifact(
        cls,
        index: EntityIndex,
        artifact_path: Path | str = DEFAULT_ARTIFACT_PATH,
        *,
        settings: Settings | None = None,
        review_service: ReviewService | None = None,
        feature_config: FeatureConfig | None = None,
        ambiguity_margin: float = 0.10,
    ) -> IncrementalLinker:
        """Load persisted :class:`ModelArtifact` and validate it strictly."""
        artifact = load_model_artifact(artifact_path)
        return cls(
            index=index,
            artifact=artifact,
            settings=settings,
            review_service=review_service,
            feature_config=feature_config,
            ambiguity_margin=ambiguity_margin,
        )

    def _score_candidates(
        self,
        rec_id: str,
        adapted_query: Mapping[str, Any],
    ) -> tuple[tuple[CandidateEvaluation, ...], float, float]:
        t_ret0 = time.perf_counter()
        raw_matches = self.index.retrieve_candidates(
            adapted_query, exclude_record_id=rec_id
        )
        retrieval_ms = (time.perf_counter() - t_ret0) * 1000.0
        if not raw_matches:
            return (), retrieval_ms, 0.0

        t_score0 = time.perf_counter()
        X = np.empty((len(raw_matches), len(FEATURE_NAMES)), dtype=np.float64)
        feature_dicts: list[dict[str, float | int]] = []
        for idx, cand in enumerate(raw_matches):
            target_rec = self.index.get_record(cand.record_id)
            feat = extract_pair_features(
                adapted_query, target_rec, config=self.feature_config
            )
            feature_dicts.append(feat)
            X[idx] = [float(feat[name]) for name in self.artifact.feature_names]

        probs = predict_probabilities(self.artifact.model, X)
        evaluated: list[CandidateEvaluation] = []
        for cand, prob, feat in zip(raw_matches, probs, feature_dicts):
            score = float(prob)
            raw_band = classify_score(score, self.settings)
            adapted = adapt_feature_evidence(feat)
            reasons = generate_reasons(adapted)
            safety = assess_safety(raw_band, adapted, reasons)
            evaluated.append(
                CandidateEvaluation(
                    record_id=cand.record_id,
                    entity_id=cand.entity_id,
                    score=score,
                    raw_band=raw_band,
                    recommended_action=safety.recommended_action,
                    requires_review=safety.requires_review,
                    safety_flags=safety.safety_flags,
                    reason_codes=tuple(r.code for r in reasons),
                    reasons=reasons,
                    blocking_strategies=cand.strategies,
                    features=feat,
                )
            )
        evaluated.sort(key=lambda item: (-item.score, item.record_id))
        scoring_ms = (time.perf_counter() - t_score0) * 1000.0
        return tuple(evaluated), retrieval_ms, scoring_ms

    def _decide(
        self,
        candidates: tuple[CandidateEvaluation, ...],
        *,
        incoming_record_id: str | None = None,
    ) -> tuple[
        LinkDecision,
        str | None,
        CandidateEvaluation | None,
        str,
    ]:
        """Choose AUTO_LINK, MANUAL_REVIEW, or NEW_ENTITY from entity-grouped evidence."""
        if not candidates:
            return LinkDecision.NEW_ENTITY, None, None, "no_candidates_retrieved"

        plausible = [
            cand for cand in candidates if cand.score >= self.settings.review_threshold
        ]
        if not plausible:
            return (
                LinkDecision.NEW_ENTITY,
                None,
                candidates[0],
                "all_candidates_below_review_threshold",
            )

        by_entity: dict[str, list[CandidateEvaluation]] = defaultdict(list)
        for cand in plausible:
            by_entity[cand.entity_id].append(cand)

        ranked_entities = sorted(
            by_entity.items(),
            key=lambda kv: (-kv[1][0].score, kv[0]),
        )
        top_entity_id, top_cands = ranked_entities[0]
        best = top_cands[0]

        # Ensure previously rejected pairs/entities never trigger future auto-merges.
        if incoming_record_id is not None and (
            self.index.is_entity_rejected(incoming_record_id, top_entity_id)
            or any(
                self.index.is_pair_rejected(incoming_record_id, c.record_id)
                for c in candidates
                if c.entity_id == top_entity_id
            )
        ):
            return (
                LinkDecision.MANUAL_REVIEW,
                None,
                best,
                "previously_rejected_match",
            )

        if len(ranked_entities) >= 2:
            _, second_cands = ranked_entities[1]
            second_best = second_cands[0]
            if (
                second_best.score >= self.settings.auto_match_threshold
                or (best.score - second_best.score) < self.ambiguity_margin
                or best.raw_band is not DecisionBand.AUTO_MATCH
            ):
                return (
                    LinkDecision.MANUAL_REVIEW,
                    None,
                    best,
                    "multi_entity_ambiguity",
                )

        if best.raw_band is not DecisionBand.AUTO_MATCH:
            return LinkDecision.MANUAL_REVIEW, None, best, "review_band"

        if best.requires_review or best.recommended_action is not RecommendedAction.AUTO_MATCH_ELIGIBLE:
            return LinkDecision.MANUAL_REVIEW, None, best, "safety_flag_override"

        # Anti-cascade safeguard: do not auto-merge into an entity if any other
        # retrieved record for that same entity exhibits a hard conflict or twin/family flag.
        for entity_cand in candidates:
            if entity_cand.entity_id != top_entity_id:
                continue
            if _HARD_ENTITY_CONFLICTS.intersection(entity_cand.safety_flags):
                return (
                    LinkDecision.MANUAL_REVIEW,
                    None,
                    best,
                    "entity_internal_conflict",
                )

        return LinkDecision.AUTO_LINK, top_entity_id, best, "auto_link_verified"

    def _enqueue_review_if_configured(
        self,
        rec_id: str,
        best_candidate: CandidateEvaluation | None,
    ) -> str | None:
        if self.review_service is None or best_candidate is None:
            return None

        payload = ReviewEnqueueRequest(
            record_a=rec_id,
            record_b=best_candidate.record_id,
            target_entity_id=best_candidate.entity_id,
            run_id=getattr(self.settings, "entity_index_run_id", None),
            score=best_candidate.score,
            raw_band=best_candidate.raw_band,
            recommended_action=RecommendedAction.MANUAL_REVIEW,
            reasons=list(best_candidate.reasons),
            safety_flags=list(best_candidate.safety_flags),
            features=dict(best_candidate.features),
            model_version=self.artifact.model_version,
            matcher_mode="ml",
            is_synthetic=False,
        )
        try:
            created = self.review_service.enqueue(payload)
            return created.review_id
        except DuplicatePendingReview:
            return None

    def process_batch(
        self,
        records: Iterable[Mapping[str, Any]] | Any,
        *,
        batch_id: str,
        state_path: Path | str | None = None,
        checkpoint_every: int = 25,
        on_record_committed: Callable[[RecordLinkResult], None] | None = None,
    ) -> BatchLinkResult:
        """Validate and process a batch of incoming records idempotently."""
        if not batch_id or not str(batch_id).strip():
            raise ValueError("batch_id must be a non-empty string.")
        clean_batch_id = str(batch_id).strip()
        if checkpoint_every < 1:
            raise ValueError("checkpoint_every must be at least 1.")

        if hasattr(records, "to_dict") and callable(records.to_dict):
            raw_rows: list[Mapping[str, Any]] = list(records.to_dict(orient="records"))
        else:
            raw_rows = list(records)

        id_col = self.index.blocking_config.id_column
        seen_in_batch: set[str] = set()
        validated: list[tuple[str, dict[str, Any], dict[str, Any], str]] = []
        for raw_row in raw_rows:
            rec_id, preserved, adapted, digest = _normalize_and_validate_record(
                raw_row, id_column=id_col
            )
            if rec_id in seen_in_batch:
                raise DuplicateBatchRecordError(
                    f"Duplicate source_record_id '{rec_id}' inside batch '{clean_batch_id}'."
                )
            seen_in_batch.add(rec_id)
            validated.append((rec_id, preserved, adapted, digest))

        batch_digest = hashlib.sha256(
            json.dumps([[r[0], r[3]] for r in validated], separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        prior_state = self.index.get_batch_state(clean_batch_id)
        if prior_state is not None:
            if prior_state.get("batch_digest") != batch_digest:
                raise BatchConflictError(
                    f"Batch '{clean_batch_id}' was previously recorded with different records."
                )
            if prior_state.get("status") == "completed":
                saved_results = tuple(
                    RecordLinkResult.from_checkpoint_dict(item)
                    for item in prior_state.get("results", [])
                )
                return self._summarize_batch(
                    batch_id=clean_batch_id,
                    status="completed",
                    results=saved_results,
                    resumed_skipped_count=len(saved_results),
                    idempotent_replay=True,
                    total_elapsed_ms=0.0,
                )

        # Fail fast if any incoming record not part of this batch's own in-progress
        # checkpoint already exists in the index or pending review queue.
        committed_map: dict[str, dict[str, Any]] = (
            dict(prior_state.get("committed_by_id", {}))
            if prior_state is not None
            else {}
        )
        for rec_id, _, _, digest in validated:
            if rec_id in committed_map:
                if committed_map[rec_id].get("digest") != digest:
                    raise BatchConflictError(
                        f"Checkpoint record '{rec_id}' digest mismatch in batch '{clean_batch_id}'."
                    )
                continue
            if self.index.has_record(rec_id) or self.index.is_pending_review(rec_id):
                raise DuplicateEntityRecordError(
                    f"Record '{rec_id}' was already processed in an earlier batch."
                )

        is_resume = prior_state is not None and bool(committed_map)
        t_batch0 = time.perf_counter()
        results: list[RecordLinkResult] = []
        resumed_skipped = 0

        self.index.init_batch_checkpoint(
            clean_batch_id,
            batch_digest,
            existing_committed=committed_map,
            existing_results=[
                committed_map[r[0]]["result"] for r in validated if r[0] in committed_map
            ],
        )

        for idx, (rec_id, preserved, adapted, digest) in enumerate(validated):
            if rec_id in committed_map:
                results.append(
                    RecordLinkResult.from_checkpoint_dict(committed_map[rec_id]["result"])
                )
                resumed_skipped += 1
                continue

            candidates, retrieval_ms, scoring_ms = self._score_candidates(
                rec_id, adapted
            )
            decision, target_entity_id, best_cand, decision_reason = self._decide(
                candidates, incoming_record_id=rec_id
            )

            review_id: str | None = None
            assigned_entity_id: str | None = None
            if decision is LinkDecision.AUTO_LINK:
                assert target_entity_id is not None and best_cand is not None
                assigned_entity_id = target_entity_id
                self.index.add_record(
                    preserved,
                    assigned_entity_id,
                    confidence_score=best_cand.score,
                    metadata={
                        "batch_id": clean_batch_id,
                        "decision": decision.value,
                        "matched_record_id": best_cand.record_id,
                        "model_version": self.artifact.model_version,
                    },
                )
            elif decision is LinkDecision.NEW_ENTITY:
                assigned_entity_id = self.index.allocate_new_entity_id()
                self.index.add_record(
                    preserved,
                    assigned_entity_id,
                    confidence_score=None,
                    metadata={
                        "batch_id": clean_batch_id,
                        "decision": decision.value,
                        "model_version": self.artifact.model_version,
                    },
                )
            else:
                review_id = self._enqueue_review_if_configured(rec_id, best_cand)
                self.index.mark_pending_review(
                    rec_id,
                    {
                        "batch_id": clean_batch_id,
                        "record": dict(preserved),
                        "matched_record_id": best_cand.record_id if best_cand else None,
                        "score": best_cand.score if best_cand else None,
                        "raw_band": best_cand.raw_band.value if best_cand else None,
                        "decision_reason": decision_reason,
                        "reason_codes": (
                            [c.value for c in best_cand.reason_codes] if best_cand else []
                        ),
                        "safety_flags": (
                            [f.value for f in best_cand.safety_flags] if best_cand else []
                        ),
                        "review_id": review_id,
                        "model_version": self.artifact.model_version,
                    },
                )

            rec_result = RecordLinkResult(
                source_record_id=rec_id,
                decision=decision,
                assigned_entity_id=assigned_entity_id,
                matched_record_id=best_cand.record_id if best_cand is not None else None,
                score=best_cand.score if best_cand is not None else None,
                raw_band=best_cand.raw_band if best_cand is not None else None,
                reason_codes=best_cand.reason_codes if best_cand is not None else (),
                safety_flags=best_cand.safety_flags if best_cand is not None else (),
                decision_reason=decision_reason,
                candidate_count=len(candidates),
                candidates=candidates,
                review_id=review_id,
                model_version=self.artifact.model_version,
                retrieval_ms=retrieval_ms,
                scoring_ms=scoring_ms,
                reused_from_checkpoint=False,
            )
            results.append(rec_result)

            self.index.append_batch_checkpoint(
                clean_batch_id, rec_id, digest, rec_result.to_dict()
            )
            logger.info(
                "incremental_record_linked",
                extra={
                    "batch_id": clean_batch_id,
                    "source_record_id": rec_id,
                    "decision": decision.value,
                    "decision_reason": decision_reason,
                    "assigned_entity_id": assigned_entity_id,
                    "model_version": self.artifact.model_version,
                    "review_threshold": self.settings.review_threshold,
                    "auto_match_threshold": self.settings.auto_match_threshold,
                    "candidate_count": len(candidates),
                    "score": rec_result.score,
                    "reason_codes": [c.value for c in rec_result.reason_codes],
                },
            )

            if state_path is not None and (idx + 1) % checkpoint_every == 0:
                self.index.save_state(state_path)
            if on_record_committed is not None:
                on_record_committed(rec_result)

        self.index.complete_batch_checkpoint(clean_batch_id)
        if state_path is not None:
            self.index.save_state(state_path)

        total_elapsed_ms = (time.perf_counter() - t_batch0) * 1000.0
        return self._summarize_batch(
            batch_id=clean_batch_id,
            status="resumed_completed" if is_resume else "completed",
            results=tuple(results),
            resumed_skipped_count=resumed_skipped,
            idempotent_replay=False,
            total_elapsed_ms=total_elapsed_ms,
        )

    def _summarize_batch(
        self,
        *,
        batch_id: str,
        status: Literal["completed", "resumed_completed"],
        results: tuple[RecordLinkResult, ...],
        resumed_skipped_count: int,
        idempotent_replay: bool,
        total_elapsed_ms: float,
    ) -> BatchLinkResult:
        auto_linked = sum(1 for r in results if r.decision is LinkDecision.AUTO_LINK)
        manual_review = sum(1 for r in results if r.decision is LinkDecision.MANUAL_REVIEW)
        new_entity = sum(1 for r in results if r.decision is LinkDecision.NEW_ENTITY)
        total_cands = sum(r.candidate_count for r in results)
        n = len(results)
        return BatchLinkResult(
            batch_id=batch_id,
            status=status,
            model_version=self.artifact.model_version,
            review_threshold=self.settings.review_threshold,
            auto_match_threshold=self.settings.auto_match_threshold,
            total_records=n,
            auto_linked_count=auto_linked,
            manual_review_count=manual_review,
            new_entity_count=new_entity,
            resumed_skipped_count=resumed_skipped_count,
            idempotent_replay=idempotent_replay,
            total_candidates_evaluated=total_cands,
            avg_candidates_per_record=(total_cands / n) if n > 0 else 0.0,
            total_retrieval_ms=sum(r.retrieval_ms for r in results),
            total_scoring_ms=sum(r.scoring_ms for r in results),
            total_elapsed_ms=total_elapsed_ms,
            results=results,
        )

    def _collect_decided_reviews_from_service(self) -> list[ReviewRecord]:
        if self.review_service is None:
            raise ReviewReconciliationError(
                "No decisions were supplied and no ReviewService is configured."
            )
        collected: list[ReviewRecord] = []
        for target_status in (ReviewStatus.APPROVED, ReviewStatus.REJECTED):
            offset = 0
            limit = 100
            while True:
                page = self.review_service.list_reviews(
                    status=target_status, limit=limit, offset=offset
                )
                collected.extend(page.items)
                offset += len(page.items)
                if offset >= page.total or not page.items:
                    break
        return collected

    def _normalize_review_item(
        self, raw: ReviewRecord | Mapping[str, Any]
    ) -> dict[str, Any]:
        if isinstance(raw, ReviewRecord):
            return {
                "review_id": raw.review_id,
                "record_a": raw.record_a,
                "record_b": raw.record_b,
                "status": raw.status,
                "score": float(raw.score),
                "target_entity_id": raw.target_entity_id,
                "decision_reason": raw.decision_reason,
                "model_version": raw.model_version,
            }
        if not isinstance(raw, Mapping):
            raise ReviewReconciliationError(
                f"Expected ReviewRecord or mapping, got {type(raw).__name__}."
            )
        raw_status = raw.get("status")
        if raw_status is None and "decision" in raw:
            dec = str(raw["decision"]).strip().lower()
            if dec == "approve":
                raw_status = ReviewStatus.APPROVED
            elif dec == "reject":
                raw_status = ReviewStatus.REJECTED
            else:
                raise ReviewReconciliationError(f"Unsupported review decision: {dec!r}")
        try:
            status_val = ReviewStatus(str(raw_status).strip().lower())
        except ValueError as exc:
            raise ReviewReconciliationError(
                f"Invalid review status: {raw_status!r}"
            ) from exc

        rec_a = str(raw.get("record_a", "")).strip()
        rec_b = str(raw.get("record_b", "")).strip()
        if not rec_a or not rec_b or rec_a == rec_b:
            raise ReviewReconciliationError(
                "Review decision must supply two distinct non-empty record IDs (record_a, record_b)."
            )
        target_eid = raw.get("target_entity_id")
        clean_target_eid = str(target_eid).strip() if target_eid not in (None, "") else None
        raw_rid = raw.get("review_id")
        return {
            "review_id": str(raw_rid).strip() if raw_rid not in (None, "") else None,
            "record_a": rec_a,
            "record_b": rec_b,
            "status": status_val,
            "score": float(raw["score"]) if raw.get("score") is not None else None,
            "target_entity_id": clean_target_eid,
            "decision_reason": (
                str(raw["decision_reason"]).strip()
                if raw.get("decision_reason") is not None
                else None
            ),
            "model_version": (
                str(raw["model_version"]).strip()
                if raw.get("model_version") is not None
                else self.artifact.model_version
            ),
        }

    def _resolve_incoming_and_target(
        self,
        rec_a: str,
        rec_b: str,
        explicit_target_eid: str | None,
    ) -> tuple[str, str, str | None]:
        """Return ``(incoming_record_id, matched_record_id, target_entity_id)``."""
        ent_a = self.index.get_entity_id(rec_a)
        ent_b = self.index.get_entity_id(rec_b)
        pend_a = self.index.is_pending_review(rec_a)
        pend_b = self.index.is_pending_review(rec_b)

        if pend_a and not pend_b:
            incoming, matched, inferred_eid = rec_a, rec_b, ent_b
        elif pend_b and not pend_a:
            incoming, matched, inferred_eid = rec_b, rec_a, ent_a
        elif ent_b is not None and ent_a is None:
            incoming, matched, inferred_eid = rec_a, rec_b, ent_b
        elif ent_a is not None and ent_b is None:
            incoming, matched, inferred_eid = rec_b, rec_a, ent_a
        else:
            incoming, matched, inferred_eid = rec_a, rec_b, ent_b

        if explicit_target_eid is not None:
            if not self.index.get_entity_records(explicit_target_eid):
                raise ReviewReconciliationError(
                    f"Target entity '{explicit_target_eid}' does not exist in EntityIndex."
                )
            if inferred_eid is not None and inferred_eid != explicit_target_eid:
                raise ReviewReconciliationConflictError(
                    f"Matched record '{matched}' belongs to '{inferred_eid}', "
                    f"which conflicts with requested target_entity_id '{explicit_target_eid}'."
                )
            target_eid: str | None = explicit_target_eid
        else:
            target_eid = inferred_eid

        return incoming, matched, target_eid

    def apply_review_decisions(
        self,
        decisions: Iterable[ReviewRecord | Mapping[str, Any]] | None = None,
        *,
        records_lookup: Mapping[str, Mapping[str, Any]] | None = None,
        create_new_entity_on_reject: bool = True,
        state_path: Path | str | None = None,
        run_id: str | None = None,
        pg_cfg: Any = None,
        pg_connection: Any = None,
    ) -> ReviewReconciliationSummary:
        """Reconcile human review decisions back into EntityIndex cleanly and idempotently.

        If ``decisions`` is ``None``, fetches decided (``APPROVED``/``REJECTED``)
        reviews from ``self.review_service``. On any validation or persistence error,
        rolls back all in-memory index mutations atomically.
        """
        raw_items = (
            list(decisions)
            if decisions is not None
            else self._collect_decided_reviews_from_service()
        )
        normalized_items = [self._normalize_review_item(item) for item in raw_items]
        snapshot = self.index._snapshot_state()

        reconciled_items: list[ReviewReconciliationItem] = []
        approved_count = 0
        rejected_count = 0
        replay_count = 0

        try:
            for item in normalized_items:
                review_id = item["review_id"]
                status_val: ReviewStatus = item["status"]
                if status_val is ReviewStatus.PENDING:
                    raise ReviewReconciliationError(
                        f"Review '{review_id or item['record_a']}' is still pending; "
                        "approve or reject it before reconciliation."
                    )

                incoming_id, matched_id, target_eid = self._resolve_incoming_and_target(
                    item["record_a"], item["record_b"], item["target_entity_id"]
                )
                review_key = review_id or (
                    f"pair::{min(incoming_id, matched_id)}::{max(incoming_id, matched_id)}"
                )
                prior = self.index.get_resolved_review(review_key)

                if prior is not None:
                    prior_status = ReviewStatus(str(prior["status"]))
                    if prior_status is not status_val:
                        raise ReviewReconciliationConflictError(
                            f"Review '{review_key}' was already reconciled as "
                            f"'{prior_status.value}', conflicting with '{status_val.value}'."
                        )
                    if (
                        status_val is ReviewStatus.APPROVED
                        and target_eid is not None
                        and prior.get("assigned_entity_id") != target_eid
                    ):
                        raise ReviewReconciliationConflictError(
                            f"Approved review '{review_key}' previously linked to "
                            f"'{prior.get('assigned_entity_id')}', conflicting with '{target_eid}'."
                        )
                    pending_existed = self.index.remove_pending_review(incoming_id) is not None
                    replay_count += 1
                    reconciled_items.append(
                        ReviewReconciliationItem(
                            review_id=review_id,
                            status=status_val,
                            incoming_record_id=incoming_id,
                            matched_record_id=matched_id,
                            assigned_entity_id=prior.get("assigned_entity_id"),
                            rejected_entity_id=prior.get("rejected_entity_id"),
                            action="idempotent_replay",
                            idempotent_replay=True,
                            pending_removed=pending_existed,
                        )
                    )
                    continue

                pending_payload = self.index.pending_reviews.get(incoming_id)
                incoming_record: Mapping[str, Any] | None = None
                if pending_payload and isinstance(pending_payload.get("record"), Mapping):
                    incoming_record = pending_payload["record"]
                elif records_lookup is not None and incoming_id in records_lookup:
                    incoming_record = records_lookup[incoming_id]

                if status_val is ReviewStatus.APPROVED:
                    if target_eid is None:
                        raise ReviewReconciliationError(
                            f"Cannot apply approved review '{review_key}': target entity "
                            f"for '{matched_id}' does not exist in EntityIndex."
                        )
                    existing_incoming_eid = self.index.get_entity_id(incoming_id)
                    if existing_incoming_eid is not None:
                        if existing_incoming_eid == target_eid:
                            pending_removed = (
                                self.index.remove_pending_review(incoming_id) is not None
                            )
                            self.index.record_resolved_review(
                                review_key,
                                {
                                    "review_id": review_id,
                                    "status": status_val.value,
                                    "record_id": incoming_id,
                                    "matched_record_id": matched_id,
                                    "assigned_entity_id": target_eid,
                                },
                            )
                            replay_count += 1
                            reconciled_items.append(
                                ReviewReconciliationItem(
                                    review_id=review_id,
                                    status=status_val,
                                    incoming_record_id=incoming_id,
                                    matched_record_id=matched_id,
                                    assigned_entity_id=target_eid,
                                    rejected_entity_id=None,
                                    action="idempotent_replay",
                                    idempotent_replay=True,
                                    pending_removed=pending_removed,
                                )
                            )
                            continue
                        raise ReviewReconciliationConflictError(
                            f"Incoming record '{incoming_id}' already belongs to '{existing_incoming_eid}' "
                            f"and cannot be silently merged into '{target_eid}'."
                        )

                    if incoming_record is None:
                        raise ReviewReconciliationError(
                            f"Original record payload for '{incoming_id}' is unavailable "
                            "in EntityIndex pending_reviews or records_lookup."
                        )

                    self.index.add_record(
                        incoming_record,
                        target_eid,
                        confidence_score=item["score"],
                        metadata={
                            "decision": "review_approved",
                            "review_id": review_id,
                            "matched_record_id": matched_id,
                            "model_version": item["model_version"],
                            "decision_reason": item["decision_reason"],
                        },
                    )
                    self.index.record_resolved_review(
                        review_key,
                        {
                            "review_id": review_id,
                            "status": status_val.value,
                            "record_id": incoming_id,
                            "matched_record_id": matched_id,
                            "assigned_entity_id": target_eid,
                        },
                    )
                    approved_count += 1
                    reconciled_items.append(
                        ReviewReconciliationItem(
                            review_id=review_id,
                            status=status_val,
                            incoming_record_id=incoming_id,
                            matched_record_id=matched_id,
                            assigned_entity_id=target_eid,
                            rejected_entity_id=None,
                            action="linked",
                            idempotent_replay=False,
                            pending_removed=True,
                        )
                    )
                else:
                    # ReviewStatus.REJECTED: ensure no merge with rejected entity and prevent
                    # automatic merging on subsequent incoming batches.
                    rejected_eid = target_eid or self.index.get_entity_id(matched_id)
                    existing_incoming_eid = self.index.get_entity_id(incoming_id)
                    if (
                        existing_incoming_eid is not None
                        and rejected_eid is not None
                        and existing_incoming_eid == rejected_eid
                    ):
                        raise ReviewReconciliationConflictError(
                            f"Cannot reject review '{review_key}': '{incoming_id}' and "
                            f"'{matched_id}' are already linked to '{rejected_eid}'."
                        )

                    pending_removed = (
                        self.index.remove_pending_review(incoming_id) is not None
                    )
                    assigned_eid: str | None = existing_incoming_eid
                    if existing_incoming_eid is not None:
                        action: Literal[
                            "rejected_singleton",
                            "rejected_preserved",
                            "rejected_unlinked",
                        ] = "rejected_preserved"
                    elif create_new_entity_on_reject and incoming_record is not None:
                        assigned_eid = self.index.allocate_new_entity_id()
                        self.index.add_record(
                            incoming_record,
                            assigned_eid,
                            confidence_score=None,
                            metadata={
                                "decision": "review_rejected_singleton",
                                "review_id": review_id,
                                "rejected_record_id": matched_id,
                                "rejected_entity_id": rejected_eid,
                                "model_version": item["model_version"],
                                "decision_reason": item["decision_reason"],
                            },
                        )
                        action = "rejected_singleton"
                    else:
                        action = "rejected_unlinked"

                    self.index.record_resolved_review(
                        review_key,
                        {
                            "review_id": review_id,
                            "status": status_val.value,
                            "record_id": incoming_id,
                            "matched_record_id": matched_id,
                            "assigned_entity_id": assigned_eid,
                            "rejected_entity_id": rejected_eid,
                        },
                        rejected_pair=(incoming_id, matched_id),
                        rejected_entity_link=(
                            (incoming_id, rejected_eid)
                            if rejected_eid is not None
                            else None
                        ),
                    )
                    rejected_count += 1
                    reconciled_items.append(
                        ReviewReconciliationItem(
                            review_id=review_id,
                            status=status_val,
                            incoming_record_id=incoming_id,
                            matched_record_id=matched_id,
                            assigned_entity_id=assigned_eid,
                            rejected_entity_id=rejected_eid,
                            action=action,
                            idempotent_replay=False,
                            pending_removed=pending_removed,
                        )
                    )

            if state_path is not None:
                self.index.save_state(state_path)
            persisted_pg = False
            if run_id is not None:
                self.index.persist_to_postgres(
                    run_id,
                    cfg=pg_cfg,
                    connection=pg_connection,
                    update_existing=True,
                )
                persisted_pg = True
        except Exception:
            self.index._restore_snapshot(snapshot)
            raise

        return ReviewReconciliationSummary(
            total_processed=len(reconciled_items),
            approved_linked_count=approved_count,
            rejected_count=rejected_count,
            idempotent_replay_count=replay_count,
            persisted_to_postgres=persisted_pg,
            items=tuple(reconciled_items),
        )

    def reconcile_review_decision(
        self,
        review_id: str,
        request: ReviewDecisionRequest | Mapping[str, Any],
        *,
        reviewer_id: str,
        records_lookup: Mapping[str, Mapping[str, Any]] | None = None,
        create_new_entity_on_reject: bool = True,
        state_path: Path | str | None = None,
        run_id: str | None = None,
        pg_cfg: Any = None,
        pg_connection: Any = None,
    ) -> tuple[ReviewRecord, ReviewReconciliationSummary]:
        """Record a decision through ``ReviewService`` and reconcile it immediately."""
        if self.review_service is None:
            raise ReviewReconciliationError(
                "ReviewService must be configured on IncrementalLinker to call reconcile_review_decision()."
            )
        decided = self.review_service.decide(
            review_id, request, reviewer_id=reviewer_id
        )
        summary = self.apply_review_decisions(
            [decided],
            records_lookup=records_lookup,
            create_new_entity_on_reject=create_new_entity_on_reject,
            state_path=state_path,
            run_id=run_id,
            pg_cfg=pg_cfg,
            pg_connection=pg_connection,
        )
        return decided, summary
