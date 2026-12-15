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
    ReviewEnqueueRequest,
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


class LinkDecision(StrEnum):
    """Final incremental linking decision for one incoming record."""

    AUTO_LINK = "auto_link"
    MANUAL_REVIEW = "manual_review"
    NEW_ENTITY = "new_entity"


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
                candidates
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
