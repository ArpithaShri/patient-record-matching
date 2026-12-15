"""Runtime coordination between IncrementalLinker, EntityIndex, ReviewService, and API."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import Any
from uuid import uuid4

from sqlalchemy import Engine, text
from sqlalchemy.exc import SQLAlchemyError

from api.config import Settings
from api.schemas import (
    BatchLinkDecisionItem,
    BatchLinkRequest,
    BatchLinkResponse,
    EntityDetailResponse,
    EntityListResponse,
    EntitySummary,
    MatchRequest,
    ReconciliationItemStatus,
    ReconciliationRunRequest,
    ReconciliationRunResponse,
    ReviewRecord,
    ReviewStatus,
)
from api.services.matcher import MatchingEngineUnavailable
from api.services.review_service import ReviewService
from classifier import ModelArtifact
from entity_index import EntityIndex, PostgresRestorationError
from incremental_linker import (
    IncrementalLinker,
    LinkDecision,
    ReviewReconciliationError,
    ReviewReconciliationSummary,
)

logger = logging.getLogger(__name__)

_OUTCOME_MAP: dict[LinkDecision, str] = {
    LinkDecision.AUTO_LINK: "AUTO_LINK",
    LinkDecision.MANUAL_REVIEW: "MANUAL_REVIEW",
    LinkDecision.NEW_ENTITY: "NEW_ENTITY",
}


class LinkingRuntimeService:
    """Thread-safe service wrapping ``EntityIndex`` and ``IncrementalLinker`` for API endpoints."""

    def __init__(
        self,
        *,
        entity_index: EntityIndex,
        artifact: ModelArtifact,
        settings: Settings,
        state_path: Path | None = None,
        run_id: str | None = None,
        db_engine: Engine | None = None,
    ) -> None:
        self._lock = RLock()
        self.entity_index = entity_index
        self.artifact = artifact
        self.settings = settings
        self.state_path = state_path
        self.run_id = run_id
        self.db_engine = db_engine
        self.linker = IncrementalLinker(
            index=entity_index,
            artifact=artifact,
            settings=settings,
        )

    def _open_raw_pg_connection(self) -> tuple[Any, Any]:
        """Return ``(sa_connection, raw_dbapi_connection)`` when Postgres is configured."""
        if self.db_engine is None:
            return None, None
        sa_conn = self.db_engine.connect()
        raw_conn = getattr(sa_conn.connection, "driver_connection", None) or sa_conn.connection
        return sa_conn, raw_conn

    def _lookup_raw_records_from_pg(self, record_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
        """Fetch raw source records by ID from PostgreSQL if available."""
        ids = [rid for rid in dict.fromkeys(record_ids) if rid]
        if self.db_engine is None or not ids:
            return {}
        found: dict[str, dict[str, Any]] = {}
        try:
            with self.db_engine.connect() as conn:
                for rec_id in ids:
                    row = (
                        conn.execute(
                            text(
                                """
                                SELECT source_record_id,
                                       patient_name,
                                       date_of_birth_raw AS date_of_birth,
                                       gender_raw AS gender,
                                       phone_number_raw AS phone_number,
                                       address_raw AS address,
                                       insurance_member_number_raw AS insurance_member_number,
                                       source_system,
                                       record_date_raw AS record_date
                                FROM raw.source_records
                                WHERE source_record_id = :rec_id
                                """
                            ),
                            {"rec_id": rec_id},
                        )
                        .mappings()
                        .first()
                    )
                    if row is not None:
                        found[rec_id] = dict(row)
        except SQLAlchemyError:
            logger.warning("pg_raw_record_lookup_failed", exc_info=True)
        return found

    def _convert_batch_records(
        self, items: SequenceOrList[MatchRequest | Mapping[str, Any]]
    ) -> list[dict[str, Any]]:
        converted: list[dict[str, Any]] = []
        for idx, item in enumerate(items):
            raw = item.to_matcher_record() if isinstance(item, MatchRequest) else dict(item)
            rec_id = raw.get("source_record_id") or raw.get("record_id")
            if rec_id is None or not str(rec_id).strip():
                rec_id = f"API_BATCH_{uuid4().hex[:12].upper()}_{idx}"
            raw["source_record_id"] = str(rec_id).strip()
            converted.append(raw)
        return converted

    def process_batch(
        self,
        request: BatchLinkRequest,
        *,
        review_service: ReviewService | None = None,
    ) -> BatchLinkResponse:
        """Validate, link, optionally enqueue manual reviews, and persist a batch."""
        batch_id = request.batch_id or f"api_batch_{uuid4().hex[:12]}"
        effective_run_id = request.run_id or self.run_id
        records = self._convert_batch_records(request.records)

        with self._lock:
            self.linker.settings = self.settings
            previous_service = self.linker.review_service
            self.linker.review_service = review_service if request.enqueue_reviews else None
            try:
                batch_result = self.linker.process_batch(
                    records,
                    batch_id=batch_id,
                    state_path=self.state_path if request.persist else None,
                )
            finally:
                self.linker.review_service = previous_service

            persisted_pg = False
            if request.persist and self.db_engine is not None and effective_run_id:
                sa_conn, raw_conn = self._open_raw_pg_connection()
                try:
                    self.entity_index.persist_to_postgres(
                        effective_run_id,
                        connection=raw_conn,
                        update_existing=True,
                    )
                    persisted_pg = True
                finally:
                    if sa_conn is not None:
                        sa_conn.close()

        decisions = [
            BatchLinkDecisionItem(
                source_record_id=item.source_record_id,
                outcome=_OUTCOME_MAP[item.decision],  # type: ignore[arg-type]
                assigned_entity_id=item.assigned_entity_id,
                matched_record_id=item.matched_record_id,
                score=item.score,
                raw_band=item.raw_band,
                review_id=item.review_id,
                safety_flags=list(item.safety_flags),
                reason_codes=list(item.reason_codes),
                decision_reason=item.decision_reason,
                candidate_count=item.candidate_count,
                reused_from_checkpoint=item.reused_from_checkpoint,
            )
            for item in batch_result.results
        ]
        enqueued_reviews = sum(1 for d in decisions if d.review_id is not None)
        return BatchLinkResponse(
            batch_id=batch_result.batch_id,
            run_id=effective_run_id,
            status=batch_result.status,
            model_version=self.artifact.model_version,
            total_records=batch_result.total_records,
            auto_linked=batch_result.auto_linked_count,
            manual_review=batch_result.manual_review_count,
            new_entities=batch_result.new_entity_count,
            enqueued_reviews=enqueued_reviews,
            persisted_to_postgres=persisted_pg,
            decisions=decisions,
        )

    def reconcile_review_record(
        self,
        review: ReviewRecord,
        *,
        review_service: ReviewService,
        run_id: str | None = None,
        persist: bool = True,
    ) -> tuple[ReviewRecord, ReviewReconciliationSummary | None]:
        """Reconcile a decided review record into ``EntityIndex`` and persist state."""
        if review.status is ReviewStatus.PENDING:
            return review, None

        effective_run_id = run_id or review.run_id or self.run_id
        with self._lock:
            records_lookup: dict[str, dict[str, Any]] = {}
            missing_ids: list[str] = []
            for rec_id in (review.record_a, review.record_b):
                if self.entity_index.has_record(rec_id):
                    records_lookup[rec_id] = self.entity_index.get_record(rec_id)
                elif rec_id not in self.entity_index._pending_reviews:
                    missing_ids.append(rec_id)
            if missing_ids:
                records_lookup.update(self._lookup_raw_records_from_pg(missing_ids))

            sa_conn = None
            raw_conn = None
            if persist and self.db_engine is not None and effective_run_id:
                sa_conn, raw_conn = self._open_raw_pg_connection()

            try:
                summary = self.linker.apply_review_decisions(
                    [review],
                    records_lookup=records_lookup,
                    create_new_entity_on_reject=True,
                    state_path=self.state_path if persist else None,
                    run_id=effective_run_id if persist and raw_conn is not None else None,
                    pg_connection=raw_conn,
                )
            except (ReviewReconciliationError, SQLAlchemyError, RuntimeError, ValueError, KeyError) as exc:
                logger.warning(
                    "review_reconciliation_failed",
                    extra={"error_type": type(exc).__name__},
                )
                failed_record = review_service.update_reconciliation_state(
                    review.review_id,
                    reconciliation_status="failed",
                    reconciliation_error=str(exc),
                )
                return failed_record, None
            finally:
                if sa_conn is not None:
                    sa_conn.close()

            item = summary.items[0]
            updated = review_service.update_reconciliation_state(
                review.review_id,
                reconciliation_status="completed",
                assigned_entity_id=item.assigned_entity_id,
                reconciled_at=datetime.now(UTC),
                reconciliation_error=None,
            )
            return updated, summary

    def reconcile_pending(
        self,
        request: ReconciliationRunRequest,
        *,
        review_service: ReviewService,
    ) -> ReconciliationRunResponse:
        """Reconcile all pending/failed decided reviews (idempotent & retry-safe)."""
        effective_run_id = request.run_id or self.run_id
        if request.review_ids is not None:
            candidates = [review_service.get_review(rid) for rid in request.review_ids]
            candidates = [
                r
                for r in candidates
                if r.status in {ReviewStatus.APPROVED, ReviewStatus.REJECTED}
            ]
        else:
            candidates = review_service.list_reconciliation_pending(run_id=request.run_id)

        items_out: list[ReconciliationItemStatus] = []
        approved_linked = 0
        rejected_kept = 0
        replays = 0
        failed = 0
        persisted_pg = False

        for review in candidates:
            updated, summary = self.reconcile_review_record(
                review,
                review_service=review_service,
                run_id=effective_run_id,
                persist=request.persist,
            )
            if summary is None or not summary.items:
                failed += 1
                items_out.append(
                    ReconciliationItemStatus(
                        review_id=review.review_id,
                        record_id=review.record_a,
                        decision="approved"
                        if review.status is ReviewStatus.APPROVED
                        else "rejected",
                        action="failed",
                        assigned_entity_id=updated.assigned_entity_id,
                        reconciliation_status="failed",
                        error=updated.reconciliation_error,
                    )
                )
                continue

            rec_item = summary.items[0]
            approved_linked += summary.approved_linked_count
            rejected_kept += summary.rejected_count
            replays += summary.idempotent_replay_count
            persisted_pg = persisted_pg or summary.persisted_to_postgres
            items_out.append(
                ReconciliationItemStatus(
                    review_id=review.review_id,
                    record_id=rec_item.incoming_record_id,
                    decision="approved"
                    if review.status is ReviewStatus.APPROVED
                    else "rejected",
                    action=rec_item.action,
                    assigned_entity_id=rec_item.assigned_entity_id,
                    reconciliation_status="completed",
                    error=None,
                )
            )

        return ReconciliationRunResponse(
            processed=len(items_out),
            approved_linked=approved_linked,
            rejected_kept_separate=rejected_kept,
            idempotent_replays=replays,
            failed=failed,
            persisted_to_postgres=persisted_pg,
            items=items_out,
        )

    def _resolve_index_for_run(self, run_id: str | None) -> tuple[EntityIndex, str | None]:
        if run_id is None or run_id == self.run_id:
            return self.entity_index, self.run_id
        if self.db_engine is None:
            raise MatchingEngineUnavailable(
                f"Cannot inspect run_id='{run_id}' without PostgreSQL configured."
            )
        with self.db_engine.connect() as conn:
            raw_conn = getattr(conn.connection, "driver_connection", None) or conn.connection
            try:
                loaded = EntityIndex.from_postgres(run_id, connection=raw_conn)
            except PostgresRestorationError as exc:
                raise KeyError(str(exc)) from exc
            return loaded, run_id

    def list_entities(
        self, *, limit: int = 50, offset: int = 0, run_id: str | None = None
    ) -> EntityListResponse:
        with self._lock:
            index, active_run = self._resolve_index_for_run(run_id)
            entity_ids = index.list_entity_ids()
            total = len(entity_ids)
            page_ids = entity_ids[offset : offset + limit]
            items = [
                EntitySummary(
                    entity_id=eid,
                    record_ids=list(index.get_entity_records(eid)),
                    record_count=len(index.get_entity_records(eid)),
                )
                for eid in page_ids
            ]
        return EntityListResponse(
            items=items,
            total=total,
            limit=limit,
            offset=offset,
            run_id=active_run,
        )

    def get_entity(
        self, entity_id: str, *, run_id: str | None = None
    ) -> EntityDetailResponse:
        with self._lock:
            index, active_run = self._resolve_index_for_run(run_id)
            record_ids = list(index.get_entity_records(entity_id))
            if not record_ids:
                raise KeyError(f"Entity '{entity_id}' not found.")
            records = [index.get_record(rid) for rid in record_ids]
            metadata = {rid: index.get_record_metadata(rid) for rid in record_ids}
        return EntityDetailResponse(
            entity_id=entity_id,
            run_id=active_run,
            record_count=len(record_ids),
            record_ids=record_ids,
            records=records,
            metadata=metadata,
        )


SequenceOrList = list
def load_evaluation_summary(settings: Settings) -> dict[str, Any]:
    """Load non-sensitive evaluation summary JSON if available."""
    candidates = []
    if settings.evaluation_summary_path:
        candidates.append(Path(settings.evaluation_summary_path))
    candidates.extend(
        [
            Path("artifacts/module6/evaluation_summary.json"),
            Path("artifacts/evaluation/error_analysis_summary.json"),
            Path("artifacts/models/model_comparison.json"),
            Path("artifacts/reports/model_comparison_metrics.json"),
        ]
    )
    for path in candidates:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError("No evaluation summary artifact is present.")
