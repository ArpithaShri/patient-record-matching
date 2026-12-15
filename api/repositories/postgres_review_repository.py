"""PostgreSQL-backed review repository with transactional atomic decisions."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import URL, Engine, create_engine, text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from api.repositories.review_repository import (
    DuplicatePendingReview,
    ReviewDecisionConflict,
    ReviewNotFound,
    ReviewRepositoryUnavailable,
)
from api.schemas import (
    ReviewAuditEvent,
    ReviewDecisionRequest,
    ReviewRecord,
    ReviewStatus,
)


def _as_utc(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value)
    elif isinstance(value, datetime):
        parsed = value
    else:
        raise TypeError(f"Unsupported timestamp value: {value!r}")
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _decode_json(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, str):
        return json.loads(value)
    return value


def _is_unique_violation(exc: IntegrityError) -> bool:
    orig = getattr(exc, "orig", None)
    pgcode = getattr(orig, "pgcode", None) or getattr(orig, "sqlstate", None)
    if pgcode == "23505":
        return True
    msg = str(exc).lower()
    return (
        "unique constraint" in msg
        or "uq_review_queue_pending_pair_version" in msg
        or "duplicate key value violates unique constraint" in msg
    )


class PostgresReviewRepository:
    """Durable SQL-backed review repository compatible with PostgreSQL ``review.*`` tables."""

    mode = "postgres"

    def __init__(
        self,
        database_url: str | URL | None = None,
        *,
        engine: Engine | None = None,
        schema: str | None = "review",
        verify_on_init: bool = True,
    ) -> None:
        if engine is not None:
            self._engine = engine
            self._owns_engine = False
        elif isinstance(database_url, URL) or (
            isinstance(database_url, str) and database_url.strip()
        ):
            try:
                self._engine = create_engine(database_url, pool_pre_ping=True)
            except (SQLAlchemyError, ImportError, OSError) as exc:
                raise ReviewRepositoryUnavailable(
                    f"PostgreSQL review persistence is unavailable: {type(exc).__name__}"
                ) from exc
            self._owns_engine = True
        else:
            raise ReviewRepositoryUnavailable(
                "PostgreSQL review persistence requires DATABASE_URL."
            )

        self._schema = schema.strip() if schema else None
        self._queue_table = (
            f"{self._schema}.review_queue" if self._schema else "review_queue"
        )
        self._audit_table = (
            f"{self._schema}.review_decision_audit"
            if self._schema
            else "review_decision_audit"
        )
        if verify_on_init:
            self.verify_connection()

    @property
    def engine(self) -> Engine:
        return self._engine

    @property
    def _is_postgres(self) -> bool:
        return self._engine.dialect.name == "postgresql"

    def _json_param_expr(self, name: str) -> str:
        return f"CAST(:{name} AS jsonb)" if self._is_postgres else f":{name}"

    def _uuid_param_expr(self, name: str) -> str:
        return f"CAST(:{name} AS uuid)" if self._is_postgres else f":{name}"

    def verify_connection(self) -> None:
        """Confirm database connectivity and availability of the review tables."""
        try:
            with self._engine.connect() as conn:
                conn.execute(text(f"SELECT 1 FROM {self._queue_table} LIMIT 1"))
                conn.execute(text(f"SELECT 1 FROM {self._audit_table} LIMIT 1"))
        except SQLAlchemyError as exc:
            raise ReviewRepositoryUnavailable(
                f"PostgreSQL review persistence is unavailable: {type(exc).__name__}"
            ) from exc

    def _row_to_review(
        self,
        row: Mapping[str, Any],
        *,
        audit_history: Sequence[ReviewAuditEvent] = (),
    ) -> ReviewRecord:
        return ReviewRecord.model_validate(
            {
                "review_id": str(row["review_id"]),
                "record_a": row["record_a"],
                "record_b": row["record_b"],
                "target_entity_id": row["target_entity_id"],
                "assigned_entity_id": row["assigned_entity_id"],
                "run_id": row["run_id"],
                "score": float(row["score"]),
                "raw_band": row["raw_band"],
                "recommended_action": row["recommended_action"],
                "reason_codes": _decode_json(row["reason_codes"], []),
                "reasons": _decode_json(row["reasons"], []),
                "safety_flags": _decode_json(row["safety_flags"], []),
                "features": _decode_json(row["features"], {}),
                "model_version": row["model_version"],
                "matcher_mode": row["matcher_mode"],
                "is_synthetic": bool(row["is_synthetic"]),
                "status": row["status"],
                "created_at": _as_utc(row["created_at"]),
                "reviewed_at": _as_utc(row["reviewed_at"]),
                "reviewer_id": row["reviewer_id"],
                "decision_reason": row["decision_reason"],
                "merge_status": row["merge_status"],
                "reconciliation_status": row["reconciliation_status"],
                "reconciled_at": _as_utc(row["reconciled_at"]),
                "reconciliation_error": row["reconciliation_error"],
                "audit_history": list(audit_history),
            }
        )

    def _row_to_audit(self, row: Mapping[str, Any]) -> ReviewAuditEvent:
        return ReviewAuditEvent.model_validate(
            {
                "event_id": str(row["event_id"]),
                "review_id": str(row["review_id"]),
                "previous_status": row["previous_status"],
                "new_status": row["new_status"],
                "reviewer_id": row["reviewer_id"],
                "decision_reason": row["decision_reason"],
                "timestamp": _as_utc(row["created_at"]),
                "model_version": row["model_version"],
            }
        )

    def _load_audit_events_conn(
        self, conn: Any, review_id: str
    ) -> list[ReviewAuditEvent]:
        rows = (
            conn.execute(
                text(
                    f"""
                    SELECT event_id, review_id, previous_status, new_status,
                           reviewer_id, decision_reason, model_version, created_at
                    FROM {self._audit_table}
                    WHERE review_id = {self._uuid_param_expr("review_id")}
                    ORDER BY created_at ASC, event_id ASC
                    """
                ),
                {"review_id": review_id},
            )
            .mappings()
            .all()
        )
        return [self._row_to_audit(row) for row in rows]

    def enqueue(self, review: ReviewRecord) -> ReviewRecord:
        pair_low, pair_high = sorted((review.record_a, review.record_b))
        params = {
            "review_id": review.review_id,
            "record_a": review.record_a,
            "record_b": review.record_b,
            "pair_low": pair_low,
            "pair_high": pair_high,
            "target_entity_id": review.target_entity_id,
            "assigned_entity_id": review.assigned_entity_id,
            "run_id": review.run_id,
            "score": float(review.score),
            "raw_band": review.raw_band.value,
            "recommended_action": review.recommended_action.value,
            "reason_codes": json.dumps([c.value for c in review.reason_codes]),
            "reasons": json.dumps([r.model_dump(mode="json") for r in review.reasons]),
            "safety_flags": json.dumps([f.value for f in review.safety_flags]),
            "features": json.dumps(review.features),
            "model_version": review.model_version,
            "model_version_key": review.model_version or "",
            "matcher_mode": review.matcher_mode,
            "is_synthetic": bool(review.is_synthetic),
            "status": review.status.value,
            "created_at": review.created_at,
            "updated_at": review.created_at,
            "reviewed_at": review.reviewed_at,
            "reviewer_id": review.reviewer_id,
            "decision_reason": review.decision_reason,
            "merge_status": review.merge_status.value,
            "reconciliation_status": review.reconciliation_status,
            "reconciled_at": review.reconciled_at,
            "reconciliation_error": review.reconciliation_error,
        }
        try:
            with self._engine.begin() as conn:
                existing = conn.execute(
                    text(
                        f"""
                        SELECT review_id
                        FROM {self._queue_table}
                        WHERE status = 'pending'
                          AND ((record_a = :pair_low AND record_b = :pair_high)
                               OR (record_a = :pair_high AND record_b = :pair_low))
                          AND COALESCE(model_version, '') = :model_version_key
                        LIMIT 1
                        """
                    ),
                    params,
                ).first()
                if existing is not None:
                    raise DuplicatePendingReview(
                        "an equivalent review is already pending"
                    )

                conn.execute(
                    text(
                        f"""
                        INSERT INTO {self._queue_table} (
                            review_id, record_a, record_b, target_entity_id,
                            assigned_entity_id, run_id, score, raw_band,
                            recommended_action, reason_codes, reasons, safety_flags,
                            features, model_version, matcher_mode, is_synthetic,
                            status, created_at, updated_at, reviewed_at, reviewer_id,
                            decision_reason, merge_status, reconciliation_status,
                            reconciled_at, reconciliation_error
                        )
                        VALUES (
                            {self._uuid_param_expr("review_id")},
                            :record_a, :record_b, :target_entity_id,
                            :assigned_entity_id, :run_id, :score, :raw_band,
                            :recommended_action,
                            {self._json_param_expr("reason_codes")},
                            {self._json_param_expr("reasons")},
                            {self._json_param_expr("safety_flags")},
                            {self._json_param_expr("features")},
                            :model_version, :matcher_mode, :is_synthetic,
                            :status, :created_at, :updated_at, :reviewed_at, :reviewer_id,
                            :decision_reason, :merge_status, :reconciliation_status,
                            :reconciled_at, :reconciliation_error
                        )
                        """
                    ),
                    params,
                )
        except IntegrityError as exc:
            if _is_unique_violation(exc):
                raise DuplicatePendingReview(
                    "an equivalent review is already pending"
                ) from exc
            raise ReviewRepositoryUnavailable(
                "PostgreSQL review enqueue failed integrity checks."
            ) from exc
        except SQLAlchemyError as exc:
            raise ReviewRepositoryUnavailable(
                "PostgreSQL review persistence error during enqueue."
            ) from exc

        return review.model_copy(deep=True)

    def list_reviews(
        self, status: ReviewStatus | None, limit: int, offset: int
    ) -> tuple[list[ReviewRecord], int]:
        where_clause = "WHERE status = :status" if status is not None else ""
        params: dict[str, Any] = {"limit": int(limit), "offset": int(offset)}
        if status is not None:
            params["status"] = status.value

        try:
            with self._engine.connect() as conn:
                total_row = conn.execute(
                    text(f"SELECT COUNT(*) FROM {self._queue_table} {where_clause}"),
                    params,
                ).one()
                total = int(total_row[0])
                rows = (
                    conn.execute(
                        text(
                            f"""
                            SELECT review_id, record_a, record_b, target_entity_id,
                                   assigned_entity_id, run_id, score, raw_band,
                                   recommended_action, reason_codes, reasons, safety_flags,
                                   features, model_version, matcher_mode, is_synthetic,
                                   status, created_at, reviewed_at, reviewer_id,
                                   decision_reason, merge_status, reconciliation_status,
                                   reconciled_at, reconciliation_error
                            FROM {self._queue_table}
                            {where_clause}
                            ORDER BY created_at ASC, review_id ASC
                            LIMIT :limit OFFSET :offset
                            """
                        ),
                        params,
                    )
                    .mappings()
                    .all()
                )
                return [self._row_to_review(row) for row in rows], total
        except SQLAlchemyError as exc:
            raise ReviewRepositoryUnavailable(
                "PostgreSQL review persistence error during list_reviews."
            ) from exc

    def get(self, review_id: str) -> ReviewRecord:
        try:
            with self._engine.connect() as conn:
                row = (
                    conn.execute(
                        text(
                            f"""
                            SELECT review_id, record_a, record_b, target_entity_id,
                                   assigned_entity_id, run_id, score, raw_band,
                                   recommended_action, reason_codes, reasons, safety_flags,
                                   features, model_version, matcher_mode, is_synthetic,
                                   status, created_at, reviewed_at, reviewer_id,
                                   decision_reason, merge_status, reconciliation_status,
                                   reconciled_at, reconciliation_error
                            FROM {self._queue_table}
                            WHERE review_id = {self._uuid_param_expr("review_id")}
                            """
                        ),
                        {"review_id": review_id},
                    )
                    .mappings()
                    .first()
                )
                if row is None:
                    raise ReviewNotFound("review not found")
                return self._row_to_review(row)
        except ReviewNotFound:
            raise
        except SQLAlchemyError as exc:
            raise ReviewRepositoryUnavailable(
                "PostgreSQL review persistence error during get."
            ) from exc

    def audit_events(self, review_id: str) -> Sequence[ReviewAuditEvent]:
        try:
            with self._engine.connect() as conn:
                exists = conn.execute(
                    text(
                        f"SELECT 1 FROM {self._queue_table} WHERE review_id = {self._uuid_param_expr('review_id')}"
                    ),
                    {"review_id": review_id},
                ).first()
                if exists is None:
                    raise ReviewNotFound("review not found")
                return tuple(self._load_audit_events_conn(conn, review_id))
        except ReviewNotFound:
            raise
        except SQLAlchemyError as exc:
            raise ReviewRepositoryUnavailable(
                "PostgreSQL review persistence error during audit_events."
            ) from exc

    def decide(
        self,
        review_id: str,
        request: ReviewDecisionRequest,
        reviewer_id: str,
    ) -> ReviewRecord:
        """Atomically transition one pending review and append one audit event."""
        lock_suffix = " FOR UPDATE" if self._is_postgres else ""
        try:
            with self._engine.begin() as conn:
                current_row = (
                    conn.execute(
                        text(
                            f"""
                            SELECT review_id, record_a, record_b, target_entity_id,
                                   assigned_entity_id, run_id, score, raw_band,
                                   recommended_action, reason_codes, reasons, safety_flags,
                                   features, model_version, matcher_mode, is_synthetic,
                                   status, created_at, reviewed_at, reviewer_id,
                                   decision_reason, merge_status, reconciliation_status,
                                   reconciled_at, reconciliation_error
                            FROM {self._queue_table}
                            WHERE review_id = {self._uuid_param_expr("review_id")}
                            {lock_suffix}
                            """
                        ),
                        {"review_id": review_id},
                    )
                    .mappings()
                    .first()
                )
                if current_row is None:
                    raise ReviewNotFound("review not found")
                if current_row["status"] != ReviewStatus.PENDING.value:
                    raise ReviewDecisionConflict("review has already been decided")

                now = datetime.now(UTC)
                new_status = (
                    ReviewStatus.APPROVED.value
                    if request.decision == "approve"
                    else ReviewStatus.REJECTED.value
                )
                merge_status = (
                    "link_pending"
                    if new_status == ReviewStatus.APPROVED.value
                    else "not_applicable"
                )
                target_entity_id = (
                    request.target_entity_id
                    if request.target_entity_id is not None
                    else current_row["target_entity_id"]
                )
                reconciliation_status = "pending"
                updated = conn.execute(
                    text(
                        f"""
                        UPDATE {self._queue_table}
                        SET status = :new_status,
                            reviewed_at = :reviewed_at,
                            updated_at = :updated_at,
                            reviewer_id = :reviewer_id,
                            decision_reason = :decision_reason,
                            merge_status = :merge_status,
                            target_entity_id = :target_entity_id,
                            reconciliation_status = :reconciliation_status
                        WHERE review_id = {self._uuid_param_expr("review_id")}
                          AND status = 'pending'
                        """
                    ),
                    {
                        "review_id": review_id,
                        "new_status": new_status,
                        "reviewed_at": now,
                        "updated_at": now,
                        "reviewer_id": reviewer_id,
                        "decision_reason": request.decision_reason,
                        "merge_status": merge_status,
                        "target_entity_id": target_entity_id,
                        "reconciliation_status": reconciliation_status,
                    },
                )
                if updated.rowcount != 1:
                    raise ReviewDecisionConflict("review has already been decided")

                event_id = str(uuid4())
                conn.execute(
                    text(
                        f"""
                        INSERT INTO {self._audit_table} (
                            event_id, review_id, previous_status, new_status,
                            reviewer_id, decision_reason, model_version, created_at
                        )
                        VALUES (
                            {self._uuid_param_expr("event_id")},
                            {self._uuid_param_expr("review_id")},
                            :previous_status, :new_status, :reviewer_id,
                            :decision_reason, :model_version, :created_at
                        )
                        """
                    ),
                    {
                        "event_id": event_id,
                        "review_id": review_id,
                        "previous_status": ReviewStatus.PENDING.value,
                        "new_status": new_status,
                        "reviewer_id": reviewer_id,
                        "decision_reason": request.decision_reason,
                        "model_version": current_row["model_version"],
                        "created_at": now,
                    },
                )

                final_row = (
                    conn.execute(
                        text(
                            f"""
                            SELECT review_id, record_a, record_b, target_entity_id,
                                   assigned_entity_id, run_id, score, raw_band,
                                   recommended_action, reason_codes, reasons, safety_flags,
                                   features, model_version, matcher_mode, is_synthetic,
                                   status, created_at, reviewed_at, reviewer_id,
                                   decision_reason, merge_status, reconciliation_status,
                                   reconciled_at, reconciliation_error
                            FROM {self._queue_table}
                            WHERE review_id = {self._uuid_param_expr("review_id")}
                            """
                        ),
                        {"review_id": review_id},
                    )
                    .mappings()
                    .one()
                )
                audit = self._load_audit_events_conn(conn, review_id)
                return self._row_to_review(final_row, audit_history=audit)
        except (ReviewNotFound, ReviewDecisionConflict):
            raise
        except SQLAlchemyError as exc:
            raise ReviewRepositoryUnavailable(
                "PostgreSQL review persistence error during decide."
            ) from exc

    def update_reconciliation_state(
        self,
        review_id: str,
        *,
        reconciliation_status: str,
        assigned_entity_id: str | None = None,
        reconciled_at: datetime | None = None,
        reconciliation_error: str | None = None,
    ) -> ReviewRecord:
        """Persist reconciliation outcome without overwriting reviewer decision."""
        now = datetime.now(UTC)
        try:
            with self._engine.begin() as conn:
                res = conn.execute(
                    text(
                        f"""
                        UPDATE {self._queue_table}
                        SET reconciliation_status = :reconciliation_status,
                            assigned_entity_id = COALESCE(:assigned_entity_id, assigned_entity_id),
                            reconciled_at = COALESCE(:reconciled_at, reconciled_at),
                            reconciliation_error = :reconciliation_error,
                            updated_at = :updated_at
                        WHERE review_id = {self._uuid_param_expr("review_id")}
                        """
                    ),
                    {
                        "review_id": review_id,
                        "reconciliation_status": reconciliation_status,
                        "assigned_entity_id": assigned_entity_id,
                        "reconciled_at": reconciled_at,
                        "reconciliation_error": reconciliation_error,
                        "updated_at": now,
                    },
                )
                if res.rowcount == 0:
                    raise ReviewNotFound("review not found")
                row = (
                    conn.execute(
                        text(
                            f"""
                            SELECT review_id, record_a, record_b, target_entity_id,
                                   assigned_entity_id, run_id, score, raw_band,
                                   recommended_action, reason_codes, reasons, safety_flags,
                                   features, model_version, matcher_mode, is_synthetic,
                                   status, created_at, reviewed_at, reviewer_id,
                                   decision_reason, merge_status, reconciliation_status,
                                   reconciled_at, reconciliation_error
                            FROM {self._queue_table}
                            WHERE review_id = {self._uuid_param_expr("review_id")}
                            """
                        ),
                        {"review_id": review_id},
                    )
                    .mappings()
                    .one()
                )
                audit = self._load_audit_events_conn(conn, review_id)
                return self._row_to_review(row, audit_history=audit)
        except ReviewNotFound:
            raise
        except SQLAlchemyError as exc:
            raise ReviewRepositoryUnavailable(
                "PostgreSQL review persistence error updating reconciliation state."
            ) from exc

    def list_reconciliation_pending(
        self, *, run_id: str | None = None
    ) -> list[ReviewRecord]:
        """List decided reviews still awaiting or retrying entity reconciliation."""
        extra_filter = " AND run_id = :run_id" if run_id is not None else ""
        params: dict[str, Any] = {}
        if run_id is not None:
            params["run_id"] = run_id
        try:
            with self._engine.connect() as conn:
                rows = (
                    conn.execute(
                        text(
                            f"""
                            SELECT review_id, record_a, record_b, target_entity_id,
                                   assigned_entity_id, run_id, score, raw_band,
                                   recommended_action, reason_codes, reasons, safety_flags,
                                   features, model_version, matcher_mode, is_synthetic,
                                   status, created_at, reviewed_at, reviewer_id,
                                   decision_reason, merge_status, reconciliation_status,
                                   reconciled_at, reconciliation_error
                            FROM {self._queue_table}
                            WHERE status IN ('approved', 'rejected')
                              AND reconciliation_status IN ('not_started', 'pending', 'failed')
                              {extra_filter}
                            ORDER BY reviewed_at ASC, created_at ASC, review_id ASC
                            """
                        ),
                        params,
                    )
                    .mappings()
                    .all()
                )
                return [self._row_to_review(row) for row in rows]
        except SQLAlchemyError as exc:
            raise ReviewRepositoryUnavailable(
                "PostgreSQL review persistence error listing pending reconciliations."
            ) from exc
