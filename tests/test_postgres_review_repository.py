"""Tests for PostgresReviewRepository, SQL schema parity, and dependency selection."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError

from api.config import Settings
from api.dependencies import (
    clear_runtime_caches,
    get_review_repository_dependency,
    get_settings_dependency,
)
from api.main import app
from api.repositories.postgres_review_repository import PostgresReviewRepository
from api.repositories.review_repository import (
    DuplicatePendingReview,
    ReviewDecisionConflict,
    ReviewNotFound,
    ReviewRepositoryUnavailable,
)
from api.schemas import ReviewDecisionRequest, ReviewStatus
from api.services.review_service import ReviewService
from tests.test_review_service import review_candidate


def _create_sqlite_review_engine(db_path: Path):
    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE review_queue (
                    review_id             TEXT PRIMARY KEY,
                    record_a              TEXT NOT NULL,
                    record_b              TEXT NOT NULL,
                    target_entity_id      TEXT,
                    assigned_entity_id    TEXT,
                    run_id                TEXT,
                    score                 REAL NOT NULL CHECK (score >= 0.0 AND score <= 1.0),
                    raw_band              TEXT NOT NULL,
                    recommended_action    TEXT NOT NULL,
                    reason_codes          TEXT NOT NULL,
                    reasons               TEXT NOT NULL,
                    safety_flags          TEXT NOT NULL,
                    features              TEXT NOT NULL,
                    model_version         TEXT,
                    matcher_mode          TEXT NOT NULL,
                    is_synthetic          INTEGER NOT NULL DEFAULT 0,
                    status                TEXT NOT NULL DEFAULT 'pending',
                    created_at            TEXT NOT NULL,
                    updated_at            TEXT NOT NULL,
                    reviewed_at           TEXT,
                    reviewer_id           TEXT,
                    decision_reason       TEXT,
                    merge_status          TEXT NOT NULL DEFAULT 'not_started',
                    reconciliation_status TEXT NOT NULL DEFAULT 'not_started',
                    reconciled_at         TEXT,
                    reconciliation_error  TEXT
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE review_decision_audit (
                    event_id        TEXT PRIMARY KEY,
                    review_id       TEXT NOT NULL REFERENCES review_queue (review_id) ON DELETE CASCADE,
                    previous_status TEXT NOT NULL,
                    new_status      TEXT NOT NULL,
                    reviewer_id     TEXT NOT NULL,
                    decision_reason TEXT NOT NULL,
                    model_version   TEXT,
                    created_at      TEXT NOT NULL
                )
                """
            )
        )
    return engine


def test_sqlite_crud_filtering_decisions_reconciliation_and_restart(tmp_path: Path) -> None:
    db_file = tmp_path / "reviews.db"
    engine1 = _create_sqlite_review_engine(db_file)
    repo1 = PostgresReviewRepository(engine=engine1, schema=None)
    service1 = ReviewService(repo1)

    r1 = service1.enqueue(
        review_candidate(target_entity_id="ENT_000001", run_id="run_test_1")
    )
    r2 = service1.enqueue(
        review_candidate(
            record_a="SYN_REC_003",
            record_b="SYN_REC_004",
            model_version="model-v2",
            run_id="run_test_1",
        )
    )

    with pytest.raises(DuplicatePendingReview):
        service1.enqueue(
            review_candidate(record_a="SYN_REC_002", record_b="SYN_REC_001")
        )

    approved = service1.decide(
        r1.review_id,
        {"decision": "approve", "decision_reason": "Verified across facilities."},
        reviewer_id="clinician-1",
    )
    assert approved.status is ReviewStatus.APPROVED
    assert approved.merge_status.value == "link_pending"
    assert approved.reconciliation_status == "pending"
    assert approved.target_entity_id == "ENT_000001"
    assert len(approved.audit_history) == 1

    with pytest.raises(ReviewDecisionConflict):
        service1.decide(
            r1.review_id,
            {"decision": "reject", "decision_reason": "Late reversal."},
            reviewer_id="clinician-2",
        )

    updated = service1.update_reconciliation_state(
        r1.review_id,
        reconciliation_status="completed",
        assigned_entity_id="ENT_000001",
        reconciled_at=datetime.now(UTC),
        reconciliation_error=None,
    )
    assert updated.reconciliation_status == "completed"
    assert updated.assigned_entity_id == "ENT_000001"

    # Simulate process restart with a fresh engine and repository instance.
    engine2 = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False},
    )
    repo2 = PostgresReviewRepository(engine=engine2, schema=None)
    service2 = ReviewService(repo2)

    pending = service2.list_reviews(status=ReviewStatus.PENDING, limit=10, offset=0)
    assert pending.repository_mode == "postgres"
    assert pending.total == 1
    assert pending.items[0].review_id == r2.review_id

    fetched = service2.get_review(r1.review_id)
    assert fetched.status is ReviewStatus.APPROVED
    assert fetched.reconciliation_status == "completed"
    assert len(fetched.audit_history) == 1

    with pytest.raises(ReviewNotFound):
        repo2.get("00000000-0000-0000-0000-000000000000")
    with pytest.raises(ReviewNotFound):
        repo2.audit_events("00000000-0000-0000-0000-000000000000")


def test_concurrent_decisions_only_commit_once_and_list_reconciliation_pending(
    tmp_path: Path,
) -> None:
    engine = _create_sqlite_review_engine(tmp_path / "concurrent.db")
    repo = PostgresReviewRepository(engine=engine, schema=None)
    service = ReviewService(repo)
    review = service.enqueue(review_candidate(run_id="run_conc"))

    def submit(decision: str) -> str:
        req = ReviewDecisionRequest(
            decision=decision,
            decision_reason=f"Concurrent {decision}.",
        )
        try:
            repo.decide(review.review_id, req, f"reviewer-{decision}")
            return "success"
        except (ReviewDecisionConflict, ReviewRepositoryUnavailable):
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(submit, ("approve", "reject")))

    assert outcomes.count("success") == 1
    assert len(repo.audit_events(review.review_id)) == 1
    awaiting = repo.list_reconciliation_pending(run_id="run_conc")
    assert [item.review_id for item in awaiting] == [review.review_id]


def test_postgres_dialect_uses_for_update_jsonb_and_maps_unique_violation() -> None:
    mock_conn = MagicMock()
    mock_conn.execute.return_value.first.return_value = None
    pg_orig = type("FakePgError", (Exception,), {"pgcode": "23505"})()
    integrity_err = IntegrityError("INSERT", {}, pg_orig)
    mock_conn.execute.side_effect = [MagicMock(first=MagicMock(return_value=None)), integrity_err]

    mock_engine = MagicMock()
    mock_engine.dialect.name = "postgresql"
    mock_engine.begin.return_value.__enter__.return_value = mock_conn
    mock_engine.begin.return_value.__exit__.return_value = False

    repo = PostgresReviewRepository(engine=mock_engine, schema="review", verify_on_init=False)
    # Build ReviewRecord via service validation helper
    from api.repositories.review_repository import InMemoryReviewRepository

    record = ReviewService(InMemoryReviewRepository()).enqueue(review_candidate())
    with pytest.raises(DuplicatePendingReview):
        repo.enqueue(record)

    insert_sql = str(mock_conn.execute.call_args_list[1].args[0])
    assert "CAST(:features AS jsonb)" in insert_sql
    assert "review.review_queue" in insert_sql


def test_missing_or_unreachable_postgres_raises_and_inmemory_alias_normalizes() -> None:
    assert Settings(review_repository_mode="inmemory").review_repository_mode == "memory"

    with pytest.raises(ReviewRepositoryUnavailable):
        PostgresReviewRepository(database_url=None)

    clear_runtime_caches()
    app.dependency_overrides[get_settings_dependency] = lambda: Settings(
        review_repository_mode="postgres",
        database_url="postgresql+psycopg://bad:bad@127.0.0.1:1/nonexistent",
        review_api_key="test-key",
        reviewer_id="tester",
    )
    try:
        with TestClient(app) as client:
            resp = client.get("/review-queue", headers={"X-Review-API-Key": "test-key"})
            assert resp.status_code == 503
            assert resp.json()["detail"].startswith("PostgreSQL review persistence")
    finally:
        app.dependency_overrides.clear()
        clear_runtime_caches()


def test_dependency_selects_postgres_repo_when_reachable(monkeypatch, tmp_path: Path) -> None:
    engine = _create_sqlite_review_engine(tmp_path / "dep.db")
    fake_repo = PostgresReviewRepository(engine=engine, schema=None)

    monkeypatch.setattr(
        "api.dependencies.PostgresReviewRepository",
        lambda database_url: fake_repo,
    )
    clear_runtime_caches()
    settings = Settings(
        review_repository_mode="postgres",
        database_url="postgresql+psycopg://user:pass@127.0.0.1:5432/patient_matching",
    )
    resolved = get_review_repository_dependency(settings)
    assert resolved is fake_repo
    clear_runtime_caches()


def test_live_postgres_review_repository_if_configured() -> None:
    """Optional live PostgreSQL CRUD & audit test; skipped cleanly when PG is unavailable."""
    from db.connection import ENV_PATH, connect_admin, get_db_config

    if not ENV_PATH.exists():
        pytest.skip(".env not present; skipping live PostgreSQL review repository test.")
    cfg = get_db_config()
    try:
        conn = connect_admin(cfg)
    except OSError as exc:  # pragma: no cover
        pytest.skip(f"Live PostgreSQL unavailable: {exc}")
    except RuntimeError as exc:  # pragma: no cover
        pytest.skip(f"Live PostgreSQL unavailable: {exc}")
    conn.close()

    repo = PostgresReviewRepository(database_url=cfg.matcher_sqlalchemy_url())
    service = ReviewService(repo)
    created = service.enqueue(
        review_candidate(
            record_a="SYN_LIVE_PG_001",
            record_b="SYN_LIVE_PG_002",
            model_version=f"live-test-{datetime.now(UTC).timestamp()}",
        )
    )
    try:
        decided = service.decide(
            created.review_id,
            {"decision": "approve", "decision_reason": "Live PG verification."},
            reviewer_id="live-tester",
        )
        assert decided.status is ReviewStatus.APPROVED
        assert len(repo.audit_events(created.review_id)) == 1
        reloaded = PostgresReviewRepository(database_url=cfg.matcher_sqlalchemy_url())
        fetched = reloaded.get(created.review_id)
        assert fetched.status is ReviewStatus.APPROVED
        assert fetched.merge_status.value == "link_pending"
    finally:
        cleanup_conn = connect_admin(cfg)
        try:
            with cleanup_conn, cleanup_conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM review.review_queue WHERE review_id = %s::uuid",
                    (created.review_id,),
                )
        finally:
            cleanup_conn.close()
