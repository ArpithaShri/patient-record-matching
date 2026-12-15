"""Tests for Task 2: EntityIndex PostgreSQL persistence & restoration round-trip."""

from __future__ import annotations

import re
import sqlite3
from contextlib import contextmanager
from types import TracebackType
from typing import Any, Self

import pytest

from api.config import Settings
from db.connection import ENV_PATH, connect_admin, connect_matcher, get_db_config
from entity_index import EntityIndex, PostgresRestorationError
from incremental_linker import IncrementalLinker, LinkDecision
from tests.test_incremental_linker import (
    _seed_entity_map,
    _seed_records,
    _synthetic_trained_artifact,
)


class _PostgresCompatCursor:
    """SQLite-backed DBAPI cursor emulating the matching/raw PostgreSQL tables for unit tests."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._cur = conn.cursor()

    def _translate_sql(self, query: str) -> str:
        sql_text = (
            query.replace("matching.predicted_entities", "matching_predicted_entities")
            .replace(
                "matching.record_entity_assignments",
                "matching_record_entity_assignments",
            )
            .replace("raw.source_records", "raw_source_records")
            .replace("%s", "?")
            .replace("NOW()", "CURRENT_TIMESTAMP")
        )
        sql_text = re.sub(
            r"ON CONFLICT\s*\([^)]*\)\s*DO NOTHING",
            "ON CONFLICT DO NOTHING",
            sql_text,
            flags=re.IGNORECASE,
        )
        return sql_text

    def execute(self, query: str, params: tuple[Any, ...] = ()) -> None:
        translated = self._translate_sql(query)
        # Support UPSERT syntax on SQLite (>= 3.24)
        self._cur.execute(translated, params)

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self._cur.fetchall()

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._cur.fetchone()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._cur.close()


class _PostgresCompatConnection:
    """Context-manager DBAPI connection wrapping in-memory SQLite tables."""

    def __init__(self) -> None:
        self.raw_conn = sqlite3.connect(":memory:")
        self.raw_conn.execute("PRAGMA foreign_keys = ON;")
        self.raw_conn.executescript(
            """
            CREATE TABLE raw_source_records (
                source_record_id TEXT PRIMARY KEY,
                source_system TEXT,
                patient_name TEXT NOT NULL,
                date_of_birth_raw TEXT,
                gender_raw TEXT,
                phone_number_raw TEXT,
                address_raw TEXT,
                insurance_member_number_raw TEXT,
                record_date_raw TEXT,
                email_address TEXT
            );
            CREATE TABLE matching_predicted_entities (
                run_id TEXT NOT NULL,
                predicted_entity_id TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (run_id, predicted_entity_id)
            );
            CREATE TABLE matching_record_entity_assignments (
                run_id TEXT NOT NULL,
                source_record_id TEXT NOT NULL,
                predicted_entity_id TEXT NOT NULL,
                confidence_score REAL,
                assigned_at TEXT DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (run_id, source_record_id),
                FOREIGN KEY (run_id, predicted_entity_id)
                    REFERENCES matching_predicted_entities (run_id, predicted_entity_id)
            );
            """
        )

    def seed_raw_records(self, records: list[dict[str, Any]]) -> None:
        with self.raw_conn:
            for r in records:
                self.raw_conn.execute(
                    """
                    INSERT INTO raw_source_records (
                        source_record_id, source_system, patient_name,
                        date_of_birth_raw, gender_raw, phone_number_raw,
                        address_raw, insurance_member_number_raw,
                        record_date_raw, email_address
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        r["source_record_id"],
                        r.get("source_system"),
                        r["patient_name"],
                        r.get("date_of_birth"),
                        r.get("gender"),
                        r.get("phone_number"),
                        r.get("address"),
                        r.get("insurance_member_number"),
                        r.get("record_date"),
                        r.get("email_address"),
                    ),
                )

    @contextmanager
    def cursor(self):
        cur = _PostgresCompatCursor(self.raw_conn)
        try:
            yield cur
        finally:
            cur._cur.close()

    def __enter__(self) -> Self:
        self.raw_conn.execute("BEGIN")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if exc_type is None:
            self.raw_conn.commit()
        else:
            self.raw_conn.rollback()

    def close(self) -> None:
        self.raw_conn.close()


class TestPostgresRoundTripUnit:
    def test_persist_restore_roundtrip_and_incremental_linking(self) -> None:
        seed_recs = _seed_records()
        new_rec = {
            "source_record_id": "DB_INC_1",
            "patient_name": "Elena Rostova",
            "date_of_birth": "1998-07-21",
            "gender": "F",
            "phone_number": "312-901-4455",
            "address": "700 Lake Shore Dr",
            "insurance_member_number": "BCBS-881234",
            "source_system": "Hospital A",
            "record_date": "2025-01-01",
        }
        db = _PostgresCompatConnection()
        db.seed_raw_records(seed_recs + [new_rec])

        original = EntityIndex.from_records(seed_recs, entity_map=_seed_entity_map())
        allocated_eid = original.allocate_new_entity_id()
        original.add_record(new_rec, allocated_eid, confidence_score=0.985)

        written = original.persist_to_postgres("run_unit_01", connection=db)
        assert written == {"entities_written": 6, "assignments_written": 6}

        restored = EntityIndex.from_postgres("run_unit_01", connection=db)
        assert restored.record_count == original.record_count
        assert restored.entity_count == original.entity_count
        assert restored.assignments == original.assignments
        assert restored.allocate_new_entity_id() == "ENT_000002"

        # Blocking indexes rebuilt identically: retrieval matches before vs after restore.
        probe = {
            "source_record_id": "Q_PROBE",
            "patient_name": "Rostova, Elena",
            "date_of_birth": "1998-07-21",
            "phone_number": "312-901-4455",
        }
        orig_cands = original.retrieve_candidates(probe)
        rest_cands = restored.retrieve_candidates(probe)
        assert [(c.record_id, c.entity_id, c.strategies) for c in rest_cands] == [
            (c.record_id, c.entity_id, c.strategies) for c in orig_cands
        ]

        # Restored index supports incremental linking reusing existing entities.
        linker = IncrementalLinker(
            index=restored,
            artifact=_synthetic_trained_artifact(),
            settings=Settings(review_threshold=0.60, auto_match_threshold=0.90),
        )
        batch_res = linker.process_batch(
            [
                {
                    "source_record_id": "POST_RESTORE_JOHN",
                    "patient_name": "John Smith",
                    "date_of_birth": "1990-05-12",
                    "gender": "M",
                    "phone_number": "555-111-2222",
                    "address": "10 Main St",
                    "insurance_member_number": "MEM100001",
                }
            ],
            batch_id="post_restore_batch",
        )
        assert batch_res.results[0].decision is LinkDecision.AUTO_LINK
        assert batch_res.results[0].assigned_entity_id == "MP_JOHN"

    def test_from_postgres_error_handling_unknown_empty_incomplete_duplicate_and_rollback(
        self,
    ) -> None:
        db = _PostgresCompatConnection()

        # 1. Unknown run_id
        with pytest.raises(PostgresRestorationError, match="Unknown or missing run_id"):
            EntityIndex.from_postgres("unknown_run", connection=db)

        # 2. Empty entity-index run (entities exist, zero assignments)
        with db.raw_conn:
            db.raw_conn.execute(
                "INSERT INTO matching_predicted_entities (run_id, predicted_entity_id) VALUES (?, ?)",
                ("empty_run", "ENT_000001"),
            )
        with pytest.raises(PostgresRestorationError, match="empty entity index"):
            EntityIndex.from_postgres("empty_run", connection=db)
        empty_ok = EntityIndex.from_postgres(
            "empty_run", connection=db, allow_empty=True
        )
        assert empty_ok.record_count == 0
        assert empty_ok.allocate_new_entity_id() == "ENT_000002"

        # 3. Incomplete database record (assignment references missing raw.source_records row)
        with db.raw_conn:
            db.raw_conn.execute(
                "INSERT INTO matching_predicted_entities (run_id, predicted_entity_id) VALUES (?, ?)",
                ("orphan_run", "ENT_ORPHAN"),
            )
            db.raw_conn.execute(
                """
                INSERT INTO matching_record_entity_assignments
                    (run_id, source_record_id, predicted_entity_id, confidence_score)
                VALUES (?, ?, ?, ?)
                """,
                ("orphan_run", "MISSING_RAW_REC", "ENT_ORPHAN", 0.99),
            )
        with pytest.raises(PostgresRestorationError, match="missing from raw.source_records"):
            EntityIndex.from_postgres("orphan_run", connection=db)

        # 4. Inconsistent entity reference & duplicate assignment checks
        class _FakeCursor:
            def __init__(self, rows_seq: list[list[tuple[Any, ...]]]) -> None:
                self._seq = iter(rows_seq)
                self._current: list[tuple[Any, ...]] = []

            def execute(self, _sql: str, _params: Any = ()) -> None:
                self._current = next(self._seq)

            def fetchall(self) -> list[tuple[Any, ...]]:
                return self._current

            def __enter__(self) -> Self:
                return self

            def __exit__(self, *args: object) -> None:
                pass

        class _FakeConn:
            def __init__(self, rows_seq: list[list[tuple[Any, ...]]]) -> None:
                self._rows_seq = rows_seq

            def cursor(self) -> _FakeCursor:
                return _FakeCursor(self._rows_seq)

        row_template = (
            "REC_DUP",
            "ENT_1",
            0.95,
            None,
            "Hospital A",
            "John Smith",
            "1990-05-12",
            "M",
            "555-111-2222",
            "10 Main St",
            "MEM100001",
            "2024-01-01",
            None,
        )
        # Invalid entity reference
        bad_ent_row = (
            row_template[0],
            "NONEXISTENT_ENT",
            *row_template[2:],
        )
        with pytest.raises(PostgresRestorationError, match="missing predicted_entity_id"):
            EntityIndex.from_postgres(
                "bad_ref_run",
                connection=_FakeConn([[("ENT_1",)], [bad_ent_row]]),
            )

        # Duplicate assignment
        with pytest.raises(PostgresRestorationError, match="Duplicate assignment"):
            EntityIndex.from_postgres(
                "dup_run",
                connection=_FakeConn([[("ENT_1",)], [row_template, row_template]]),
            )

        # 5. Rollback on DB persistence failure leaves database unmodified
        db_rb = _PostgresCompatConnection()
        db_rb.seed_raw_records([_seed_records()[0]])
        bad_idx = EntityIndex.from_records(
            [_seed_records()[0]], entity_map={"SEED_JOHN": "MP_JOHN"}
        )

        # Force an invalid confidence check failure via duplicate transaction fault
        class _FailingWriteConn(_PostgresCompatConnection):
            def __init__(self) -> None:
                super().__init__()
                self.calls = 0

            @contextmanager
            def cursor(self):
                inner = super()
                with inner.cursor() as cur:
                    orig_exec = cur.execute

                    def wrapped(q: str, p: Any = ()) -> None:
                        self.calls += 1
                        if "matching_record_entity_assignments" in cur._translate_sql(q):
                            raise RuntimeError("Simulated mid-transaction DB failure")
                        orig_exec(q, p)

                    cur.execute = wrapped  # type: ignore[method-assign]
                    yield cur

        failing_db = _FailingWriteConn()
        with pytest.raises(RuntimeError, match="Simulated mid-transaction DB failure"):
            bad_idx.persist_to_postgres("rb_run", connection=failing_db)
        rows_after = failing_db.raw_conn.execute(
            "SELECT COUNT(*) FROM matching_predicted_entities WHERE run_id = 'rb_run'"
        ).fetchone()
        assert rows_after == (0,)


def test_live_postgres_entity_index_persist_and_restore_roundtrip() -> None:
    """Verify real PostgreSQL persistence & restoration when local .env is configured."""
    if not ENV_PATH.exists():
        pytest.skip(".env not configured; skipping live PostgreSQL EntityIndex roundtrip test.")

    cfg = get_db_config()
    run_id = "pytest_entity_index_roundtrip"
    admin_conn = connect_admin(cfg)
    matcher_conn = connect_matcher(cfg)
    try:
        with admin_conn.cursor() as cur:
            cur.execute(
                """
                SELECT source_record_id, source_system, patient_name,
                       date_of_birth_raw, gender_raw, phone_number_raw,
                       address_raw, insurance_member_number_raw, record_date_raw
                FROM raw.source_records
                LIMIT 2
                """
            )
            rows = cur.fetchall()
        assert len(rows) == 2

        recs = [
            {
                "source_record_id": r[0],
                "source_system": r[1],
                "patient_name": r[2],
                "date_of_birth": r[3],
                "gender": r[4],
                "phone_number": r[5],
                "address": r[6],
                "insurance_member_number": r[7],
                "record_date": r[8],
            }
            for r in rows
        ]
        index = EntityIndex.from_records(
            recs, entity_map={recs[0]["source_record_id"]: "ENT_PG_001", recs[1]["source_record_id"]: "ENT_PG_002"}
        )
        index.persist_to_postgres(run_id, cfg=cfg)
        restored = EntityIndex.from_postgres(run_id, cfg=cfg)
        assert restored.assignments == index.assignments
    finally:
        with matcher_conn, matcher_conn.cursor() as cur:
            cur.execute(
                "DELETE FROM matching.record_entity_assignments WHERE run_id = %s",
                (run_id,),
            )
            cur.execute(
                "DELETE FROM matching.predicted_entities WHERE run_id = %s",
                (run_id,),
            )
        matcher_conn.close()
        admin_conn.close()
