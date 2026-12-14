"""PostgreSQL database layer tests:
  1. Full post-load integrity, counts, constraints, and live RBAC isolation.
  2. Safe idempotency on reruns with existing-row consistency verification.
  3. Active rejection of inconsistent rerun data (inside rolled-back transaction).
"""

from __future__ import annotations

import pytest

from db.connection import ENV_PATH, connect_admin, get_db_config
from db.load_data import _stage_verify_and_merge, load_all
from db.validate_db import validate_database


def _require_live_db():
    if not ENV_PATH.exists():
        pytest.skip(".env not configured; skipping live PostgreSQL tests.")
    return get_db_config()


def test_database_integrity_and_rbac() -> None:
    cfg = _require_live_db()
    report = validate_database(cfg)
    assert report["total_source_records"] == 230_000
    assert report["entity_leakage"] == 0
    assert report["cluster_leakage"] == 0
    assert report["reversed_pair_rejection_verified"] is True
    assert report["rbac"]["matcher_eval_targets_denied"] == 6
    assert report["rbac"]["evaluator_read_only_verified"] is True


def test_idempotent_rerun_verifies_existing_rows() -> None:
    """Re-running load_all with verify_existing=True inserts 0 duplicates and passes."""
    cfg = _require_live_db()
    res = load_all(stage="all", cfg=cfg, verify_existing=True)
    assert res["baseline"]["source_records"] == (200_000, 0, 200_000)
    assert res["source_e"]["source_records"] == (20_000, 0, 20_000)
    assert res["late_batch"]["source_records"] == (10_000, 0, 10_000)


def test_inconsistent_rerun_data_raises_and_rolls_back() -> None:
    """If incoming staged data disagrees with an existing row on conflict, loader must fail."""
    cfg = _require_live_db()
    conn = connect_admin(cfg)
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT source_record_id, split_name FROM matching.split_records LIMIT 1;"
            )
            rid, current_split = cur.fetchone()
            wrong_split = "dev" if current_split != "dev" else "train"

            with pytest.raises(ValueError, match="Consistency check FAILED"):
                _stage_verify_and_merge(
                    cur,
                    schema="matching",
                    table="split_records",
                    stage_name="stg_conflict_test",
                    columns=["source_record_id", "split_name"],
                    key_columns=["source_record_id"],
                    compare_columns=["split_name"],
                    rows=[(rid, wrong_split)],
                    verify_existing=True,
                )
        conn.rollback()
    finally:
        conn.close()
