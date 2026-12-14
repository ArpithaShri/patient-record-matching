"""Post-load PostgreSQL validation suite verifying record counts, uniqueness,
relationships, split isolation, canonical dev_pairs constraints, incremental
chronology, and live RBAC role isolation.

Usage:
    python -m db.validate_db
"""

from __future__ import annotations

import json
from typing import Any

import psycopg2
from psycopg2 import errors

from db.connection import (
    DBConfig,
    connect_admin,
    connect_evaluator,
    connect_matcher,
    get_db_config,
)

FORBIDDEN_PIPELINE_COLUMNS = {
    "master_patient_id",
    "cluster_id",
    "household_id",
    "twin_pair_id",
    "lookalike_pair_id",
    "noise_tier",
    "is_sealed",
}


def _verify_role_attributes_and_memberships(
    cur: psycopg2.extensions.cursor,
    role_name: str,
    admin_role: str,
) -> None:
    cur.execute(
        """
        SELECT rolsuper, rolcreatedb, rolcreaterole, rolinherit, rolreplication, rolbypassrls
        FROM pg_roles
        WHERE rolname = %s;
        """,
        (role_name,),
    )
    row = cur.fetchone()
    if row is None:
        raise AssertionError(f"Expected PostgreSQL role '{role_name}' does not exist.")
    rolsuper, rolcreatedb, rolcreaterole, rolinherit, rolreplication, rolbypassrls = row
    if any((rolsuper, rolcreatedb, rolcreaterole, rolinherit, rolreplication, rolbypassrls)):
        raise AssertionError(
            f"Role '{role_name}' violates strict least-privilege attributes: "
            f"super={rolsuper}, createdb={rolcreatedb}, createrole={rolcreaterole}, "
            f"inherit={rolinherit}, replication={rolreplication}, bypassrls={rolbypassrls}"
        )

    # Confirm zero group/parent role memberships (cannot inherit admin or eval privileges)
    cur.execute(
        """
        SELECT r_parent.rolname
        FROM pg_auth_members m
        JOIN pg_roles r_member ON r_member.oid = m.member
        JOIN pg_roles r_parent ON r_parent.oid = m.roleid
        WHERE r_member.rolname = %s;
        """,
        (role_name,),
    )
    parents = [r[0] for r in cur.fetchall()]
    if parents:
        raise AssertionError(
            f"Role '{role_name}' has unexpected parent role membership(s): {parents} "
            f"(must not inherit from '{admin_role}' or any role)."
        )


def _verify_live_rbac(cfg: DBConfig, expected_gt_count: int, expected_sealed_count: int) -> dict[str, Any]:
    """Open live connections as matcher & evaluator roles to prove RBAC enforcement."""
    # 1. Matcher role tests
    denied_targets = [
        "eval.master_patients",
        "eval.ground_truth_mappings",
        "eval.dev_pairs",
        "eval.v_train_ground_truth",
        "eval.v_dev_ground_truth",
        "eval.v_sealed_test_ground_truth",
    ]
    conn_m = connect_matcher(cfg)
    try:
        with conn_m.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM raw.source_records;")
            matcher_raw_count = int(cur.fetchone()[0])
            assert matcher_raw_count == 230_000, f"Matcher saw {matcher_raw_count} raw records != 230,000"

            cur.execute("SELECT COUNT(*) FROM matching.split_records;")
            matcher_split_count = int(cur.fetchone()[0])
            assert matcher_split_count == 200_000, f"Matcher saw {matcher_split_count} split records != 200,000"

            for target in denied_targets:
                try:
                    cur.execute(f"SELECT 1 FROM {target} LIMIT 1;")
                    raise AssertionError(
                        f"RBAC BREACH: MATCHING_DB_USER '{cfg.matching_user}' could SELECT from {target}!"
                    )
                except errors.InsufficientPrivilege:
                    conn_m.rollback()
    finally:
        conn_m.close()

    # 2. Evaluator role tests (read-only access to eval, raw, matching)
    conn_e = connect_evaluator(cfg)
    try:
        with conn_e.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM eval.ground_truth_mappings;")
            eval_gt_count = int(cur.fetchone()[0])
            assert eval_gt_count == expected_gt_count, (
                f"Evaluator saw {eval_gt_count} GT rows != expected {expected_gt_count}"
            )

            cur.execute("SELECT COUNT(*) FROM eval.v_sealed_test_ground_truth;")
            eval_sealed_count = int(cur.fetchone()[0])
            assert eval_sealed_count == expected_sealed_count, (
                f"Evaluator saw {eval_sealed_count} sealed rows != expected {expected_sealed_count}"
            )

            # Confirm evaluator cannot mutate eval tables
            try:
                cur.execute("DELETE FROM eval.dev_pairs WHERE pair_id = -1;")
                raise AssertionError(
                    f"RBAC BREACH: EVAL_DB_USER '{cfg.eval_user}' was allowed to DELETE from eval.dev_pairs!"
                )
            except errors.InsufficientPrivilege:
                conn_e.rollback()
    finally:
        conn_e.close()

    return {
        "matcher_role": cfg.matching_user,
        "matcher_eval_targets_denied": len(denied_targets),
        "evaluator_role": cfg.eval_user,
        "evaluator_read_only_verified": True,
    }


def validate_database(cfg: DBConfig | None = None) -> dict[str, Any]:
    """Run all structural, count, relationship, split, constraint, and RBAC checks."""
    c = cfg or get_db_config()
    conn = connect_admin(c)
    try:
        with conn.cursor() as cur:
            # 1. Exact record counts
            cur.execute("SELECT COUNT(*) FROM raw.source_records;")
            total_records = int(cur.fetchone()[0])
            assert total_records == 230_000, f"raw.source_records={total_records}, expected 230,000"

            cur.execute(
                """
                SELECT source_code, COUNT(*)
                FROM raw.source_records
                WHERE batch_id = 'baseline_4source'
                GROUP BY source_code
                ORDER BY source_code;
                """
            )
            base_by_source = {k: int(v) for k, v in cur.fetchall()}
            assert base_by_source == {
                "source_a": 50_000,
                "source_b": 50_000,
                "source_c": 50_000,
                "source_d": 50_000,
            }, f"Unexpected baseline per-source counts: {base_by_source}"

            cur.execute("SELECT COUNT(*) FROM raw.v_source_e_records;")
            source_e_count = int(cur.fetchone()[0])
            assert source_e_count == 20_000, f"source_e={source_e_count}, expected 20,000"

            cur.execute("SELECT COUNT(*) FROM raw.v_late_batch_records;")
            late_batch_count = int(cur.fetchone()[0])
            assert late_batch_count == 10_000, f"late_batch={late_batch_count}, expected 10,000"

            # 2. Detect full vs team (unsealed) mode from sealed test ground truth presence
            cur.execute("SELECT COUNT(*) FROM eval.v_sealed_test_ground_truth;")
            sealed_count = int(cur.fetchone()[0])
            db_mode = "full" if sealed_count > 0 else "team_unsealed"

            cur.execute("SELECT origin_batch, COUNT(*) FROM eval.master_patients GROUP BY origin_batch;")
            master_by_origin = {k: int(v) for k, v in cur.fetchall()}

            cur.execute("SELECT COUNT(*) FROM eval.ground_truth_mappings;")
            gt_count = int(cur.fetchone()[0])

            overlap_dist: dict[int, int] = {}
            if db_mode == "full":
                assert sealed_count == 40_011, f"Sealed test count={sealed_count}, expected 40,011"
                assert master_by_origin == {"baseline": 131_750, "extension": 8_500}, (
                    f"Unexpected master_patients counts in full mode: {master_by_origin}"
                )
                assert gt_count == 230_000, f"ground_truth_mappings={gt_count}, expected 230,000"

                # Exact baseline overlap counts
                cur.execute(
                    """
                    SELECT app_count, COUNT(*)
                    FROM (
                        SELECT master_patient_id, COUNT(*) AS app_count
                        FROM eval.ground_truth_mappings
                        WHERE batch_id = 'baseline_4source'
                        GROUP BY master_patient_id
                    ) sub
                    GROUP BY app_count
                    ORDER BY app_count;
                    """
                )
                overlap_dist = {int(k): int(v) for k, v in cur.fetchall()}
                assert overlap_dist == {1: 96_750, 2: 10_500, 3: 15_750, 4: 8_750}, (
                    f"Unexpected baseline overlap distribution: {overlap_dist}"
                )
            else:
                # Team / Unsealed Mode: ZERO sealed test labels AND ZERO extension GT in eval tables
                assert sealed_count == 0, f"Team mode must have 0 sealed test rows, found {sealed_count}"
                assert master_by_origin == {"unsealed_stub": 105_404}, (
                    f"Team mode must contain ONLY non-sealed train+dev unsealed_stub IDs (105,404), got {master_by_origin}"
                )
                # 139,978 train + 20,011 dev = 159,989 (zero sealed test, zero extension GT)
                assert gt_count == 159_989, (
                    f"Team mode ground_truth_mappings={gt_count}, expected 159,989 (train + dev only)"
                )
                cur.execute(
                    """
                    SELECT COUNT(*)
                    FROM eval.ground_truth_mappings
                    WHERE batch_id <> 'baseline_4source' OR split_name = 'test' OR is_sealed = TRUE;
                    """
                )
                leaked_gt = int(cur.fetchone()[0])
                assert leaked_gt == 0, (
                    f"SEALED/EXT LEAKAGE: found {leaked_gt} sealed or extension GT rows in Team Mode!"
                )
                cur.execute(
                    """
                    SELECT COUNT(*)
                    FROM eval.ground_truth_mappings g
                    JOIN matching.split_records s ON s.source_record_id = g.source_record_id
                    WHERE s.split_name = 'test';
                    """
                )
                test_gt_leaked = int(cur.fetchone()[0])
                assert test_gt_leaked == 0, (
                    f"SEALED LEAKAGE: found {test_gt_leaked} test records in eval.ground_truth_mappings!"
                )

            # 4. Baseline-only split scope, zero entity & cluster leakage
            cur.execute("SELECT split_name, COUNT(*) FROM matching.split_records GROUP BY split_name;")
            split_counts = {k: int(v) for k, v in cur.fetchall()}
            assert split_counts == {"train": 139_978, "dev": 20_011, "test": 40_011}, (
                f"Unexpected matching.split_records counts: {split_counts}"
            )

            # Ensure ZERO extension records leaked into matching.split_records
            cur.execute(
                """
                SELECT COUNT(*)
                FROM matching.split_records s
                JOIN raw.source_records r ON r.source_record_id = s.source_record_id
                WHERE r.batch_id <> 'baseline_4source';
                """
            )
            ext_in_splits = int(cur.fetchone()[0])
            assert ext_in_splits == 0, f"Found {ext_in_splits} extension records inside baseline split_records!"

            # Zero entity leakage across splits
            cur.execute(
                """
                SELECT COUNT(*)
                FROM (
                    SELECT master_patient_id
                    FROM eval.ground_truth_mappings
                    WHERE split_name IS NOT NULL
                    GROUP BY master_patient_id
                    HAVING COUNT(DISTINCT split_name) > 1
                ) leaked;
                """
            )
            entity_leaks = int(cur.fetchone()[0])
            assert entity_leaks == 0, f"ENTITY LEAKAGE: {entity_leaks} master_patient_ids span multiple splits!"

            # Zero cluster leakage across splits (when cluster_id is populated in full mode)
            cur.execute(
                """
                SELECT COUNT(*)
                FROM (
                    SELECT m.cluster_id
                    FROM eval.ground_truth_mappings g
                    JOIN eval.master_patients m ON m.master_patient_id = g.master_patient_id
                    WHERE g.split_name IS NOT NULL
                      AND m.cluster_id IS NOT NULL
                    GROUP BY m.cluster_id
                    HAVING COUNT(DISTINCT g.split_name) > 1
                ) leaked;
                """
            )
            cluster_leaks = int(cur.fetchone()[0])
            assert cluster_leaks == 0, f"CLUSTER LEAKAGE: {cluster_leaks} clusters span multiple splits!"

            # 5. eval.dev_pairs count, canonical ordering, and reversed-duplicate rejection test
            cur.execute("SELECT COUNT(*) FROM eval.dev_pairs;")
            dev_pairs_count = int(cur.fetchone()[0])
            assert dev_pairs_count == 29_108, f"eval.dev_pairs={dev_pairs_count}, expected 29,108"

            cur.execute("SELECT COUNT(*) FROM eval.dev_pairs WHERE record_id_1 >= record_id_2;")
            bad_order = int(cur.fetchone()[0])
            assert bad_order == 0, f"Found {bad_order} non-canonical rows in eval.dev_pairs!"

            # Verify DB constraint actively blocks inserting a reversed duplicate (B, A)
            cur.execute("SELECT record_id_1, record_id_2, label, pair_type FROM eval.dev_pairs LIMIT 1;")
            r1, r2, lbl, ptype = cur.fetchone()
            cur.execute("SAVEPOINT test_reversed_pair;")
            try:
                cur.execute(
                    """
                    INSERT INTO eval.dev_pairs (record_id_1, record_id_2, label, pair_type)
                    VALUES (%s, %s, %s, %s);
                    """,
                    (r2, r1, lbl, ptype),
                )
                raise AssertionError("Constraint failure: reversed pair (r2, r1) was allowed into eval.dev_pairs!")
            except errors.CheckViolation:
                cur.execute("ROLLBACK TO SAVEPOINT test_reversed_pair;")
            cur.execute("RELEASE SAVEPOINT test_reversed_pair;")

            # 6. Incremental chronology check (late_batch strictly after baseline + Source E)
            cur.execute(
                """
                SELECT MAX(record_date_parsed)
                FROM raw.source_records
                WHERE batch_id IN ('baseline_4source', 'extension_source_e');
                """
            )
            max_prior_date = cur.fetchone()[0]
            cur.execute(
                """
                SELECT MIN(record_date_parsed)
                FROM raw.source_records
                WHERE batch_id = 'extension_late_batch';
                """
            )
            min_late_date = cur.fetchone()[0]
            assert min_late_date > max_prior_date, (
                f"Chronology failure: late_batch min {min_late_date} <= prior max {max_prior_date}"
            )

            # 7. Zero ground-truth columns in raw or matching schemas
            cur.execute(
                """
                SELECT table_schema, table_name, column_name
                FROM information_schema.columns
                WHERE table_schema IN ('raw', 'matching');
                """
            )
            leaked_cols = [
                f"{s}.{t}.{col}"
                for s, t, col in cur.fetchall()
                if col in FORBIDDEN_PIPELINE_COLUMNS
            ]
            assert not leaked_cols, f"Forbidden ground-truth columns in raw/matching: {leaked_cols}"

            # 8. Strict role isolation metadata check (NOSUPERUSER/NOCREATEDB/NOCREATEROLE/NOINHERIT & 0 memberships)
            _verify_role_attributes_and_memberships(cur, c.matching_user, c.admin_user)
            _verify_role_attributes_and_memberships(cur, c.eval_user, c.admin_user)

        conn.commit()
    finally:
        conn.close()

    # 9. Live RBAC connection verification
    rbac_report = _verify_live_rbac(
        c, expected_gt_count=gt_count, expected_sealed_count=sealed_count
    )

    report = {
        "database": c.database,
        "mode": db_mode,
        "total_source_records": total_records,
        "baseline_by_source": base_by_source,
        "source_e_records": source_e_count,
        "late_batch_records": late_batch_count,
        "master_patients_by_origin": master_by_origin,
        "ground_truth_rows": gt_count,
        "baseline_overlap_distribution": {str(k): v for k, v in overlap_dist.items()},
        "baseline_split_counts": split_counts,
        "sealed_test_rows": sealed_count,
        "dev_pairs_rows": dev_pairs_count,
        "reversed_pair_rejection_verified": True,
        "entity_leakage": entity_leaks,
        "cluster_leakage": cluster_leaks,
        "chronology": {
            "max_baseline_and_source_e_date": str(max_prior_date),
            "min_late_batch_date": str(min_late_date),
        },
        "rbac": rbac_report,
    }
    print("[validate_db] ALL POSTGRESQL CHECKS PASSED")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    validate_database()


if __name__ == "__main__":
    main()
