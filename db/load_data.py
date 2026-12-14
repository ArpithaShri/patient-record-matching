"""Safely idempotent, transactional PostgreSQL CSV bulk loader using temporary
staging tables, client-side COPY FROM STDIN, and existing-row consistency checks.

Never modifies or regenerates any CSV files under dataset/.

Usage:
    python -m db.load_data [--stage all|baseline|source_e|late_batch] [--skip-consistency-check]
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import psycopg2
from psycopg2 import sql

from db.connection import DBConfig, PROJECT_ROOT, connect_admin, get_db_config

DATASET_DIR = PROJECT_ROOT / "dataset"
NULL_SENTINEL = "__PG_NULL__"

SOURCE_NAME_TO_CODE = {
    "Hospital A": "source_a",
    "Clinic B": "source_b",
    "Laboratory C": "source_c",
    "Pharmacy D": "source_d",
    "Telehealth E": "source_e",
}


def _null_if_empty(val: Any) -> Any:
    if val is None:
        return None
    s = str(val).strip()
    return s if s != "" else None


def _parse_bool(val: Any) -> bool:
    return str(val).strip().lower() in ("true", "1", "t", "yes")


def _parse_record_date(val: str) -> str:
    """Parse any source system date or ISO-8601 timestamp into YYYY-MM-DD."""
    s = val.strip()
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d", "%m/%d/%Y", "%Y%m%d", "%d-%b-%Y"):
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    raise ValueError(f"Unrecognized record_date value: {val!r}")


def _rows_to_copy_buffer(rows: Iterable[tuple[Any, ...]]) -> tuple[io.StringIO, int]:
    """Serialize row tuples into a CSV StringIO buffer using NULL_SENTINEL for SQL NULL."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    count = 0
    for row in rows:
        writer.writerow([NULL_SENTINEL if v is None else v for v in row])
        count += 1
    buf.seek(0)
    return buf, count


def _stage_verify_and_merge(
    cur: psycopg2.extensions.cursor,
    schema: str,
    table: str,
    stage_name: str,
    columns: list[str],
    key_columns: list[str],
    compare_columns: list[str],
    rows: Iterable[tuple[Any, ...]],
    verify_existing: bool = True,
) -> tuple[int, int, int]:
    """Atomically COPY rows into a TEMP staging table, verify any existing rows match
    incoming data (preventing silent drift on reruns), and merge via ON CONFLICT DO NOTHING.

    Returns:
        (staged_count, inserted_count, already_present_count)
    """
    buf, row_count = _rows_to_copy_buffer(rows)
    if row_count == 0:
        return 0, 0, 0

    target_ident = sql.Identifier(schema, table)
    stage_ident = sql.Identifier(stage_name)
    col_idents = sql.SQL(", ").join(sql.Identifier(c) for c in columns)
    key_idents = sql.SQL(", ").join(sql.Identifier(c) for c in key_columns)

    cur.execute(
        sql.SQL("CREATE TEMP TABLE {} (LIKE {} INCLUDING DEFAULTS) ON COMMIT DROP;").format(
            stage_ident, target_ident
        )
    )
    copy_sql = sql.SQL(
        "COPY {} ({}) FROM STDIN WITH (FORMAT CSV, NULL {});"
    ).format(stage_ident, col_idents, sql.Literal(NULL_SENTINEL))
    cur.copy_expert(copy_sql.as_string(cur), buf)

    cur.execute(sql.SQL("SELECT COUNT(*) FROM {};").format(stage_ident))
    staged_count = int(cur.fetchone()[0])
    if staged_count != row_count:
        raise RuntimeError(
            f"Staging row count mismatch for {schema}.{table}: staged={staged_count}, expected={row_count}"
        )

    if verify_existing and compare_columns:
        join_cond = sql.SQL(" AND ").join(
            sql.SQL("t.{c} = s.{c}").format(c=sql.Identifier(k)) for k in key_columns
        )
        diff_cond = sql.SQL(" OR ").join(
            sql.SQL("t.{c} IS DISTINCT FROM s.{c}").format(c=sql.Identifier(c))
            for c in compare_columns
        )
        key_select = sql.SQL(", ").join(
            sql.SQL("s.{c}").format(c=sql.Identifier(k)) for k in key_columns
        )
        cur.execute(
            sql.SQL(
                "SELECT {keys} FROM {stg} s JOIN {tgt} t ON {join_cond} WHERE ({diff_cond}) LIMIT 5;"
            ).format(
                keys=key_select,
                stg=stage_ident,
                tgt=target_ident,
                join_cond=join_cond,
                diff_cond=diff_cond,
            )
        )
        mismatches = cur.fetchall()
        if mismatches:
            raise ValueError(
                f"Consistency check FAILED for {schema}.{table}: incoming CSV disagrees with "
                f"already-loaded rows on key(s) {mismatches}. Transaction rolled back."
            )

    cur.execute(
        sql.SQL(
            "INSERT INTO {tgt} ({cols}) SELECT {cols} FROM {stg} ON CONFLICT ({keys}) DO NOTHING;"
        ).format(tgt=target_ident, cols=col_idents, stg=stage_ident, keys=key_idents)
    )
    inserted_count = max(0, int(cur.rowcount))
    already_present = staged_count - inserted_count
    return staged_count, inserted_count, already_present


def _upsert_batch_row(
    cur: psycopg2.extensions.cursor,
    batch_id: str,
    batch_type: str,
    expected_records: int,
    notes: str,
) -> None:
    cur.execute(
        """
        INSERT INTO raw.ingestion_batches (batch_id, batch_type, expected_records, actual_records, notes)
        VALUES (%s, %s, %s, 0, %s)
        ON CONFLICT (batch_id) DO NOTHING;
        """,
        (batch_id, batch_type, expected_records, notes),
    )


def _refresh_batch_actual_count(cur: psycopg2.extensions.cursor, batch_id: str) -> int:
    cur.execute(
        """
        UPDATE raw.ingestion_batches
        SET actual_records = (
            SELECT COUNT(*) FROM raw.source_records WHERE batch_id = %s
        ),
            loaded_at = NOW()
        WHERE batch_id = %s
        RETURNING actual_records;
        """,
        (batch_id, batch_id),
    )
    return int(cur.fetchone()[0])


def _prepare_master_rows(df: pd.DataFrame, origin_batch: str) -> list[tuple[Any, ...]]:
    has_group = "patient_group" in df.columns
    rows: list[tuple[Any, ...]] = []
    for rec in df.to_dict(orient="records"):
        rows.append(
            (
                rec["master_patient_id"],
                origin_batch,
                rec["first_name"],
                _null_if_empty(rec.get("middle_initial")),
                rec["last_name"],
                rec["date_of_birth"],
                rec["gender"],
                _null_if_empty(rec.get("phone_number")),
                _null_if_empty(rec.get("street_address")),
                _null_if_empty(rec.get("unit")),
                _null_if_empty(rec.get("city")),
                _null_if_empty(rec.get("state")),
                _null_if_empty(rec.get("zip_code")),
                _null_if_empty(rec.get("insurance_member_number")),
                _null_if_empty(rec.get("email")),
                _null_if_empty(rec.get("household_id")),
                _null_if_empty(rec.get("twin_pair_id")),
                _null_if_empty(rec.get("lookalike_pair_id")),
                rec["cluster_id"],
                _parse_bool(rec.get("is_twin", False)),
                _parse_bool(rec.get("is_family_member", False)),
                _parse_bool(rec.get("is_lookalike", False)),
                _null_if_empty(rec.get("patient_group")) if has_group else None,
            )
        )
    return rows


MASTER_COLUMNS = [
    "master_patient_id",
    "origin_batch",
    "first_name",
    "middle_initial",
    "last_name",
    "date_of_birth",
    "gender",
    "phone_number",
    "street_address",
    "unit",
    "city",
    "state",
    "zip_code",
    "insurance_member_number",
    "email",
    "household_id",
    "twin_pair_id",
    "lookalike_pair_id",
    "cluster_id",
    "is_twin",
    "is_family_member",
    "is_lookalike",
    "patient_group",
]

SOURCE_RECORD_COLUMNS = [
    "source_record_id",
    "source_code",
    "source_system",
    "batch_id",
    "patient_name",
    "date_of_birth_raw",
    "gender_raw",
    "phone_number_raw",
    "address_raw",
    "insurance_member_number_raw",
    "record_date_raw",
    "record_date_parsed",
    "email_address",
    "raw_extra_fields",
]

GT_COLUMNS = [
    "source_record_id",
    "master_patient_id",
    "batch_id",
    "split_name",
    "is_sealed",
]


def _make_stub_master_rows(pids: Iterable[str]) -> list[tuple[Any, ...]]:
    """Build minimal `unsealed_stub` eval.master_patients rows for Team / Unsealed Mode
    when dataset/master_patients.csv is excluded from Git.
    """
    return [
        (
            pid,
            "unsealed_stub",
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            False,
            False,
            False,
            None,
        )
        for pid in sorted(set(pids))
    ]


def resolve_load_mode(dataset_dir: Path, mode: str = "auto") -> str:
    """Resolve 'full' vs 'team' (unsealed) loading mode based on available local CSVs."""
    has_full_files = (
        (dataset_dir / "master_patients.csv").exists()
        and (dataset_dir / "ground_truth.csv").exists()
        and (dataset_dir / "extensions" / "extension_master_patients.csv").exists()
        and (dataset_dir / "extensions" / "ground_truth_source_e.csv").exists()
        and (dataset_dir / "extensions" / "ground_truth_late_batch.csv").exists()
    )
    if mode == "full":
        if not has_full_files:
            raise FileNotFoundError(
                f"Full load mode requires master_patients.csv, ground_truth.csv, and dataset/extensions/* "
                f"under '{dataset_dir}'. Use '--mode team' (or '--mode auto') to load without sealed or extension ground truth."
            )
        return "full"
    if mode == "team":
        return "team"
    if mode == "auto":
        return "full" if has_full_files else "team"
    raise ValueError(f"Unsupported load mode: {mode!r}")


def load_baseline_stage(
    conn: psycopg2.extensions.connection,
    dataset_dir: Path = DATASET_DIR,
    verify_existing: bool = True,
    mode: str = "auto",
) -> dict[str, Any]:
    """Atomically load the baseline 200K four-source dataset, baseline train/dev/test splits,
    and evaluation tables:
      - full mode: loads full master_patients.csv (131,750) + full ground_truth.csv (200,000 incl. sealed test)
      - team mode: loads train + dev ground truth ONLY (159,989 rows, ZERO sealed test labels)
                   with minimal `unsealed_stub` master IDs to preserve FK integrity.
    """
    resolved_mode = resolve_load_mode(dataset_dir, mode)
    batch_id = "baseline_4source"
    base_sources = [
        ("source_a", "source_a.csv"),
        ("source_b", "source_b.csv"),
        ("source_c", "source_c.csv"),
        ("source_d", "source_d.csv"),
    ]

    # Read baseline split membership from split record CSVs (model-facing)
    split_map: dict[str, str] = {}
    for split_name in ("train", "dev", "test"):
        split_rec_path = dataset_dir / "splits" / split_name / "records.csv"
        s_df = pd.read_csv(split_rec_path, usecols=["source_record_id"], dtype=str, keep_default_na=False)
        for rid in s_df["source_record_id"].tolist():
            split_map[rid] = split_name

    # Build source_records tuples for Sources A-D
    source_rows: list[tuple[Any, ...]] = []
    for src_code, fname in base_sources:
        df = pd.read_csv(dataset_dir / fname, dtype=str, keep_default_na=False)
        for rec in df.to_dict(orient="records"):
            raw_date = rec["record_date"]
            source_rows.append(
                (
                    rec["source_record_id"],
                    src_code,
                    rec["source_system"],
                    batch_id,
                    rec["patient_name"],
                    _null_if_empty(rec["date_of_birth"]),
                    _null_if_empty(rec["gender"]),
                    _null_if_empty(rec["phone_number"]),
                    _null_if_empty(rec["address"]),
                    _null_if_empty(rec["insurance_member_number"]),
                    raw_date,
                    _parse_record_date(raw_date),
                    None,
                    "{}",
                )
            )

    if len(split_map) != len(source_rows):
        raise ValueError(
            f"Baseline split record count ({len(split_map)}) != baseline source records ({len(source_rows)})"
        )

    split_rows = [(rid, sname) for rid, sname in sorted(split_map.items())]

    if resolved_mode == "full":
        master_df = pd.read_csv(dataset_dir / "master_patients.csv", dtype=str, keep_default_na=False)
        gt_df = pd.read_csv(dataset_dir / "ground_truth.csv", dtype=str, keep_default_na=False)
        master_rows = _prepare_master_rows(master_df, origin_batch="baseline")
        gt_rows = [
            (
                rec["source_record_id"],
                rec["master_patient_id"],
                batch_id,
                split_map[rec["source_record_id"]],
                split_map[rec["source_record_id"]] == "test",
            )
            for rec in gt_df.to_dict(orient="records")
        ]
    else:
        # Team / Unsealed Mode: load train + dev ground truth ONLY (zero sealed test labels)
        train_gt = pd.read_csv(dataset_dir / "splits" / "train" / "ground_truth.csv", dtype=str, keep_default_na=False)
        dev_gt = pd.read_csv(dataset_dir / "splits" / "dev" / "ground_truth.csv", dtype=str, keep_default_na=False)
        gt_rows = [
            (rec["source_record_id"], rec["master_patient_id"], batch_id, "train", False)
            for rec in train_gt.to_dict(orient="records")
        ] + [
            (rec["source_record_id"], rec["master_patient_id"], batch_id, "dev", False)
            for rec in dev_gt.to_dict(orient="records")
        ]
        master_rows = _make_stub_master_rows(r[1] for r in gt_rows)

    dev_pairs_df = pd.read_csv(dataset_dir / "splits" / "dev" / "dev_pairs.csv", dtype=str, keep_default_na=False)
    pair_rows: list[tuple[Any, ...]] = []
    for rec in dev_pairs_df.to_dict(orient="records"):
        r1, r2 = rec["record_id_1"], rec["record_id_2"]
        # Canonical ordering guarantees reversed duplicates (B, A) map to (A, B)
        a, b = (r1, r2) if r1 < r2 else (r2, r1)
        pair_rows.append((a, b, int(rec["label"]), rec["pair_type"]))

    try:
        with conn.cursor() as cur:
            _upsert_batch_row(
                cur,
                batch_id=batch_id,
                batch_type="baseline",
                expected_records=len(source_rows),
                notes=(
                    "Baseline 4-source dataset (Hospital A, Clinic B, Laboratory C, Pharmacy D) "
                    f"loaded in {resolved_mode} mode."
                ),
            )

            m_stats = _stage_verify_and_merge(
                cur,
                schema="eval",
                table="master_patients",
                stage_name="stg_base_master",
                columns=MASTER_COLUMNS,
                key_columns=["master_patient_id"],
                compare_columns=[c for c in MASTER_COLUMNS if c != "master_patient_id"],
                rows=master_rows,
                verify_existing=verify_existing,
            )

            s_stats = _stage_verify_and_merge(
                cur,
                schema="raw",
                table="source_records",
                stage_name="stg_base_records",
                columns=SOURCE_RECORD_COLUMNS,
                key_columns=["source_record_id"],
                compare_columns=[c for c in SOURCE_RECORD_COLUMNS if c != "source_record_id"],
                rows=source_rows,
                verify_existing=verify_existing,
            )

            sp_stats = _stage_verify_and_merge(
                cur,
                schema="matching",
                table="split_records",
                stage_name="stg_base_splits",
                columns=["source_record_id", "split_name"],
                key_columns=["source_record_id"],
                compare_columns=["split_name"],
                rows=split_rows,
                verify_existing=verify_existing,
            )

            gt_stats = _stage_verify_and_merge(
                cur,
                schema="eval",
                table="ground_truth_mappings",
                stage_name="stg_base_gt",
                columns=GT_COLUMNS,
                key_columns=["source_record_id"],
                compare_columns=[c for c in GT_COLUMNS if c != "source_record_id"],
                rows=gt_rows,
                verify_existing=verify_existing,
            )

            dp_stats = _stage_verify_and_merge(
                cur,
                schema="eval",
                table="dev_pairs",
                stage_name="stg_dev_pairs",
                columns=["record_id_1", "record_id_2", "label", "pair_type"],
                key_columns=["record_id_1", "record_id_2"],
                compare_columns=["label", "pair_type"],
                rows=pair_rows,
                verify_existing=verify_existing,
            )

            actual = _refresh_batch_actual_count(cur, batch_id)
        conn.commit()
    except Exception:
        conn.rollback()
        raise

    summary = {
        "stage": "baseline",
        "mode": resolved_mode,
        "master_patients": m_stats,
        "source_records": s_stats,
        "split_records": sp_stats,
        "ground_truth_mappings": gt_stats,
        "dev_pairs": dp_stats,
        "batch_actual_records": actual,
    }
    print(
        f"[load_data] baseline ({resolved_mode:4s}): records staged={s_stats[0]:,} inserted={s_stats[1]:,} "
        f"verified_existing={s_stats[2]:,} | gt staged={gt_stats[0]:,} inserted={gt_stats[1]:,} | "
        f"dev_pairs inserted={dp_stats[1]:,} verified={dp_stats[2]:,}"
    )
    return summary


def load_source_e_stage(
    conn: psycopg2.extensions.connection,
    dataset_dir: Path = DATASET_DIR,
    verify_existing: bool = True,
    mode: str = "auto",
) -> dict[str, Any]:
    """Atomically load Source E (Telehealth E, 20K records).
    - full mode: also loads extension_master_patients.csv and ground_truth_source_e.csv.
    - team mode: skips extension master-patient & ground-truth files completely so no
                 indirect sealed-test patient IDs are ever loaded.
    Remains outside baseline train/dev/test splits (split_name IS NULL).
    """
    resolved_mode = resolve_load_mode(dataset_dir, mode)
    batch_id = "extension_source_e"
    se_df = pd.read_csv(dataset_dir / "source_e.csv", dtype=str, keep_default_na=False)

    load_ext_eval = resolved_mode == "full"
    master_rows: list[tuple[Any, ...]] = []
    gt_rows: list[tuple[Any, ...]] = []
    if load_ext_eval:
        gt_e_df = pd.read_csv(
            dataset_dir / "extensions" / "ground_truth_source_e.csv", dtype=str, keep_default_na=False
        )
        ext_master_df = pd.read_csv(
            dataset_dir / "extensions" / "extension_master_patients.csv", dtype=str, keep_default_na=False
        )
        needed_pids = set(gt_e_df["master_patient_id"])
        se_ext_master = ext_master_df[ext_master_df["master_patient_id"].isin(needed_pids)]
        master_rows = _prepare_master_rows(se_ext_master, origin_batch="extension")
        gt_rows = [
            (rec["source_record_id"], rec["master_patient_id"], batch_id, None, False)
            for rec in gt_e_df.to_dict(orient="records")
        ]

    source_rows: list[tuple[Any, ...]] = []
    for rec in se_df.to_dict(orient="records"):
        visit_ts = rec["visit_timestamp"]
        extra_json = json.dumps({"visit_timestamp_utc": visit_ts, "original_schema": "source_e_v1"})
        source_rows.append(
            (
                rec["source_record_id"],
                "source_e",
                rec["source_system"],
                batch_id,
                rec["full_name"],
                _null_if_empty(rec["dob"]),
                _null_if_empty(rec["sex"]),
                _null_if_empty(rec["contact_phone"]),
                _null_if_empty(rec["residential_address"]),
                _null_if_empty(rec["insurance_partial_id"]),
                visit_ts,
                _parse_record_date(visit_ts),
                _null_if_empty(rec["email_address"]),
                extra_json,
            )
        )

    try:
        with conn.cursor() as cur:
            _upsert_batch_row(
                cur,
                batch_id=batch_id,
                batch_type="source_extension",
                expected_records=len(source_rows),
                notes=(
                    "Kickoff extension: 5th source system (Telehealth E) with email_address; "
                    f"outside baseline splits ({resolved_mode} mode)."
                ),
            )

            m_stats = (0, 0, 0)
            gt_stats = (0, 0, 0)
            if load_ext_eval:
                m_stats = _stage_verify_and_merge(
                    cur,
                    schema="eval",
                    table="master_patients",
                    stage_name="stg_source_e_master",
                    columns=MASTER_COLUMNS,
                    key_columns=["master_patient_id"],
                    compare_columns=[c for c in MASTER_COLUMNS if c != "master_patient_id"],
                    rows=master_rows,
                    verify_existing=verify_existing,
                )

            s_stats = _stage_verify_and_merge(
                cur,
                schema="raw",
                table="source_records",
                stage_name="stg_source_e_records",
                columns=SOURCE_RECORD_COLUMNS,
                key_columns=["source_record_id"],
                compare_columns=[c for c in SOURCE_RECORD_COLUMNS if c != "source_record_id"],
                rows=source_rows,
                verify_existing=verify_existing,
            )

            if load_ext_eval:
                gt_stats = _stage_verify_and_merge(
                    cur,
                    schema="eval",
                    table="ground_truth_mappings",
                    stage_name="stg_source_e_gt",
                    columns=GT_COLUMNS,
                    key_columns=["source_record_id"],
                    compare_columns=[c for c in GT_COLUMNS if c != "source_record_id"],
                    rows=gt_rows,
                    verify_existing=verify_existing,
                )

            actual = _refresh_batch_actual_count(cur, batch_id)
        conn.commit()
    except Exception:
        conn.rollback()
        raise

    print(
        f"[load_data] source_e ({resolved_mode:4s}): records staged={s_stats[0]:,} inserted={s_stats[1]:,} "
        f"verified_existing={s_stats[2]:,} | ext_gt={'loaded' if load_ext_eval else 'skipped (team mode)'}"
    )
    return {
        "stage": "source_e",
        "mode": resolved_mode,
        "master_patients": m_stats,
        "source_records": s_stats,
        "ground_truth_mappings": gt_stats,
        "batch_actual_records": actual,
    }


def load_late_batch_stage(
    conn: psycopg2.extensions.connection,
    dataset_dir: Path = DATASET_DIR,
    verify_existing: bool = True,
    mode: str = "auto",
) -> dict[str, Any]:
    """Atomically load late_batch.csv (10K 2026 records).
    - full mode: also loads extension_master_patients.csv and ground_truth_late_batch.csv.
    - team mode: skips extension master-patient & ground-truth files completely so no
                 indirect sealed-test patient IDs are ever loaded.
    Appends incrementally without mutating baseline or Source E records.
    """
    resolved_mode = resolve_load_mode(dataset_dir, mode)
    batch_id = "extension_late_batch"
    lb_df = pd.read_csv(dataset_dir / "late_batch.csv", dtype=str, keep_default_na=False)

    load_ext_eval = resolved_mode == "full"
    master_rows: list[tuple[Any, ...]] = []
    gt_rows: list[tuple[Any, ...]] = []
    if load_ext_eval:
        gt_lb_df = pd.read_csv(
            dataset_dir / "extensions" / "ground_truth_late_batch.csv", dtype=str, keep_default_na=False
        )
        ext_master_df = pd.read_csv(
            dataset_dir / "extensions" / "extension_master_patients.csv", dtype=str, keep_default_na=False
        )
        needed_pids = set(gt_lb_df["master_patient_id"])
        lb_ext_master = ext_master_df[ext_master_df["master_patient_id"].isin(needed_pids)]
        master_rows = _prepare_master_rows(lb_ext_master, origin_batch="extension")
        gt_rows = [
            (rec["source_record_id"], rec["master_patient_id"], batch_id, None, False)
            for rec in gt_lb_df.to_dict(orient="records")
        ]

    source_rows: list[tuple[Any, ...]] = []
    for rec in lb_df.to_dict(orient="records"):
        src_name = rec["source_system"]
        src_code = SOURCE_NAME_TO_CODE.get(src_name)
        if src_code is None:
            raise ValueError(f"Unknown source_system in late_batch.csv: {src_name!r}")
        raw_date = rec["record_date"]
        extra_json = (
            json.dumps({"visit_timestamp_utc": raw_date, "late_batch": True})
            if src_code == "source_e"
            else json.dumps({"late_batch": True})
        )
        source_rows.append(
            (
                rec["source_record_id"],
                src_code,
                src_name,
                batch_id,
                rec["patient_name"],
                _null_if_empty(rec["date_of_birth"]),
                _null_if_empty(rec["gender"]),
                _null_if_empty(rec["phone_number"]),
                _null_if_empty(rec["address"]),
                _null_if_empty(rec["insurance_member_number"]),
                raw_date,
                _parse_record_date(raw_date),
                _null_if_empty(rec.get("email_address")),
                extra_json,
            )
        )

    try:
        with conn.cursor() as cur:
            _upsert_batch_row(
                cur,
                batch_id=batch_id,
                batch_type="late_batch",
                expected_records=len(source_rows),
                notes=(
                    "Kickoff extension: incremental 2026 late batch (existing + new patients); "
                    f"outside baseline splits ({resolved_mode} mode)."
                ),
            )

            m_stats = (0, 0, 0)
            gt_stats = (0, 0, 0)
            if load_ext_eval:
                m_stats = _stage_verify_and_merge(
                    cur,
                    schema="eval",
                    table="master_patients",
                    stage_name="stg_late_master",
                    columns=MASTER_COLUMNS,
                    key_columns=["master_patient_id"],
                    compare_columns=[c for c in MASTER_COLUMNS if c != "master_patient_id"],
                    rows=master_rows,
                    verify_existing=verify_existing,
                )

            s_stats = _stage_verify_and_merge(
                cur,
                schema="raw",
                table="source_records",
                stage_name="stg_late_records",
                columns=SOURCE_RECORD_COLUMNS,
                key_columns=["source_record_id"],
                compare_columns=[c for c in SOURCE_RECORD_COLUMNS if c != "source_record_id"],
                rows=source_rows,
                verify_existing=verify_existing,
            )

            if load_ext_eval:
                gt_stats = _stage_verify_and_merge(
                    cur,
                    schema="eval",
                    table="ground_truth_mappings",
                    stage_name="stg_late_gt",
                    columns=GT_COLUMNS,
                    key_columns=["source_record_id"],
                    compare_columns=[c for c in GT_COLUMNS if c != "source_record_id"],
                    rows=gt_rows,
                    verify_existing=verify_existing,
                )

            actual = _refresh_batch_actual_count(cur, batch_id)
        conn.commit()
    except Exception:
        conn.rollback()
        raise

    print(
        f"[load_data] late_batch ({resolved_mode:4s}): records staged={s_stats[0]:,} inserted={s_stats[1]:,} "
        f"verified_existing={s_stats[2]:,} | ext_gt={'loaded' if load_ext_eval else 'skipped (team mode)'}"
    )
    return {
        "stage": "late_batch",
        "mode": resolved_mode,
        "master_patients": m_stats,
        "source_records": s_stats,
        "ground_truth_mappings": gt_stats,
        "batch_actual_records": actual,
    }


def load_all(
    stage: str = "all",
    cfg: DBConfig | None = None,
    verify_existing: bool = True,
    dataset_dir: Path = DATASET_DIR,
    mode: str = "auto",
) -> dict[str, Any]:
    """Run one or all database loading stages."""
    c = cfg or get_db_config()
    resolved_mode = resolve_load_mode(dataset_dir, mode)
    print(f"[load_data] Resolved loading mode: '{resolved_mode}' (dataset_dir={dataset_dir})")
    conn = connect_admin(c)
    results: dict[str, Any] = {}
    try:
        if stage in ("all", "baseline"):
            results["baseline"] = load_baseline_stage(
                conn, dataset_dir=dataset_dir, verify_existing=verify_existing, mode=resolved_mode
            )
        if stage in ("all", "source_e"):
            results["source_e"] = load_source_e_stage(
                conn, dataset_dir=dataset_dir, verify_existing=verify_existing, mode=resolved_mode
            )
        if stage in ("all", "late_batch"):
            results["late_batch"] = load_late_batch_stage(
                conn, dataset_dir=dataset_dir, verify_existing=verify_existing, mode=resolved_mode
            )
    finally:
        conn.close()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Idempotently load Track E synthetic CSV datasets into PostgreSQL."
    )
    parser.add_argument(
        "--stage",
        choices=["all", "baseline", "source_e", "late_batch"],
        default="all",
        help="Loading stage to execute (default: all).",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "full", "team"],
        default="auto",
        help="Load mode: 'full' (includes sealed test GT), 'team' (unsealed train/dev GT only), or 'auto' (default).",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DATASET_DIR,
        help="Optional path to dataset directory (default: dataset/).",
    )
    parser.add_argument(
        "--skip-consistency-check",
        action="store_true",
        help="Skip verifying existing rows match incoming CSV values on conflict.",
    )
    args = parser.parse_args()
    load_all(
        stage=args.stage,
        verify_existing=not args.skip_consistency_check,
        dataset_dir=args.dataset_dir,
        mode=args.mode,
    )


if __name__ == "__main__":
    main()
