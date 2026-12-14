"""Incremental Late-Batch Ingestion & Schema-Readiness Verifier.

Demonstrates that a downstream matching pipeline can ingest `late_batch.csv`
incrementally against the existing persisted baseline (Sources A-D + Source E)
WITHOUT regenerating or mutating the baseline 200,000-record dataset.

NOTE: This script intentionally does NOT implement an ML matching model
(per Track E dataset-generation scope). It verifies the incremental data
contract: schema harmonization, zero ID collisions, temporal ordering,
baseline immutability (SHA-256), and append-only entity registry linkage.

Usage:
    python -m scripts.verify_incremental_batch [--config path] [--scale 1.0] [--output-root path]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from scripts.config_loader import load_config

CANONICAL_MODEL_COLUMNS = [
    "source_record_id",
    "patient_name",
    "date_of_birth",
    "gender",
    "phone_number",
    "address",
    "insurance_member_number",
    "source_system",
    "record_date",
    "email_address",
]

SOURCE_E_COLUMN_MAP = {
    "full_name": "patient_name",
    "dob": "date_of_birth",
    "sex": "gender",
    "contact_phone": "phone_number",
    "residential_address": "address",
    "insurance_partial_id": "insurance_member_number",
    "visit_timestamp": "record_date",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_any_record_date(val: str) -> datetime:
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d", "%m/%d/%Y", "%Y%m%d", "%d-%b-%Y"):
        try:
            return datetime.strptime(val, fmt)
        except ValueError:
            continue
    raise ValueError(f"Unrecognized record_date format: {val!r}")


def harmonize_source_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Map either a base 4-source frame, Source E's distinct schema, or late_batch
    into a unified canonical model-input schema (no ground-truth columns).
    """
    renamed = df.rename(columns=SOURCE_E_COLUMN_MAP).copy()
    if "email_address" not in renamed.columns:
        renamed["email_address"] = ""
    return renamed[CANONICAL_MODEL_COLUMNS]


def verify_incremental_ingestion(
    config_path: Path | str | None = None,
    scale: float = 1.0,
    output_root: Path | str | None = None,
) -> dict[str, Any]:
    """Simulate loading an existing 220K snapshot and incrementally processing late_batch.csv."""
    cfg = load_config(config_path=config_path, scale=scale, output_root=output_root)
    dataset_dir = Path(cfg["resolved_paths"]["dataset_dir"])
    ext_dir = Path(cfg["resolved_paths"]["extensions_dir"])

    base_files = [
        dataset_dir / src_cfg["filename"]
        for src_cfg in cfg["base_dataset"]["sources"].values()
    ] + [dataset_dir / "ground_truth.csv"]

    hashes_before = {p.name: _sha256(p) for p in base_files}

    # 1. Load existing snapshot (4 base sources + Source E) in canonical schema
    existing_frames = [
        harmonize_source_frame(pd.read_csv(dataset_dir / src_cfg["filename"], dtype=str, keep_default_na=False))
        for src_cfg in cfg["base_dataset"]["sources"].values()
    ]
    source_e_df = harmonize_source_frame(
        pd.read_csv(dataset_dir / cfg["kickoff_extensions"]["source_e"]["filename"], dtype=str, keep_default_na=False)
    )
    existing_frames.append(source_e_df)
    existing_all = pd.concat(existing_frames, ignore_index=True)

    existing_record_ids = set(existing_all["source_record_id"])
    max_existing_date = max(_parse_any_record_date(d) for d in existing_all["record_date"].tolist())

    # Existing ground-truth registry (for evaluation audit only — never model input)
    gt_base = pd.read_csv(dataset_dir / "ground_truth.csv", dtype=str, keep_default_na=False)
    gt_e = pd.read_csv(ext_dir / "ground_truth_source_e.csv", dtype=str, keep_default_na=False)
    existing_gt_entities = set(gt_base["master_patient_id"]) | set(gt_e["master_patient_id"])

    # 2. Stream / ingest late_batch.csv incrementally
    late_df = harmonize_source_frame(
        pd.read_csv(dataset_dir / cfg["kickoff_extensions"]["late_batch"]["filename"], dtype=str, keep_default_na=False)
    )
    gt_late = pd.read_csv(ext_dir / "ground_truth_late_batch.csv", dtype=str, keep_default_na=False)

    # Assertions proving incremental compatibility without rebuild
    late_ids = set(late_df["source_record_id"])
    assert len(late_ids) == len(late_df), "Duplicate source_record_id inside late_batch.csv"
    assert existing_record_ids.isdisjoint(late_ids), "ID collision between late_batch and existing records!"

    min_late_date = min(_parse_any_record_date(d) for d in late_df["record_date"].tolist())
    assert min_late_date > max_existing_date, (
        f"Late batch date {min_late_date.isoformat()} is not strictly after snapshot max {max_existing_date.isoformat()}"
    )

    # Verify incremental entity resolution outcomes (linking to existing vs creating new entities)
    linked_to_existing = int(gt_late["master_patient_id"].isin(existing_gt_entities).sum())
    created_new_entities = int((~gt_late["master_patient_id"].isin(existing_gt_entities)).sum())
    assert linked_to_existing > 0 and created_new_entities > 0, (
        "Late batch must exercise both existing-entity linkage and new-entity creation!"
    )

    updated_record_total = len(existing_all) + len(late_df)
    updated_entity_total = len(existing_gt_entities | set(gt_late["master_patient_id"]))

    # Confirm baseline 200K files remained 100% immutable
    hashes_after = {p.name: _sha256(p) for p in base_files}
    assert hashes_before == hashes_after, "Baseline files were unexpectedly modified!"

    report = {
        "baseline_4source_records": int(len(gt_base)),
        "snapshot_before_late_batch_records": int(len(existing_all)),
        "snapshot_max_record_date": max_existing_date.strftime("%Y-%m-%d"),
        "late_batch_ingested_records": int(len(late_df)),
        "late_batch_min_record_date": min_late_date.strftime("%Y-%m-%d"),
        "late_batch_records_linked_to_existing_entities": linked_to_existing,
        "late_batch_records_creating_new_entities": created_new_entities,
        "combined_total_records_after_incremental_append": updated_record_total,
        "combined_unique_entities_after_incremental_append": updated_entity_total,
        "baseline_immutable_sha256_verified": True,
    }
    print("[Incremental Check] Late-batch incremental contract : PASSED")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify incremental ingestion of late_batch.csv.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--output-root", type=str, default=None)
    args = parser.parse_args()
    verify_incremental_ingestion(
        config_path=args.config,
        scale=args.scale,
        output_root=args.output_root,
    )


if __name__ == "__main__":
    main()
