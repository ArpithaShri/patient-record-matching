"""End-to-end automated test suite for the Track E synthetic dataset pipeline.

Verifies:
  1. Reproducibility: two independent runs with the same seed produce byte-identical outputs.
  2. Exact source balance & overlap distributions.
  3. Per-record (not per-patient) noise tier assignment.
  4. Twins inside family households tracked separately without inflating patient counts.
  5. Zero entity & cluster leakage across train/dev/sealed test splits.
  6. Source E email_address is realistically missing and shared by family members (not unique ID).
  7. Late batch supports incremental ingestion without mutating the 200K baseline dataset.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from scripts.config_loader import load_config
from scripts.generate_ground_truth import run_stage3
from scripts.generate_kickoff_extensions import run_stage6
from scripts.generate_master import run_stage1
from scripts.generate_sources import run_stage2
from scripts.split_dataset import run_stage5
from scripts.validate_dataset import (
    validate_base_dataset,
    validate_extensions,
    validate_splits,
)
from scripts.verify_incremental_batch import verify_incremental_ingestion


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_full_pipeline(output_root: Path, scale: float = 0.02) -> None:
    run_stage1(scale=scale, output_root=output_root)
    run_stage2(scale=scale, output_root=output_root)
    run_stage3(scale=scale, output_root=output_root)
    run_stage5(scale=scale, output_root=output_root)
    run_stage6(scale=scale, output_root=output_root)


def test_reproducibility_byte_identical(tmp_path: Path) -> None:
    """Running the complete pipeline twice with the same seed yields byte-identical CSVs."""
    run1 = tmp_path / "run1"
    run2 = tmp_path / "run2"
    _run_full_pipeline(run1, scale=0.015)
    _run_full_pipeline(run2, scale=0.015)

    files_to_compare = [
        "dataset/master_patients.csv",
        "dataset/source_a.csv",
        "dataset/source_b.csv",
        "dataset/source_c.csv",
        "dataset/source_d.csv",
        "dataset/ground_truth.csv",
        "dataset/source_e.csv",
        "dataset/late_batch.csv",
        "dataset/extensions/ground_truth_source_e.csv",
        "dataset/extensions/ground_truth_late_batch.csv",
        "dataset/splits/train/records.csv",
        "dataset/splits/dev/records.csv",
        "dataset/splits/dev/dev_pairs.csv",
        "dataset/splits/test/records.csv",
        "dataset/splits/test_sealed/ground_truth.csv",
    ]
    for rel in files_to_compare:
        h1 = _sha256(run1 / rel)
        h2 = _sha256(run2 / rel)
        assert h1 == h2, f"Non-deterministic output detected in {rel}"


def test_scaled_pipeline_validations_and_incremental_contract(tmp_path: Path) -> None:
    """Validate base, splits, extensions, and incremental late-batch contract on a scaled build."""
    _run_full_pipeline(tmp_path, scale=0.02)
    cfg = load_config(scale=0.02, output_root=tmp_path)

    base_summary = validate_base_dataset(cfg)
    assert base_summary["multi_source_mixed_tier_ratio"] > 0.50
    assert base_summary["twins_in_households_count"] > 0

    split_summary = validate_splits(cfg)
    assert split_summary["entity_leakage"] == 0
    assert split_summary["cluster_leakage"] == 0

    ext_summary = validate_extensions(cfg)
    assert ext_summary["source_e_email_missing_rate"] >= 0.05
    assert ext_summary["source_e_shared_email_rows"] > 0
    assert ext_summary["late_batch_existing_patients"] > 0
    assert ext_summary["late_batch_new_patients"] > 0

    inc_report = verify_incremental_ingestion(scale=0.02, output_root=tmp_path)
    assert inc_report["baseline_immutable_sha256_verified"] is True


def test_full_generated_workspace_dataset() -> None:
    """Validate the full 200K baseline + 20K Source E + 10K Late Batch = 230K workspace dataset."""
    cfg = load_config(scale=1.0)
    dataset_dir = Path(cfg["resolved_paths"]["dataset_dir"])
    if not (dataset_dir / "source_a.csv").exists():
        pytest.skip("Full 200K dataset not generated in workspace yet.")

    base = validate_base_dataset(cfg)
    assert base["base_total_records"] == 200_000
    assert base["unique_master_identities"] == 131_750
    assert base["source_counts"] == {
        "source_a": 50_000,
        "source_b": 50_000,
        "source_c": 50_000,
        "source_d": 50_000,
    }
    assert base["appearance_distribution"] == {
        "1": 96_750,
        "2": 10_500,
        "3": 15_750,
        "4": 8_750,
    }

    splits = validate_splits(cfg)
    assert 19_500 <= splits["dev_records"] <= 20_500
    assert 39_500 <= splits["test_records"] <= 40_500
    assert splits["entity_leakage"] == 0
    assert splits["cluster_leakage"] == 0

    ext = validate_extensions(cfg)
    assert ext["source_e_records"] == 20_000
    assert ext["late_batch_records"] == 10_000
    assert ext["combined_total_records"] == 230_000

    inc = verify_incremental_ingestion(scale=1.0)
    assert inc["combined_total_records_after_incremental_append"] == 230_000
    assert inc["baseline_immutable_sha256_verified"] is True

    # Confirm twins inside households still have distinct master_patient_ids
    master_df = pd.read_csv(dataset_dir / "master_patients.csv", dtype=str, keep_default_na=False)
    twins_in_hh = master_df[(master_df["twin_pair_id"] != "") & (master_df["household_id"] != "")]
    assert len(twins_in_hh) > 0
    assert twins_in_hh["master_patient_id"].is_unique
