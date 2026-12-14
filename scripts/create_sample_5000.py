"""Generate a reproducible 5,000-record sample (1,250 each from Sources A-D)
strictly from the baseline training split (`dataset/splits/train/records.csv`).

Preserves all original raw values and column names. Excludes ground-truth labels,
master patient IDs, dev records, and sealed test records. Does not modify any
existing dataset files.

Usage:
    python -m scripts.create_sample_5000
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAIN_RECORDS_PATH = PROJECT_ROOT / "dataset" / "splits" / "train" / "records.csv"
DEV_RECORDS_PATH = PROJECT_ROOT / "dataset" / "splits" / "dev" / "records.csv"
TEST_RECORDS_PATH = PROJECT_ROOT / "dataset" / "splits" / "test" / "records.csv"
OUTPUT_PATH = PROJECT_ROOT / "dataset" / "samples" / "sample_5000.csv"

EXPECTED_COLUMNS = [
    "source_record_id",
    "patient_name",
    "date_of_birth",
    "gender",
    "phone_number",
    "address",
    "insurance_member_number",
    "source_system",
    "record_date",
]

SOURCES = ["Hospital A", "Clinic B", "Laboratory C", "Pharmacy D"]
PER_SOURCE = 1250
SAMPLE_SEED = 20260450


def create_sample_5000() -> Path:
    train_df = pd.read_csv(TRAIN_RECORDS_PATH, dtype=str, keep_default_na=False)
    assert list(train_df.columns) == EXPECTED_COLUMNS, (
        f"Unexpected columns in train records: {list(train_df.columns)}"
    )

    rng = np.random.default_rng(SAMPLE_SEED)
    parts: list[pd.DataFrame] = []

    for src in SOURCES:
        sub = train_df[train_df["source_system"] == src].reset_index(drop=True)
        if len(sub) < PER_SOURCE:
            raise ValueError(f"Training split has only {len(sub)} rows for {src}, need {PER_SOURCE}")
        chosen_idx = rng.choice(len(sub), size=PER_SOURCE, replace=False)
        chosen_idx.sort()
        parts.append(sub.iloc[chosen_idx])

    sample_df = pd.concat(parts, ignore_index=True)
    # Sort deterministically by source_record_id (preserving original raw columns)
    sample_df = sample_df.sort_values("source_record_id").reset_index(drop=True)[EXPECTED_COLUMNS]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    sample_df.to_csv(OUTPUT_PATH, index=False)
    return OUTPUT_PATH


def verify_sample_5000(sample_path: Path = OUTPUT_PATH) -> None:
    sample_df = pd.read_csv(sample_path, dtype=str, keep_default_na=False)
    train_df = pd.read_csv(TRAIN_RECORDS_PATH, dtype=str, keep_default_na=False)
    dev_ids = set(pd.read_csv(DEV_RECORDS_PATH, usecols=["source_record_id"], dtype=str)["source_record_id"])
    test_ids = set(pd.read_csv(TEST_RECORDS_PATH, usecols=["source_record_id"], dtype=str)["source_record_id"])

    # 1. Exact columns & zero leakage
    assert list(sample_df.columns) == EXPECTED_COLUMNS, f"Column mismatch: {list(sample_df.columns)}"
    assert len(sample_df) == 5000, f"Expected 5000 rows, got {len(sample_df)}"
    assert sample_df["source_record_id"].is_unique, "Duplicate source_record_id in sample_5000.csv"

    # 2. Exact 1,250 per source
    counts = sample_df["source_system"].value_counts().to_dict()
    expected_counts = {src: PER_SOURCE for src in SOURCES}
    assert counts == expected_counts, f"Per-source count mismatch: {counts}"

    # 3. Strictly training split only (zero dev/test overlap)
    sample_ids = set(sample_df["source_record_id"])
    train_ids = set(train_df["source_record_id"])
    assert sample_ids.issubset(train_ids), "Sample contains records outside training split!"
    assert sample_ids.isdisjoint(dev_ids), "Sample leaked dev split records!"
    assert sample_ids.isdisjoint(test_ids), "Sample leaked sealed test split records!"

    # 4. Exact raw-value preservation against original source_a..d.csv files
    orig_frames = [
        pd.read_csv(PROJECT_ROOT / "dataset" / f"source_{ch}.csv", dtype=str, keep_default_na=False)
        for ch in ("a", "b", "c", "d")
    ]
    orig_all = pd.concat(orig_frames, ignore_index=True)
    orig_subset = (
        orig_all[orig_all["source_record_id"].isin(sample_ids)]
        .sort_values("source_record_id")
        .reset_index(drop=True)[EXPECTED_COLUMNS]
    )
    sample_sorted = sample_df.sort_values("source_record_id").reset_index(drop=True)[EXPECTED_COLUMNS]
    assert sample_sorted.equals(orig_subset), "Sample values differ from original source_a..d.csv rows!"

    print(f"[sample_5000] Verified OK: {len(sample_df):,} rows -> {sample_path}")
    print(f"[sample_5000] Per-source counts: {counts}")
    print("[sample_5000] Overlap with dev/test: 0 | Raw value match vs source_a..d.csv: EXACT")


def main() -> None:
    path = create_sample_5000()
    verify_sample_5000(path)


if __name__ == "__main__":
    main()
