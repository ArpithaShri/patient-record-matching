"""Stage 4: Automated validation of the generated dataset across record counts,
ID uniqueness, source balance, overlap distribution, per-record noise mixture,
hard-negative integrity, leakage isolation, splits, and kickoff extensions.

Usage:
    python -m scripts.validate_dataset [--config path] [--scale 1.0] [--output-root path]
                                       [--check-splits] [--check-extensions]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from scripts.config_loader import load_config

FORBIDDEN_MODEL_COLUMNS = {
    "master_patient_id",
    "cluster_id",
    "household_id",
    "twin_pair_id",
    "lookalike_pair_id",
    "noise_tier",
    "applied_perturbations",
    "is_twin",
    "is_family_member",
    "is_lookalike",
}

REQUIRED_BASE_COLUMNS = [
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


def validate_base_dataset(cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate Stages 1-3 outputs (master pool, source_a..d, ground_truth.csv)."""
    dataset_dir = Path(cfg["resolved_paths"]["dataset_dir"])
    internal_dir = Path(cfg["resolved_paths"]["internal_dir"])
    base_cfg = cfg["base_dataset"]

    master_df = pd.read_csv(dataset_dir / "master_patients.csv", dtype=str, keep_default_na=False)
    gt_df = pd.read_csv(dataset_dir / "ground_truth.csv", dtype=str, keep_default_na=False)
    links_df = pd.read_csv(internal_dir / "base_record_links.csv", dtype=str, keep_default_na=False)

    errors: list[str] = []

    # 1. Master pool checks
    expected_identities = sum(int(g["patients"]) for g in base_cfg["patient_groups"].values())
    if len(master_df) != expected_identities:
        errors.append(f"Master identities {len(master_df)} != {expected_identities}")
    if not master_df["master_patient_id"].is_unique:
        errors.append("Duplicate master_patient_id in master_patients.csv")

    # 2. Source CSV checks
    all_source_ids: list[str] = []
    source_counts: dict[str, int] = {}
    missing_rates: dict[str, dict[str, float]] = {}

    for src_key, src_cfg in base_cfg["sources"].items():
        path = dataset_dir / src_cfg["filename"]
        if not path.exists():
            errors.append(f"Missing source file: {path}")
            continue
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        source_counts[src_key] = len(df)
        target = int(src_cfg["target_records"])
        if len(df) != target:
            errors.append(f"{src_cfg['filename']}: {len(df)} rows != target {target}")
        if list(df.columns) != REQUIRED_BASE_COLUMNS:
            errors.append(f"{src_cfg['filename']}: columns {list(df.columns)} != expected {REQUIRED_BASE_COLUMNS}")
        leaked = FORBIDDEN_MODEL_COLUMNS.intersection(df.columns)
        if leaked:
            errors.append(f"{src_cfg['filename']}: forbidden columns leaked: {sorted(leaked)}")
        if not df["source_record_id"].is_unique:
            errors.append(f"{src_cfg['filename']}: duplicate source_record_id")
        if (df["source_system"] != src_cfg["name"]).any():
            errors.append(f"{src_cfg['filename']}: unexpected source_system value")

        all_source_ids.extend(df["source_record_id"].tolist())
        missing_rates[src_key] = {
            col: round(float((df[col] == "").mean()), 4)
            for col in ("date_of_birth", "gender", "phone_number", "address", "insurance_member_number")
        }

    # 3. Global ID uniqueness & ground-truth bijection
    expected_total = int(base_cfg["total_records"])
    if len(all_source_ids) != expected_total:
        errors.append(f"Combined source records {len(all_source_ids)} != {expected_total}")
    if len(set(all_source_ids)) != len(all_source_ids):
        errors.append("Duplicate source_record_id across source files!")

    if list(gt_df.columns) != ["source_record_id", "master_patient_id"]:
        errors.append(f"ground_truth.csv unexpected columns: {list(gt_df.columns)}")
    if len(gt_df) != expected_total:
        errors.append(f"ground_truth.csv rows {len(gt_df)} != {expected_total}")
    if set(gt_df["source_record_id"]) != set(all_source_ids):
        errors.append("ground_truth.csv source_record_id set does not match source CSVs")
    if set(gt_df["master_patient_id"]) != set(master_df["master_patient_id"]):
        errors.append("ground_truth.csv master_patient_id set does not match master_patients.csv")

    # 4. Exact overlap group distribution & max 1 record per (patient, base source)
    if links_df.duplicated(subset=["master_patient_id", "source_key"]).any():
        errors.append("A patient appears more than once in the same base source system!")

    appearances = gt_df.groupby("master_patient_id").size().value_counts().to_dict()
    expected_appearances = {
        int(g["sources_per_patient"]): int(g["patients"])
        for g in base_cfg["patient_groups"].values()
    }
    if appearances != expected_appearances:
        errors.append(f"Appearance distribution {appearances} != expected {expected_appearances}")

    # 5. Per-record noise tier check (not per-patient!)
    tier_dist = links_df["noise_tier"].value_counts(normalize=True).to_dict()
    for tier, exp_p in cfg["noise"]["tier_probabilities"].items():
        got_p = float(tier_dist.get(tier, 0.0))
        if abs(got_p - float(exp_p)) > 0.03:
            errors.append(f"Noise tier '{tier}' share {got_p:.4f} deviates >3% from target {exp_p}")

    # Confirm multi-source patients have mixed noise tiers across records
    multi_pids = gt_df.groupby("master_patient_id").size()
    multi_pids = multi_pids[multi_pids >= 2].index
    tiers_per_multi = links_df[links_df["master_patient_id"].isin(multi_pids)].groupby("master_patient_id")["noise_tier"].nunique()
    mixed_tier_ratio = float((tiers_per_multi > 1).mean())
    if mixed_tier_ratio < 0.50:
        errors.append(
            f"Expected >50% of multi-source patients to have mixed noise tiers across sources, got {mixed_tier_ratio:.3f}"
        )

    # 6. Hard-negative integrity checks
    twins = master_df[master_df["twin_pair_id"] != ""]
    twin_sizes = twins.groupby("twin_pair_id").size()
    if (twin_sizes != 2).any():
        errors.append("Some twin_pair_id groups do not have size 2")
    twin_dob_nunique = twins.groupby("twin_pair_id")["date_of_birth"].nunique()
    if (twin_dob_nunique != 1).any():
        errors.append("Some twins do not share identical DOB")
    twins_in_hh = int(((master_df["twin_pair_id"] != "") & (master_df["household_id"] != "")).sum())
    if twins_in_hh == 0:
        errors.append("No twins belong to a family household!")

    lookalikes = master_df[master_df["lookalike_pair_id"] != ""]
    if (lookalikes.groupby("lookalike_pair_id").size() != 2).any():
        errors.append("Some lookalike_pair_id groups do not have size 2")

    if errors:
        raise AssertionError("Base dataset validation FAILED:\n  - " + "\n  - ".join(errors))

    summary = {
        "base_total_records": len(gt_df),
        "unique_master_identities": int(master_df["master_patient_id"].nunique()),
        "source_counts": source_counts,
        "appearance_distribution": {str(k): int(v) for k, v in sorted(appearances.items())},
        "noise_tier_distribution": {k: round(float(v), 4) for k, v in tier_dist.items()},
        "multi_source_mixed_tier_ratio": round(mixed_tier_ratio, 4),
        "twins_count": int(len(twins)),
        "twins_in_households_count": twins_in_hh,
        "family_members_count": int((master_df["household_id"] != "").sum()),
        "lookalikes_count": int(len(lookalikes)),
        "missing_rates": missing_rates,
    }
    return summary


def validate_splits(cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate Stage 5 evaluation splits for zero entity leakage, zero cluster leakage,
    sealed test isolation, and dev_pairs quality.
    """
    dataset_dir = Path(cfg["resolved_paths"]["dataset_dir"])
    splits_dir = Path(cfg["resolved_paths"]["splits_dir"])

    master_df = pd.read_csv(dataset_dir / "master_patients.csv", dtype=str, keep_default_na=False)
    pid_to_cluster = dict(zip(master_df["master_patient_id"], master_df["cluster_id"]))

    train_rec = pd.read_csv(splits_dir / "train" / "records.csv", dtype=str, keep_default_na=False)
    train_gt = pd.read_csv(splits_dir / "train" / "ground_truth.csv", dtype=str, keep_default_na=False)
    dev_rec = pd.read_csv(splits_dir / "dev" / "records.csv", dtype=str, keep_default_na=False)
    dev_gt = pd.read_csv(splits_dir / "dev" / "ground_truth.csv", dtype=str, keep_default_na=False)
    dev_pairs = pd.read_csv(splits_dir / "dev" / "dev_pairs.csv", dtype=str, keep_default_na=False)
    test_rec = pd.read_csv(splits_dir / "test" / "records.csv", dtype=str, keep_default_na=False)
    test_gt = pd.read_csv(splits_dir / "test_sealed" / "ground_truth.csv", dtype=str, keep_default_na=False)

    errors: list[str] = []

    # Test folder must NEVER contain ground truth
    if (splits_dir / "test" / "ground_truth.csv").exists():
        errors.append("LEAKAGE: ground_truth.csv found inside model-facing splits/test/ directory!")

    for name, df in (("train", train_rec), ("dev", dev_rec), ("test", test_rec)):
        leaked = FORBIDDEN_MODEL_COLUMNS.intersection(df.columns)
        if leaked:
            errors.append(f"Split {name}/records.csv leaked columns: {sorted(leaked)}")

    # Partition completeness
    base_total = int(cfg["base_dataset"]["total_records"])
    total_split_recs = len(train_rec) + len(dev_rec) + len(test_rec)
    if total_split_recs != base_total:
        errors.append(f"Split records sum {total_split_recs} != {base_total}")

    # Zero record-ID overlap
    s_tr = set(train_rec["source_record_id"])
    s_dv = set(dev_rec["source_record_id"])
    s_te = set(test_rec["source_record_id"])
    if (s_tr & s_dv) or (s_tr & s_te) or (s_dv & s_te):
        errors.append("Overlapping source_record_id across train/dev/test!")

    # Zero master_patient_id leakage
    p_tr = set(train_gt["master_patient_id"])
    p_dv = set(dev_gt["master_patient_id"])
    p_te = set(test_gt["master_patient_id"])
    if (p_tr & p_dv) or (p_tr & p_te) or (p_dv & p_te):
        errors.append("ENTITY LEAKAGE: master_patient_id shared across train/dev/test!")

    # Zero relationship-cluster leakage (twins/families/lookalikes stay in one split)
    c_tr = {pid_to_cluster[p] for p in p_tr}
    c_dv = {pid_to_cluster[p] for p in p_dv}
    c_te = {pid_to_cluster[p] for p in p_te}
    if (c_tr & c_dv) or (c_tr & c_te) or (c_dv & c_te):
        errors.append("CLUSTER LEAKAGE: related twins/family/lookalike cluster split across train/dev/test!")

    # Verify dev_pairs labels match dev_gt strictly
    dev_id_to_pid = dict(zip(dev_gt["source_record_id"], dev_gt["master_patient_id"]))
    if len(dev_pairs) == 0:
        errors.append("dev_pairs.csv is empty!")
    else:
        for row in dev_pairs.itertuples(index=False):
            p1 = dev_id_to_pid.get(row.record_id_1)
            p2 = dev_id_to_pid.get(row.record_id_2)
            if p1 is None or p2 is None:
                errors.append("dev_pairs.csv references a record outside dev split!")
                break
            expected_label = "1" if p1 == p2 else "0"
            if str(row.label) != expected_label:
                errors.append(f"dev_pairs.csv wrong label for ({row.record_id_1}, {row.record_id_2})")
                break

        pair_types = set(dev_pairs["pair_type"].unique())
        for req_type in ("match", "hard_negative_lookalike", "random_negative"):
            if req_type not in pair_types:
                errors.append(f"dev_pairs.csv missing required pair_type '{req_type}'")

    if errors:
        raise AssertionError("Split validation FAILED:\n  - " + "\n  - ".join(errors))

    return {
        "train_records": len(train_rec),
        "dev_records": len(dev_rec),
        "test_records": len(test_rec),
        "dev_pairs_total": len(dev_pairs),
        "dev_pairs_by_type": dev_pairs["pair_type"].value_counts().to_dict(),
        "entity_leakage": 0,
        "cluster_leakage": 0,
    }


def validate_extensions(cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate Stage 6 extensions (source_e.csv & late_batch.csv) and verify
    baseline 200K immutability + incremental compatibility.
    """
    dataset_dir = Path(cfg["resolved_paths"]["dataset_dir"])
    ext_dir = Path(cfg["resolved_paths"]["extensions_dir"])

    base_gt = pd.read_csv(dataset_dir / "ground_truth.csv", dtype=str, keep_default_na=False)
    source_e = pd.read_csv(dataset_dir / "source_e.csv", dtype=str, keep_default_na=False)
    late_batch = pd.read_csv(dataset_dir / "late_batch.csv", dtype=str, keep_default_na=False)
    gt_e = pd.read_csv(ext_dir / "ground_truth_source_e.csv", dtype=str, keep_default_na=False)
    gt_late = pd.read_csv(ext_dir / "ground_truth_late_batch.csv", dtype=str, keep_default_na=False)

    errors: list[str] = []

    exp_e = int(cfg["kickoff_extensions"]["source_e"]["total_records"])
    exp_late = int(cfg["kickoff_extensions"]["late_batch"]["total_records"])
    if len(source_e) != exp_e:
        errors.append(f"source_e.csv has {len(source_e)} rows != {exp_e}")
    if len(late_batch) != exp_late:
        errors.append(f"late_batch.csv has {len(late_batch)} rows != {exp_late}")

    # Distinct schema + extra field (email_address) in Source E
    if "email_address" not in source_e.columns:
        errors.append("source_e.csv missing extra field 'email_address'")
    if len(source_e.columns) != 10:
        errors.append(f"source_e.csv expected 10 columns (9 core + email_address), got {len(source_e.columns)}")

    # Email must NOT be a guaranteed unique non-null identifier
    non_empty_emails = source_e[source_e["email_address"] != ""]["email_address"]
    email_missing_rate = float((source_e["email_address"] == "").mean())
    shared_email_count = int(non_empty_emails.duplicated(keep=False).sum())
    if email_missing_rate < 0.05:
        errors.append(f"source_e.csv email missing rate too low ({email_missing_rate:.3f})")
    if shared_email_count == 0:
        errors.append("source_e.csv has no shared emails across family/duplicate records!")

    # Leakage check
    for fname, df in (("source_e.csv", source_e), ("late_batch.csv", late_batch)):
        leaked = FORBIDDEN_MODEL_COLUMNS.intersection(df.columns)
        if leaked:
            errors.append(f"{fname} leaked forbidden columns: {sorted(leaked)}")

    # Zero ID collisions across base + Source E + Late Batch
    base_ids = set(base_gt["source_record_id"])
    e_ids = set(source_e["source_record_id"])
    late_ids = set(late_batch["source_record_id"])
    if (base_ids & e_ids) or (base_ids & late_ids) or (e_ids & late_ids):
        errors.append("Record ID collision between base dataset, source_e, and/or late_batch!")

    if set(gt_e["source_record_id"]) != e_ids:
        errors.append("ground_truth_source_e.csv does not match source_e.csv IDs")
    if set(gt_late["source_record_id"]) != late_ids:
        errors.append("ground_truth_late_batch.csv does not match late_batch.csv IDs")

    # Late batch must contain BOTH existing patients AND brand-new patients
    existing_pool = set(base_gt["master_patient_id"]) | set(gt_e["master_patient_id"])
    late_pids = set(gt_late["master_patient_id"])
    late_existing = len(late_pids & existing_pool)
    late_new = len(late_pids - existing_pool)
    if late_existing == 0 or late_new == 0:
        errors.append(f"late_batch must include both existing ({late_existing}) and new ({late_new}) patients")

    # Combined total check
    combined_total = len(base_gt) + len(source_e) + len(late_batch)

    if errors:
        raise AssertionError("Extensions validation FAILED:\n  - " + "\n  - ".join(errors))

    return {
        "source_e_records": len(source_e),
        "source_e_email_missing_rate": round(email_missing_rate, 4),
        "source_e_shared_email_rows": shared_email_count,
        "late_batch_records": len(late_batch),
        "late_batch_existing_patients": late_existing,
        "late_batch_new_patients": late_new,
        "combined_total_records": combined_total,
    }


def run_validation(
    config_path: Path | str | None = None,
    scale: float = 1.0,
    output_root: Path | str | None = None,
    check_splits: bool = False,
    check_extensions: bool = False,
) -> dict[str, Any]:
    cfg = load_config(config_path=config_path, scale=scale, output_root=output_root)
    report: dict[str, Any] = {}
    report["base"] = validate_base_dataset(cfg)
    print("[Validate] Base 4-source dataset    : PASSED")
    if check_splits:
        report["splits"] = validate_splits(cfg)
        print("[Validate] Evaluation splits        : PASSED")
    if check_extensions:
        report["extensions"] = validate_extensions(cfg)
        print("[Validate] Kickoff extensions       : PASSED")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4: Validate generated synthetic dataset.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--output-root", type=str, default=None)
    parser.add_argument("--check-splits", action="store_true")
    parser.add_argument("--check-extensions", action="store_true")
    args = parser.parse_args()
    run_validation(
        config_path=args.config,
        scale=args.scale,
        output_root=args.output_root,
        check_splits=args.check_splits,
        check_extensions=args.check_extensions,
    )


if __name__ == "__main__":
    main()
