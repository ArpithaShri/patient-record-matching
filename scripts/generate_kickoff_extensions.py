"""Stage 6 (Separate Pipeline): Kickoff extensions kept strictly separate from
the baseline 200,000-record four-source dataset:
  1. dataset/source_e.csv  - Fifth source system (Telehealth E) with distinct
                             schema/format and one additional field (email_address,
                             potentially missing or shared by family members).
  2. dataset/late_batch.csv - Incremental late-arriving batch (2026) containing
                             both existing patients (with temporal drift) and
                             brand-new synthetic patients.

Combined dataset size at scale=1.0: 200,000 (base) + 20,000 (Source E) + 10,000 (late batch) = 230,000.

Usage:
    python -m scripts.generate_kickoff_extensions [--config path] [--scale 1.0] [--output-root path]
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.config_loader import get_rng, load_config
from scripts.generate_master import SyntheticPools, generate_new_identities
from scripts.inject_noise import render_source_record

SOURCE_E_COLUMNS = [
    "source_record_id",
    "full_name",
    "dob",
    "sex",
    "contact_phone",
    "residential_address",
    "insurance_partial_id",
    "source_system",
    "visit_timestamp",
    "email_address",
]

LATE_BATCH_COLUMNS = [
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


def _sample_existing_patients_preserving_households(
    master_df: pd.DataFrame,
    n_existing: int,
    rng: np.random.Generator,
) -> list[str]:
    """Sample n_existing master_patient_ids while ensuring some full family households
    are included together so shared family emails naturally appear in Source E.
    """
    n_existing = min(n_existing, len(master_df))
    hh_df = master_df[master_df["household_id"] != ""]
    hh_groups = [
        grp["master_patient_id"].tolist()
        for _, grp in hh_df.groupby("household_id", sort=True)
    ]

    selected: list[str] = []
    selected_set: set[str] = set()

    # Include ~15% of the existing quota as whole households (guaranteeing shared family emails)
    hh_quota = int(round(n_existing * 0.15))
    if hh_groups and hh_quota > 0:
        perm = rng.permutation(len(hh_groups))
        for idx in perm.tolist():
            members = hh_groups[idx]
            if len(selected) + len(members) > hh_quota:
                break
            selected.extend(members)
            selected_set.update(members)

    # Fill remainder uniformly at random from remaining master patients
    remaining_needed = n_existing - len(selected)
    if remaining_needed > 0:
        pool = [pid for pid in master_df["master_patient_id"].tolist() if pid not in selected_set]
        chosen_idx = rng.choice(len(pool), size=remaining_needed, replace=False)
        for i in chosen_idx.tolist():
            pid = pool[i]
            selected.append(pid)
            selected_set.add(pid)

    perm_final = rng.permutation(len(selected))
    return [selected[int(i)] for i in perm_final]


def run_stage6(
    config_path: Path | str | None = None,
    scale: float = 1.0,
    output_root: Path | str | None = None,
) -> dict[str, Any]:
    """Generate source_e.csv, late_batch.csv, and their isolated ground-truth files."""
    cfg = load_config(config_path=config_path, scale=scale, output_root=output_root)
    dataset_dir = Path(cfg["resolved_paths"]["dataset_dir"])
    internal_dir = Path(cfg["resolved_paths"]["internal_dir"])
    ext_dir = Path(cfg["resolved_paths"]["extensions_dir"])
    ext_dir.mkdir(parents=True, exist_ok=True)
    internal_dir.mkdir(parents=True, exist_ok=True)

    master_path = dataset_dir / "master_patients.csv"
    if not master_path.exists():
        raise FileNotFoundError("Base dataset missing. Run Stages 1-3 before Stage 6 extensions.")

    base_master = pd.read_csv(master_path, dtype=str, keep_default_na=False)
    master_seed = int(cfg["master_seed"])
    noise_cfg = cfg["noise"]
    ext_cfg = cfg["kickoff_extensions"]
    pools = SyntheticPools(master_seed, locale=cfg.get("locale", "en_US"))

    # ==================================================================
    # Part A: Source E (Telehealth E - distinct schema + email_address)
    # ==================================================================
    rng_e = get_rng(master_seed, "stage6_source_e")
    se_cfg = ext_cfg["source_e"]
    se_total = int(se_cfg["total_records"])
    se_existing_n = int(round(se_total * float(se_cfg["existing_patient_ratio"])))
    se_new_n = se_total - se_existing_n

    existing_pids_e = _sample_existing_patients_preserving_households(
        base_master, se_existing_n, rng_e
    )

    new_e_df = generate_new_identities(
        count=se_new_n,
        start_id_num=1,
        pools=pools,
        rng=rng_e,
        alt_address_prob=float(cfg["hard_negatives"]["alt_address_prob"]),
        alt_phone_prob=float(cfg["hard_negatives"]["alt_phone_prob"]),
        id_prefix="PAT_EXT",
    )

    combined_lookup: dict[str, dict[str, Any]] = {
        row["master_patient_id"]: row for row in base_master.to_dict(orient="records")
    }
    for row in new_e_df.to_dict(orient="records"):
        combined_lookup[row["master_patient_id"]] = row

    all_pids_e = existing_pids_e + new_e_df["master_patient_id"].tolist()
    perm_e = rng_e.permutation(len(all_pids_e))
    shuffled_pids_e = [all_pids_e[int(i)] for i in perm_e]

    se_records: list[dict[str, Any]] = []
    se_gt_rows: list[dict[str, str]] = []
    ext_links: list[dict[str, str]] = []

    se_prefix = str(se_cfg["prefix"])
    se_name = str(se_cfg["name"])
    se_start = str(se_cfg["record_date_range"]["start"])
    se_end = str(se_cfg["record_date_range"]["end"])
    email_miss_map = se_cfg["email_missing_prob_by_tier"]
    email_typo_map = se_cfg["email_typo_prob_by_tier"]

    for seq_num, pid in enumerate(shuffled_pids_e, start=1):
        rec_id = f"{se_prefix}_{seq_num:06d}"
        patient = combined_lookup[pid]
        rec, tier, perturbations = render_source_record(
            patient=patient,
            source_key="source_e",
            source_name=se_name,
            record_id=rec_id,
            record_date_start=se_start,
            record_date_end=se_end,
            noise_cfg=noise_cfg,
            rng=rng_e,
            include_email=True,
            email_missing_prob_by_tier=email_miss_map,
            email_typo_prob_by_tier=email_typo_map,
        )
        se_records.append(rec)
        se_gt_rows.append({"source_record_id": rec_id, "master_patient_id": pid})
        ext_links.append(
            {
                "batch": "source_e",
                "source_record_id": rec_id,
                "master_patient_id": pid,
                "entity_status": "new" if pid.startswith("PAT_EXT_") else "existing",
                "source_key": "source_e",
                "noise_tier": tier,
                "applied_perturbations": perturbations,
            }
        )

    se_df = pd.DataFrame(se_records, columns=SOURCE_E_COLUMNS)
    se_gt_df = pd.DataFrame(se_gt_rows, columns=["source_record_id", "master_patient_id"])
    se_path = dataset_dir / str(se_cfg["filename"])
    se_gt_path = ext_dir / "ground_truth_source_e.csv"
    se_df.to_csv(se_path, index=False)
    se_gt_df.to_csv(se_gt_path, index=False)

    # ==================================================================
    # Part B: Late Batch (Incremental 2026 records: existing + new patients)
    # ==================================================================
    rng_late = get_rng(master_seed, "stage6_late_batch")
    lb_cfg = ext_cfg["late_batch"]
    lb_total = int(lb_cfg["total_records"])
    lb_existing_n = int(round(lb_total * float(lb_cfg["existing_patient_ratio"])))
    lb_new_n = lb_total - lb_existing_n

    known_pids = sorted(combined_lookup.keys())
    existing_idx = rng_late.choice(len(known_pids), size=min(lb_existing_n, len(known_pids)), replace=False)
    late_existing_pids = [known_pids[int(i)] for i in existing_idx.tolist()]

    new_late_df = generate_new_identities(
        count=lb_new_n,
        start_id_num=se_new_n + 1,
        pools=pools,
        rng=rng_late,
        alt_address_prob=float(cfg["hard_negatives"]["alt_address_prob"]),
        alt_phone_prob=float(cfg["hard_negatives"]["alt_phone_prob"]),
        id_prefix="PAT_EXT",
    )
    for row in new_late_df.to_dict(orient="records"):
        combined_lookup[row["master_patient_id"]] = row

    all_pids_late = late_existing_pids + new_late_df["master_patient_id"].tolist()
    perm_late = rng_late.permutation(len(all_pids_late))
    shuffled_pids_late = [all_pids_late[int(i)] for i in perm_late]
    existing_set_before_late = set(known_pids)

    # Source metadata for all 5 systems
    src_meta: dict[str, tuple[str, str]] = {
        k: (str(v["name"]), str(v["prefix"]))
        for k, v in cfg["base_dataset"]["sources"].items()
    }
    src_meta["source_e"] = (se_name, se_prefix)

    weight_keys = list(lb_cfg["source_weights"].keys())
    weight_probs = np.array([float(lb_cfg["source_weights"][k]) for k in weight_keys], dtype=float)
    weight_probs = weight_probs / weight_probs.sum()

    lb_start = str(lb_cfg["record_date_range"]["start"])
    lb_end = str(lb_cfg["record_date_range"]["end"])
    addr_drift = float(lb_cfg["temporal_address_drift_prob"])
    phone_drift = float(lb_cfg["temporal_phone_drift_prob"])

    per_src_counter = {k: 0 for k in weight_keys}
    lb_records: list[dict[str, Any]] = []
    lb_gt_rows: list[dict[str, str]] = []

    chosen_sources = rng_late.choice(weight_keys, size=len(shuffled_pids_late), p=weight_probs)

    for pid, src_key in zip(shuffled_pids_late, chosen_sources.tolist()):
        per_src_counter[src_key] += 1
        src_name, src_prefix = src_meta[src_key]
        rec_id = f"LATE_{src_prefix}_{per_src_counter[src_key]:06d}"
        patient = combined_lookup[pid]
        is_existing = pid in existing_set_before_late

        raw_rec, tier, perturbations = render_source_record(
            patient=patient,
            source_key=src_key,
            source_name=src_name,
            record_id=rec_id,
            record_date_start=lb_start,
            record_date_end=lb_end,
            noise_cfg=noise_cfg,
            rng=rng_late,
            extra_address_drift_prob=addr_drift if is_existing else 0.0,
            extra_phone_drift_prob=phone_drift if is_existing else 0.0,
            include_email=(src_key == "source_e"),
            email_missing_prob_by_tier=email_miss_map,
            email_typo_prob_by_tier=email_typo_map,
        )

        # Normalize Source E keys into the late_batch multi-source drop schema
        if src_key == "source_e":
            normalized = {
                "source_record_id": raw_rec["source_record_id"],
                "patient_name": raw_rec["full_name"],
                "date_of_birth": raw_rec["dob"],
                "gender": raw_rec["sex"],
                "phone_number": raw_rec["contact_phone"],
                "address": raw_rec["residential_address"],
                "insurance_member_number": raw_rec["insurance_partial_id"],
                "source_system": raw_rec["source_system"],
                "record_date": raw_rec["visit_timestamp"],
                "email_address": raw_rec["email_address"],
            }
        else:
            normalized = dict(raw_rec)
            normalized["email_address"] = ""

        lb_records.append(normalized)
        lb_gt_rows.append({"source_record_id": rec_id, "master_patient_id": pid})
        ext_links.append(
            {
                "batch": "late_batch",
                "source_record_id": rec_id,
                "master_patient_id": pid,
                "entity_status": "existing" if is_existing else "new",
                "source_key": src_key,
                "noise_tier": tier,
                "applied_perturbations": perturbations,
            }
        )

    lb_df = pd.DataFrame(lb_records, columns=LATE_BATCH_COLUMNS)
    lb_gt_df = pd.DataFrame(lb_gt_rows, columns=["source_record_id", "master_patient_id"])
    lb_path = dataset_dir / str(lb_cfg["filename"])
    lb_gt_path = ext_dir / "ground_truth_late_batch.csv"
    lb_df.to_csv(lb_path, index=False)
    lb_gt_df.to_csv(lb_gt_path, index=False)

    # Save extension master identities & internal links separately (base master_patients.csv stays untouched)
    ext_master_df = pd.concat([new_e_df, new_late_df], ignore_index=True)
    ext_master_df.to_csv(ext_dir / "extension_master_patients.csv", index=False)
    pd.DataFrame(ext_links).to_csv(internal_dir / "extension_record_links.csv", index=False)

    email_miss_rate = float((se_df["email_address"] == "").mean())
    shared_emails = int(se_df[se_df["email_address"] != ""]["email_address"].duplicated(keep=False).sum())
    print(
        f"[Stage 6] Source E written          : {len(se_df):,} rows "
        f"(existing={se_existing_n:,}, new={se_new_n:,}, "
        f"email_missing={email_miss_rate:.1%}, shared_email_rows={shared_emails:,}) -> {se_path}"
    )
    print(
        f"[Stage 6] Late batch written        : {len(lb_df):,} rows "
        f"(existing={len(late_existing_pids):,}, new={lb_new_n:,}) -> {lb_path}"
    )
    return {
        "source_e_rows": len(se_df),
        "late_batch_rows": len(lb_df),
        "new_extension_identities": len(ext_master_df),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 6: Generate Source E and Late Batch extensions.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--output-root", type=str, default=None)
    args = parser.parse_args()
    run_stage6(config_path=args.config, scale=args.scale, output_root=args.output_root)


if __name__ == "__main__":
    main()
