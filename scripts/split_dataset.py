"""Stage 5: Entity- and relationship-cluster-aware stratified evaluation split.

Partitions the baseline 200,000-record four-source dataset into:
  - dataset/splits/train/       (~140,000 records + ground_truth.csv)
  - dataset/splits/dev/         (~20,000 records + ground_truth.csv + dev_pairs.csv)
  - dataset/splits/test/        (~40,000 records ONLY - NO ground truth)
  - dataset/splits/test_sealed/ (isolated ground_truth.csv for final evaluation only)

Guarantees:
  1. Zero master_patient_id leakage across splits.
  2. Zero cluster_id leakage (twins, family households, lookalikes stay together).
  3. dev_pairs.csv contains matching positive pairs AND negative pairs
     (twins, families, lookalikes, and random non-matches).

Usage:
    python -m scripts.split_dataset [--config path] [--scale 1.0] [--output-root path]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.config_loader import load_config
from scripts.generate_sources import BASE_SOURCE_COLUMNS


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _cluster_stratum(group_df: pd.DataFrame) -> str:
    has_twin = (group_df["twin_pair_id"] != "").any()
    has_hh = (group_df["household_id"] != "").any()
    has_look = (group_df["lookalike_pair_id"] != "").any()
    if has_twin and has_hh:
        return "hn_twin_household"
    if has_twin:
        return "hn_twin_standalone"
    if has_hh:
        return "hn_family"
    if has_look:
        return "hn_lookalike"
    # Singleton cluster (single independent patient): stratify by appearance group
    return f"ind_{group_df['patient_group'].iloc[0]}"


def _allocate_clusters(
    master_df: pd.DataFrame,
    dev_fraction: float,
    test_fraction: float,
    rng: np.random.Generator,
) -> dict[str, str]:
    """Assign each cluster_id to 'train', 'dev', or 'test' with stratum-balanced record counts."""
    cluster_rows: list[dict[str, Any]] = []
    for cid, grp in master_df.groupby("cluster_id", sort=True):
        cluster_rows.append(
            {
                "cluster_id": str(cid),
                "stratum": _cluster_stratum(grp),
                "n_records": int(grp["num_sources"].astype(int).sum()),
            }
        )
    cdf = pd.DataFrame(cluster_rows)

    cluster_to_split: dict[str, str] = {}

    for stratum, sdf in cdf.groupby("stratum", sort=True):
        records_in_stratum = int(sdf["n_records"].sum())
        dev_target = records_in_stratum * dev_fraction
        test_target = records_in_stratum * test_fraction

        perm = rng.permutation(len(sdf))
        shuffled = sdf.iloc[perm].reset_index(drop=True)

        dev_acc = 0
        test_acc = 0
        for row in shuffled.itertuples(index=False):
            cid = row.cluster_id
            n_rec = int(row.n_records)
            if dev_acc < dev_target:
                cluster_to_split[cid] = "dev"
                dev_acc += n_rec
            elif test_acc < test_target:
                cluster_to_split[cid] = "test"
                test_acc += n_rec
            else:
                cluster_to_split[cid] = "train"

    return cluster_to_split


def _build_dev_pairs(
    dev_gt: pd.DataFrame,
    dev_master: pd.DataFrame,
    pair_cfg: dict[str, Any],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Build labeled dev_pairs.csv containing positive matches, hard negatives
    (twins, lookalikes, family members), and random non-matching pairs.
    """
    pid_to_recs: dict[str, list[str]] = defaultdict(list)
    for rid, pid in zip(dev_gt["source_record_id"].tolist(), dev_gt["master_patient_id"].tolist()):
        pid_to_recs[pid].append(rid)
    for recs in pid_to_recs.values():
        recs.sort()

    # 1. Positive matching pairs (same master_patient_id)
    pos_pairs: list[tuple[str, str, int, str]] = []
    for pid in sorted(pid_to_recs.keys()):
        recs = pid_to_recs[pid]
        if len(recs) >= 2:
            for r1, r2 in combinations(recs, 2):
                pos_pairs.append((r1, r2, 1, "match"))

    max_pos = int(pair_cfg.get("max_positive_pairs", 20000))
    if len(pos_pairs) > max_pos:
        idx = rng.choice(len(pos_pairs), size=max_pos, replace=False)
        pos_pairs = [pos_pairs[int(i)] for i in sorted(idx)]

    # 2. Hard negative pairs (distinct master_patient_id within same twin / lookalike / family group)
    seen_neg: set[tuple[str, str]] = set()
    twin_pairs: list[tuple[str, str, int, str]] = []
    look_pairs: list[tuple[str, str, int, str]] = []
    fam_pairs: list[tuple[str, str, int, str]] = []

    def _add_group_pairs(
        col: str,
        pair_type: str,
        bucket: list[tuple[str, str, int, str]],
    ) -> None:
        sub = dev_master[dev_master[col] != ""]
        for _, grp in sub.groupby(col, sort=True):
            pids = sorted(grp["master_patient_id"].tolist())
            for p1, p2 in combinations(pids, 2):
                for r1, r2 in product(pid_to_recs.get(p1, []), pid_to_recs.get(p2, [])):
                    a, b = (r1, r2) if r1 < r2 else (r2, r1)
                    if (a, b) not in seen_neg:
                        seen_neg.add((a, b))
                        bucket.append((a, b, 0, pair_type))

    # Order matters: twin pairs get 'hard_negative_twin' even when also sharing a household_id
    _add_group_pairs("twin_pair_id", "hard_negative_twin", twin_pairs)
    _add_group_pairs("lookalike_pair_id", "hard_negative_lookalike", look_pairs)
    _add_group_pairs("household_id", "hard_negative_family", fam_pairs)

    max_hn = int(pair_cfg.get("max_hard_negative_pairs", 10000))
    hard_neg_pairs = twin_pairs + look_pairs
    remaining_hn_budget = max(0, max_hn - len(hard_neg_pairs))
    if len(fam_pairs) > remaining_hn_budget:
        if remaining_hn_budget > 0:
            idx = rng.choice(len(fam_pairs), size=remaining_hn_budget, replace=False)
            fam_pairs = [fam_pairs[int(i)] for i in sorted(idx)]
        else:
            fam_pairs = []
    hard_neg_pairs.extend(fam_pairs)

    # 3. Random non-matching pairs
    target_rand = int(pair_cfg.get("random_negative_pairs", 15000))
    all_dev_ids = dev_gt["source_record_id"].tolist()
    id_to_pid = dict(zip(dev_gt["source_record_id"], dev_gt["master_patient_id"]))
    n_dev = len(all_dev_ids)

    rand_neg_pairs: list[tuple[str, str, int, str]] = []
    attempts = 0
    max_attempts = target_rand * 10
    while len(rand_neg_pairs) < target_rand and attempts < max_attempts:
        batch_size = min(target_rand - len(rand_neg_pairs) + 256, 4096)
        i1 = rng.integers(0, n_dev, size=batch_size)
        i2 = rng.integers(0, n_dev, size=batch_size)
        attempts += batch_size
        for a_idx, b_idx in zip(i1.tolist(), i2.tolist()):
            if a_idx == b_idx:
                continue
            r1 = all_dev_ids[a_idx]
            r2 = all_dev_ids[b_idx]
            if id_to_pid[r1] == id_to_pid[r2]:
                continue
            key = (r1, r2) if r1 < r2 else (r2, r1)
            if key in seen_neg:
                continue
            seen_neg.add(key)
            rand_neg_pairs.append((key[0], key[1], 0, "random_negative"))
            if len(rand_neg_pairs) >= target_rand:
                break

    combined = pos_pairs + hard_neg_pairs + rand_neg_pairs
    perm = rng.permutation(len(combined))
    shuffled_pairs = [combined[int(i)] for i in perm]
    return pd.DataFrame(
        shuffled_pairs,
        columns=["record_id_1", "record_id_2", "label", "pair_type"],
    )


def run_stage5(
    config_path: Path | str | None = None,
    scale: float = 1.0,
    output_root: Path | str | None = None,
) -> dict[str, Any]:
    """Create train, dev (with dev_pairs.csv), and sealed test splits."""
    cfg = load_config(config_path=config_path, scale=scale, output_root=output_root)
    dataset_dir = Path(cfg["resolved_paths"]["dataset_dir"])
    splits_dir = Path(cfg["resolved_paths"]["splits_dir"])

    split_cfg = cfg["evaluation_split"]
    split_seed = int(split_cfg["seed"])
    rng = np.random.default_rng(split_seed)

    master_df = pd.read_csv(dataset_dir / "master_patients.csv", dtype=str, keep_default_na=False)
    gt_df = pd.read_csv(dataset_dir / "ground_truth.csv", dtype=str, keep_default_na=False)

    # Load all four base source CSVs (never touching source_e or late_batch)
    src_frames = []
    for src_cfg in cfg["base_dataset"]["sources"].values():
        src_frames.append(
            pd.read_csv(dataset_dir / src_cfg["filename"], dtype=str, keep_default_na=False)
        )
    all_records = pd.concat(src_frames, ignore_index=True)

    # Allocate clusters strictly without splitting entities or hard-negative clusters
    cluster_to_split = _allocate_clusters(
        master_df=master_df,
        dev_fraction=float(split_cfg["dev_fraction"]),
        test_fraction=float(split_cfg["test_fraction"]),
        rng=rng,
    )
    pid_to_split = {
        pid: cluster_to_split[cid]
        for pid, cid in zip(master_df["master_patient_id"], master_df["cluster_id"])
    }
    gt_df = gt_df.copy()
    gt_df["split"] = gt_df["master_patient_id"].map(pid_to_split)
    rid_to_split = dict(zip(gt_df["source_record_id"], gt_df["split"]))

    all_records["__split"] = all_records["source_record_id"].map(rid_to_split)

    # Prepare output directories
    train_dir = splits_dir / "train"
    dev_dir = splits_dir / "dev"
    test_dir = splits_dir / "test"
    test_sealed_dir = splits_dir / "test_sealed"
    for d in (train_dir, dev_dir, test_dir, test_sealed_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Ensure no stray ground_truth file ever exists in model-facing test_dir
    stray_test_gt = test_dir / "ground_truth.csv"
    if stray_test_gt.exists():
        stray_test_gt.unlink()

    outputs: dict[str, Path] = {}
    for split_name, rec_dir, gt_dir in (
        ("train", train_dir, train_dir),
        ("dev", dev_dir, dev_dir),
        ("test", test_dir, test_sealed_dir),
    ):
        rec_sub = (
            all_records[all_records["__split"] == split_name][BASE_SOURCE_COLUMNS]
            .sort_values("source_record_id")
            .reset_index(drop=True)
        )
        gt_sub = (
            gt_df[gt_df["split"] == split_name][["source_record_id", "master_patient_id"]]
            .sort_values("source_record_id")
            .reset_index(drop=True)
        )

        rec_path = rec_dir / "records.csv"
        gt_path = gt_dir / "ground_truth.csv"
        rec_sub.to_csv(rec_path, index=False)
        gt_sub.to_csv(gt_path, index=False)
        outputs[f"{split_name}_records"] = rec_path
        outputs[f"{split_name}_ground_truth"] = gt_path

    # Sealed test warning notice
    (test_sealed_dir / "README_SEALED_EVALUATION_ONLY.txt").write_text(
        "SEALED TEST GROUND TRUTH — EVALUATION ONLY.\n"
        "Never expose ground_truth.csv in this directory to matching model training,\n"
        "feature engineering, blocking rules, threshold tuning, or model selection.\n",
        encoding="utf-8",
    )

    # Build dev_pairs.csv
    dev_gt_df = pd.read_csv(dev_dir / "ground_truth.csv", dtype=str, keep_default_na=False)
    dev_pids = set(dev_gt_df["master_patient_id"])
    dev_master = master_df[master_df["master_patient_id"].isin(dev_pids)].copy()
    dev_pairs_df = _build_dev_pairs(
        dev_gt=dev_gt_df,
        dev_master=dev_master,
        pair_cfg=split_cfg["dev_pairs"],
        rng=rng,
    )
    dev_pairs_path = dev_dir / "dev_pairs.csv"
    dev_pairs_df.to_csv(dev_pairs_path, index=False)
    outputs["dev_pairs"] = dev_pairs_path

    # Build committed split manifest with SHA-256 hashes & zero-leakage proof
    manifest: dict[str, Any] = {
        "split_seed": split_seed,
        "scale": float(cfg["scale"]),
        "counts": {},
        "dev_pairs_breakdown": {
            str(k): int(v) for k, v in dev_pairs_df["pair_type"].value_counts().to_dict().items()
        },
        "sha256": {name: _sha256_file(path) for name, path in outputs.items()},
    }
    for split_name in ("train", "dev", "test"):
        sub_gt = gt_df[gt_df["split"] == split_name]
        pids = set(sub_gt["master_patient_id"])
        clusters = set(master_df[master_df["master_patient_id"].isin(pids)]["cluster_id"])
        manifest["counts"][split_name] = {
            "records": int(len(sub_gt)),
            "master_patients": int(len(pids)),
            "clusters": int(len(clusters)),
        }

    manifest_path = splits_dir / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(
        f"[Stage 5] Splits created (seed={split_seed}): "
        f"train={manifest['counts']['train']['records']:,}, "
        f"dev={manifest['counts']['dev']['records']:,} (pairs={len(dev_pairs_df):,}), "
        f"test={manifest['counts']['test']['records']:,} (sealed GT in test_sealed/)"
    )
    print(f"[Stage 5] dev_pairs breakdown: {manifest['dev_pairs_breakdown']}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 5: Create entity- & cluster-aware splits.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--output-root", type=str, default=None)
    args = parser.parse_args()
    run_stage5(config_path=args.config, scale=args.scale, output_root=args.output_root)


if __name__ == "__main__":
    main()
