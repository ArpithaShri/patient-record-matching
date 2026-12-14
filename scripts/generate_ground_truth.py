"""Stage 3: Emit the baseline four-source ground-truth mapping file
(`dataset/ground_truth.csv`: source_record_id -> master_patient_id),
strictly separated from source record CSVs.

Usage:
    python -m scripts.generate_ground_truth [--config path] [--scale 1.0] [--output-root path]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from scripts.config_loader import load_config


def run_stage3(
    config_path: Path | str | None = None,
    scale: float = 1.0,
    output_root: Path | str | None = None,
) -> pd.DataFrame:
    """Build dataset/ground_truth.csv from internal Stage 2 links."""
    cfg = load_config(config_path=config_path, scale=scale, output_root=output_root)
    dataset_dir = Path(cfg["resolved_paths"]["dataset_dir"])
    internal_dir = Path(cfg["resolved_paths"]["internal_dir"])

    links_path = internal_dir / "base_record_links.csv"
    if not links_path.exists():
        raise FileNotFoundError("Stage 2 outputs missing. Run scripts.generate_sources first.")

    links_df = pd.read_csv(links_path, dtype=str, keep_default_na=False)
    gt_df = links_df[["source_record_id", "master_patient_id"]].copy()

    expected_total = int(cfg["base_dataset"]["total_records"])
    assert len(gt_df) == expected_total, f"Ground truth rows {len(gt_df)} != {expected_total}"
    assert gt_df["source_record_id"].is_unique, "Duplicate source_record_id in ground_truth.csv"
    assert (gt_df["source_record_id"] != "").all(), "Empty source_record_id in ground_truth.csv"
    assert (gt_df["master_patient_id"] != "").all(), "Empty master_patient_id in ground_truth.csv"

    gt_path = dataset_dir / "ground_truth.csv"
    gt_df.to_csv(gt_path, index=False)
    print(
        f"[Stage 3] Ground truth written      : {len(gt_df):,} rows, "
        f"{gt_df['master_patient_id'].nunique():,} unique master identities -> {gt_path}"
    )
    return gt_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: Generate base ground_truth.csv.")
    parser.add_argument("--config", type=str, default=None, help="Path to generation_config.yaml")
    parser.add_argument("--scale", type=float, default=1.0, help="Dataset scale factor in (0, 1]")
    parser.add_argument("--output-root", type=str, default=None, help="Optional alternate root directory")
    args = parser.parse_args()
    run_stage3(config_path=args.config, scale=args.scale, output_root=args.output_root)


if __name__ == "__main__":
    main()
