"""Stage 2: Generate the four baseline source system CSVs (source_a..d.csv)
with per-record tiered noise and source-specific formatting conventions.

Master patient IDs and noise metadata are NEVER written into source CSVs;
they are stored separately under dataset/_internal/base_record_links.csv for Stage 3.

Usage:
    python -m scripts.generate_sources [--config path] [--scale 1.0] [--output-root path]
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from scripts.config_loader import get_rng, load_config
from scripts.inject_noise import render_source_record

BASE_SOURCE_COLUMNS = [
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


def run_stage2(
    config_path: Path | str | None = None,
    scale: float = 1.0,
    output_root: Path | str | None = None,
) -> dict[str, Path]:
    """Generate source_a.csv .. source_d.csv one source at a time and record internal links."""
    cfg = load_config(config_path=config_path, scale=scale, output_root=output_root)
    dataset_dir = Path(cfg["resolved_paths"]["dataset_dir"])
    internal_dir = Path(cfg["resolved_paths"]["internal_dir"])

    master_path = dataset_dir / "master_patients.csv"
    alloc_path = internal_dir / "source_allocation.csv"
    if not master_path.exists() or not alloc_path.exists():
        raise FileNotFoundError("Stage 1 outputs missing. Run scripts.generate_master first.")

    master_df = pd.read_csv(master_path, dtype=str, keep_default_na=False)
    alloc_df = pd.read_csv(alloc_path, dtype=str, keep_default_na=False)

    # Index master records in memory as dict for O(1) lookup
    master_lookup: dict[str, dict[str, Any]] = {
        row["master_patient_id"]: row for row in master_df.to_dict(orient="records")
    }

    master_seed = int(cfg["master_seed"])
    base_cfg = cfg["base_dataset"]
    date_start = str(base_cfg["record_date_range"]["start"])
    date_end = str(base_cfg["record_date_range"]["end"])
    noise_cfg = cfg["noise"]

    all_links: list[dict[str, str]] = []
    written_paths: dict[str, Path] = {}

    for src_key, src_cfg in base_cfg["sources"].items():
        rng = get_rng(master_seed, f"stage2_{src_key}")
        src_name = str(src_cfg["name"])
        prefix = str(src_cfg["prefix"])
        filename = str(src_cfg["filename"])
        target = int(src_cfg["target_records"])

        sub_alloc = alloc_df[alloc_df["source_key"] == src_key].reset_index(drop=True)
        if len(sub_alloc) != target:
            raise ValueError(f"{src_key} allocation has {len(sub_alloc)} rows, expected {target}")

        # Shuffle per-source row order so sequential source_record_ids do NOT leak master ID or family order
        perm = rng.permutation(len(sub_alloc))
        shuffled_pids = sub_alloc["master_patient_id"].iloc[perm].tolist()

        src_records: list[dict[str, Any]] = []
        tier_counts = {"clean": 0, "moderate": 0, "heavy": 0}

        for seq_num, pid in enumerate(shuffled_pids, start=1):
            rec_id = f"{prefix}_{seq_num:06d}"
            patient = master_lookup[pid]
            rec, tier, perturbations = render_source_record(
                patient=patient,
                source_key=src_key,
                source_name=src_name,
                record_id=rec_id,
                record_date_start=date_start,
                record_date_end=date_end,
                noise_cfg=noise_cfg,
                rng=rng,
            )
            src_records.append(rec)
            tier_counts[tier] += 1
            all_links.append(
                {
                    "source_record_id": rec_id,
                    "master_patient_id": pid,
                    "source_key": src_key,
                    "source_system": src_name,
                    "noise_tier": tier,
                    "applied_perturbations": perturbations,
                }
            )

        src_df = pd.DataFrame(src_records, columns=BASE_SOURCE_COLUMNS)
        out_path = dataset_dir / filename
        src_df.to_csv(out_path, index=False)
        written_paths[src_key] = out_path

        # Stage 2 per-source assertions
        assert len(src_df) == target, f"{filename}: {len(src_df)} != {target}"
        assert src_df["source_record_id"].is_unique, f"{filename}: duplicate source_record_id"
        assert "master_patient_id" not in src_df.columns, f"{filename}: leakage detected!"

        pct = {k: f"{100.0 * v / target:.1f}%" for k, v in tier_counts.items()}
        print(f"[Stage 2] {src_name:12s} -> {out_path.name:12s} ({len(src_df):,} rows) | tiers={pct}")

    links_df = pd.DataFrame(all_links)
    links_path = internal_dir / "base_record_links.csv"
    links_df.to_csv(links_path, index=False)
    print(f"[Stage 2] Internal links written   : {len(links_df):,} -> {links_path}")
    return written_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: Generate base source CSVs with tiered noise.")
    parser.add_argument("--config", type=str, default=None, help="Path to generation_config.yaml")
    parser.add_argument("--scale", type=float, default=1.0, help="Dataset scale factor in (0, 1]")
    parser.add_argument("--output-root", type=str, default=None, help="Optional alternate root directory")
    args = parser.parse_args()
    run_stage2(config_path=args.config, scale=args.scale, output_root=args.output_root)


if __name__ == "__main__":
    main()
