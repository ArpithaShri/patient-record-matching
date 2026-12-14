"""Configuration loading, scaling, and deterministic per-stage RNG seeding."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "generation_config.yaml"


def derive_seed(master_seed: int, stage_name: str) -> int:
    """Derive a stable 32-bit unsigned integer seed from master_seed and stage_name."""
    payload = f"{master_seed}:{stage_name}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], byteorder="big", signed=False)


def get_rng(master_seed: int, stage_name: str) -> np.random.Generator:
    """Return a deterministic numpy PCG64 Generator for a named pipeline stage."""
    return np.random.default_rng(derive_seed(master_seed, stage_name))


def load_config(
    config_path: Path | str | None = None,
    scale: float = 1.0,
    output_root: Path | str | None = None,
) -> dict[str, Any]:
    """Load YAML config, optionally scaling record/patient counts for smoke tests."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as fh:
        cfg: dict[str, Any] = yaml.safe_load(fh)

    if scale <= 0.0 or scale > 1.0:
        raise ValueError(f"scale must be in (0.0, 1.0], got {scale}")

    cfg = copy.deepcopy(cfg)
    cfg["scale"] = float(scale)

    root = Path(output_root) if output_root else PROJECT_ROOT
    cfg["resolved_paths"] = {
        key: str((root / rel).resolve()) for key, rel in cfg["paths"].items()
    }

    if scale < 1.0:
        _apply_scale(cfg, scale)

    _validate_base_math(cfg)
    return cfg


def _apply_scale(cfg: dict[str, Any], scale: float) -> None:
    """Scale base groups, source targets, hard negatives, and extensions consistently."""
    base = cfg["base_dataset"]
    sources = base["sources"]
    num_sources = len(sources)

    # Scale per-source target so total_records is divisible by num_sources
    orig_per_source = next(iter(sources.values()))["target_records"]
    scaled_per_source = max(100, int(round(orig_per_source * scale)))
    scaled_total = scaled_per_source * num_sources
    base["total_records"] = scaled_total
    for src_cfg in sources.values():
        src_cfg["target_records"] = scaled_per_source

    groups = base["patient_groups"]
    shared_records = 0
    for grp_name in ("group_a", "group_b", "group_c"):
        grp = groups[grp_name]
        scaled_patients = max(4, int(round(grp["patients"] * scale)))
        grp["patients"] = scaled_patients
        shared_records += scaled_patients * grp["sources_per_patient"]

    singleton_patients = scaled_total - shared_records
    if singleton_patients < 0:
        raise ValueError(
            f"Scale {scale} produced negative singletons ({singleton_patients})"
        )
    groups["singleton"]["patients"] = singleton_patients

    hn = cfg["hard_negatives"]
    for key in (
        "households_with_twins",
        "standalone_twin_pairs",
        "family_households_no_twins",
        "lookalike_pairs",
    ):
        hn[key] = max(2, int(round(hn[key] * scale)))

    ext = cfg["kickoff_extensions"]
    ext["source_e"]["total_records"] = max(
        50, int(round(ext["source_e"]["total_records"] * scale))
    )
    ext["late_batch"]["total_records"] = max(
        50, int(round(ext["late_batch"]["total_records"] * scale))
    )

    dp = cfg["evaluation_split"]["dev_pairs"]
    dp["random_negative_pairs"] = max(
        100, int(round(dp["random_negative_pairs"] * scale))
    )
    dp["max_hard_negative_pairs"] = max(
        50, int(round(dp["max_hard_negative_pairs"] * scale))
    )


def _validate_base_math(cfg: dict[str, Any]) -> None:
    """Assert that source record targets equal the sum of patient group appearances."""
    base = cfg["base_dataset"]
    source_sum = sum(s["target_records"] for s in base["sources"].values())
    if source_sum != base["total_records"]:
        raise ValueError(
            f"Source targets sum to {source_sum}, expected {base['total_records']}"
        )

    group_record_sum = sum(
        g["patients"] * g["sources_per_patient"]
        for g in base["patient_groups"].values()
    )
    if group_record_sum != base["total_records"]:
        raise ValueError(
            f"Group appearances sum to {group_record_sum}, expected {base['total_records']}"
        )

    tier_sum = sum(cfg["noise"]["tier_probabilities"].values())
    if not np.isclose(tier_sum, 1.0, atol=1e-6):
        raise ValueError(f"Noise tier probabilities must sum to 1.0, got {tier_sum}")
