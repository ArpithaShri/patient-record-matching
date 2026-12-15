"""Command-line runner for Module 5 Incremental Patient Entity Linking.

Supports running an incremental batch against a seeded reference index or a
persisted :class:`entity_index.EntityIndex` state file, optionally computing
development entity-level Precision / Recall / F1 via :mod:`evaluation.metrics`.

Note on model artifacts:
    Model artifacts under ``artifacts/models/`` are gitignored. Generate the
    default artifact before running incremental linking with::

        python -m scripts.train_matcher

Example (development-split simulation & evaluation):
    python -m scripts.run_incremental_linking --dev-simulation
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from classifier import DEFAULT_ARTIFACT_PATH, ground_truth_to_map
from entity_index import EntityIndex
from evaluation.metrics import compute_pairwise_f1
from incremental_linker import IncrementalLinker, LinkDecision

DEFAULT_DEV_RECORDS = Path("dataset/splits/dev/records.csv")
DEFAULT_DEV_GT = Path("dataset/splits/dev/ground_truth.csv")
DEFAULT_REPORT_PATH = Path("artifacts/incremental_linking_report.json")


def _assert_not_sealed_path(path: Path | str | None, label: str) -> None:
    if path is None:
        return
    parts = {part.lower() for part in Path(path).parts}
    if "test_sealed" in parts or (
        "splits" in parts and "test" in parts
    ):
        raise ValueError(
            f"Refusing to access sealed/test path for {label}: {path}. "
            "Module 5 must use development or user batch data only."
        )


def run_dev_incremental_simulation(
    *,
    dev_records_path: Path = DEFAULT_DEV_RECORDS,
    dev_gt_path: Path = DEFAULT_DEV_GT,
    artifact_path: Path = DEFAULT_ARTIFACT_PATH,
    seed_fraction: float = 0.70,
    max_batch_records: int | None = None,
    batch_id: str = "dev_incremental_sim_01",
    output_report_path: Path | None = None,
) -> dict[str, Any]:
    """Simulate chronological incremental entity linking on ``dataset/splits/dev/``.

    Seeds ``EntityIndex`` with the earlier ``seed_fraction`` records per record
    date (preserving existing ``master_patient_id`` for seeded records) and
    processes the remaining records as an incremental incoming batch.
    """
    _assert_not_sealed_path(dev_records_path, "dev_records_path")
    _assert_not_sealed_path(dev_gt_path, "dev_gt_path")
    if not (0.1 <= seed_fraction <= 0.95):
        raise ValueError("seed_fraction must be between 0.1 and 0.95.")

    records_df = pd.read_csv(dev_records_path, dtype=str, keep_default_na=True)
    gt_df = pd.read_csv(dev_gt_path, dtype=str, keep_default_na=True)
    gt_map = ground_truth_to_map(gt_df)

    parsed_dates = pd.to_datetime(records_df["record_date"], errors="coerce")
    records_df = records_df.assign(_parsed_date=parsed_dates).sort_values(
        ["_parsed_date", "source_record_id"], kind="mergesort"
    ).drop(columns=["_parsed_date"])

    split_idx = round(len(records_df) * seed_fraction)
    seed_df = records_df.iloc[:split_idx].reset_index(drop=True)
    batch_df = records_df.iloc[split_idx:].reset_index(drop=True)
    if max_batch_records is not None and max_batch_records > 0:
        batch_df = batch_df.iloc[:max_batch_records].reset_index(drop=True)

    seed_entities = {
        str(rid): gt_map[str(rid)] for rid in seed_df["source_record_id"].tolist()
    }
    index = EntityIndex.from_records(seed_df, entity_map=seed_entities)
    linker = IncrementalLinker.from_artifact(index, artifact_path=artifact_path)

    batch_result = linker.process_batch(batch_df, batch_id=batch_id)

    # Evaluate combined assignments cleanly with singleton fallback for MANUAL_REVIEW records
    # so unresolved records do not falsely collapse together.
    predictions_with_singletons = dict(index.assignments)
    resolved_only_pred = dict(index.assignments)
    resolved_only_gt = {rid: gt_map[rid] for rid in resolved_only_pred}

    all_batch_and_seed_gt = {
        str(rid): gt_map[str(rid)]
        for rid in (
            seed_df["source_record_id"].tolist()
            + batch_df["source_record_id"].tolist()
        )
    }
    for res in batch_result.results:
        if res.decision is LinkDecision.MANUAL_REVIEW:
            predictions_with_singletons[res.source_record_id] = (
                f"__REVIEW_SINGLETON__::{res.source_record_id}"
            )

    full_metrics = compute_pairwise_f1(
        all_batch_and_seed_gt, predictions_with_singletons
    )
    auto_resolved_metrics = compute_pairwise_f1(
        resolved_only_gt, resolved_only_pred
    )

    # Breakdown of incoming records that truly belonged to an existing seeded entity vs new entity
    seeded_entity_set = set(seed_entities.values())
    existing_true = sum(
        1
        for rid in batch_df["source_record_id"].tolist()
        if gt_map[str(rid)] in seeded_entity_set
    )
    new_true = len(batch_df) - existing_true

    summary: dict[str, Any] = {
        "seed_records": len(seed_df),
        "seed_entities": len(seeded_entity_set),
        "batch_records": len(batch_df),
        "ground_truth_existing_entity_records": existing_true,
        "ground_truth_new_entity_records": new_true,
        "batch_summary": {
            "batch_id": batch_result.batch_id,
            "status": batch_result.status,
            "model_version": batch_result.model_version,
            "auto_linked_count": batch_result.auto_linked_count,
            "manual_review_count": batch_result.manual_review_count,
            "new_entity_count": batch_result.new_entity_count,
            "avg_candidates_per_record": round(batch_result.avg_candidates_per_record, 4),
            "total_retrieval_ms": round(batch_result.total_retrieval_ms, 2),
            "total_scoring_ms": round(batch_result.total_scoring_ms, 2),
            "total_elapsed_ms": round(batch_result.total_elapsed_ms, 2),
        },
        "entity_metrics_all_with_review_singleton": full_metrics.to_dict(),
        "entity_metrics_resolved_only": auto_resolved_metrics.to_dict(),
    }
    if output_report_path is not None:
        output_report_path.parent.mkdir(parents=True, exist_ok=True)
        output_report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_cli_batch(
    *,
    batch_csv: Path,
    batch_id: str,
    artifact_path: Path = DEFAULT_ARTIFACT_PATH,
    reference_records_csv: Path | None = None,
    reference_entities_csv: Path | None = None,
    state_path: Path | None = None,
    output_predictions_csv: Path | None = None,
    output_report_path: Path | None = None,
) -> dict[str, Any]:
    """Load/initialize EntityIndex, process ``batch_csv``, save state and outputs."""
    _assert_not_sealed_path(batch_csv, "batch_csv")
    _assert_not_sealed_path(reference_records_csv, "reference_records_csv")
    _assert_not_sealed_path(reference_entities_csv, "reference_entities_csv")

    if state_path is not None and state_path.exists():
        index = EntityIndex.load_state(state_path)
    elif reference_records_csv is not None:
        ref_df = pd.read_csv(reference_records_csv, dtype=str, keep_default_na=True)
        entity_map: dict[str, str] | None = None
        if reference_entities_csv is not None:
            ent_df = pd.read_csv(reference_entities_csv, dtype=str, keep_default_na=True)
            col_ent = (
                "predicted_entity_id"
                if "predicted_entity_id" in ent_df.columns
                else "master_patient_id"
            )
            entity_map = {
                str(r["source_record_id"]): str(r[col_ent])
                for r in ent_df.to_dict(orient="records")
            }
        index = EntityIndex.from_records(ref_df, entity_map=entity_map)
    else:
        index = EntityIndex()

    linker = IncrementalLinker.from_artifact(index, artifact_path=artifact_path)
    batch_df = pd.read_csv(batch_csv, dtype=str, keep_default_na=True)
    result = linker.process_batch(
        batch_df, batch_id=batch_id, state_path=state_path
    )

    if output_predictions_csv is not None:
        index.write_predictions_csv(output_predictions_csv)

    report = result.to_dict()
    if output_report_path is not None:
        output_report_path.parent.mkdir(parents=True, exist_ok=True)
        output_report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Module 5: Incremental Patient Entity Linking Runner."
    )
    parser.add_argument("--dev-simulation", action="store_true")
    parser.add_argument("--seed-fraction", type=float, default=0.70)
    parser.add_argument("--max-batch-records", type=int, default=None)
    parser.add_argument("--batch-csv", type=Path, default=None)
    parser.add_argument("--batch-id", type=str, default="incremental_batch_01")
    parser.add_argument("--reference-records", type=Path, default=None)
    parser.add_argument("--reference-entities", type=Path, default=None)
    parser.add_argument("--artifact-path", type=Path, default=DEFAULT_ARTIFACT_PATH)
    parser.add_argument("--state-path", type=Path, default=None)
    parser.add_argument("--output-predictions", type=Path, default=None)
    parser.add_argument("--output-report", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.dev_simulation:
        report = run_dev_incremental_simulation(
            artifact_path=args.artifact_path,
            seed_fraction=args.seed_fraction,
            max_batch_records=args.max_batch_records,
            batch_id=args.batch_id,
            output_report_path=args.output_report,
        )
    elif args.batch_csv is not None:
        report = run_cli_batch(
            batch_csv=args.batch_csv,
            batch_id=args.batch_id,
            artifact_path=args.artifact_path,
            reference_records_csv=args.reference_records,
            reference_entities_csv=args.reference_entities,
            state_path=args.state_path,
            output_predictions_csv=args.output_predictions,
            output_report_path=args.output_report,
        )
    else:
        parser.error("Provide either --dev-simulation or --batch-csv.")

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
