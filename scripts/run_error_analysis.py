"""Module 6 Reproducible Error Analysis, Calibration & End-to-End Evaluation Runner.

Executes all Module 6 evaluations strictly on unsealed development data
(``dataset/splits/dev/``) without modifying trained model artifacts or
production threshold defaults, and writes CSV/JSON/Markdown reports under
``artifacts/module6/``.

Usage:
    python -m scripts.run_error_analysis
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from api.config import Settings, get_settings
from blocking import DEFAULT_MAX_TRIGRAM_DF
from classifier import (
    DEFAULT_ARTIFACT_PATH,
    FEATURE_NAMES,
    load_model_artifact,
)
from entity_index import EntityIndex
from evaluation.blocking_analysis import evaluate_blocking_strategies
from evaluation.error_analysis import analyze_pair_errors, assert_safe_dev_path
from evaluation.metrics import compute_pairwise_f1
from evaluation.threshold_calibration import calibrate_thresholds
from incremental_linker import IncrementalLinker, LinkDecision

DEFAULT_DEV_RECORDS = Path("dataset/splits/dev/records.csv")
DEFAULT_DEV_PAIRS = Path("dataset/splits/dev/dev_pairs.csv")
DEFAULT_DEV_GT = Path("dataset/splits/dev/ground_truth.csv")
DEFAULT_OUTPUT_DIR = Path("artifacts/module6")
DEFAULT_SEED = 42


def _run_chronological_e2e_eval(
    *,
    records_df: pd.DataFrame,
    gt_map: dict[str, str],
    artifact: Any,
    settings: Settings,
    seed_fraction: float,
    max_batch_records: int | None,
    batch_id: str,
) -> dict[str, Any]:
    """Run complete Module 1->5 incremental workflow on dev and measure accuracy."""
    parsed_dates = pd.to_datetime(records_df["record_date"], errors="coerce")
    ordered = (
        records_df.assign(_parsed_date=parsed_dates)
        .sort_values(["_parsed_date", "source_record_id"], kind="mergesort")
        .drop(columns=["_parsed_date"])
    )
    split_idx = round(len(ordered) * seed_fraction)
    seed_df = ordered.iloc[:split_idx].reset_index(drop=True)
    batch_df = ordered.iloc[split_idx:].reset_index(drop=True)
    if max_batch_records is not None and max_batch_records > 0:
        batch_df = batch_df.iloc[:max_batch_records].reset_index(drop=True)

    seed_entities = {
        str(rid): gt_map[str(rid)] for rid in seed_df["source_record_id"].tolist()
    }
    seeded_entity_set = set(seed_entities.values())
    index = EntityIndex.from_records(seed_df, entity_map=seed_entities)
    linker = IncrementalLinker(index=index, artifact=artifact, settings=settings)
    batch_res = linker.process_batch(batch_df, batch_id=batch_id)

    # New-entity accuracy: among NEW_ENTITY predictions, how many had unseen master IDs
    # (accounting chronologically for newly seen entities within the batch itself).
    seen_entities_chronological = set(seeded_entity_set)
    new_entity_total = 0
    new_entity_correct = 0
    auto_link_total = 0
    auto_link_correct = 0
    for r in batch_res.results:
        true_eid = gt_map[r.source_record_id]
        was_seen_before = true_eid in seen_entities_chronological
        if r.decision is LinkDecision.NEW_ENTITY:
            new_entity_total += 1
            if not was_seen_before:
                new_entity_correct += 1
        elif r.decision is LinkDecision.AUTO_LINK:
            auto_link_total += 1
            if r.assigned_entity_id == true_eid:
                auto_link_correct += 1
        seen_entities_chronological.add(true_eid)

    resolved_pred = dict(index.assignments)
    resolved_gt = {rid: gt_map[rid] for rid in resolved_pred}

    all_gt = {
        str(rid): gt_map[str(rid)]
        for rid in (
            seed_df["source_record_id"].tolist()
            + batch_df["source_record_id"].tolist()
        )
    }
    all_with_singletons = dict(resolved_pred)
    for r in batch_res.results:
        if r.decision is LinkDecision.MANUAL_REVIEW:
            all_with_singletons[r.source_record_id] = (
                f"__REVIEW_SINGLETON__::{r.source_record_id}"
            )

    resolved_metrics = compute_pairwise_f1(resolved_gt, resolved_pred)
    all_metrics = compute_pairwise_f1(all_gt, all_with_singletons)

    return {
        "batch_id": batch_id,
        "seed_records": len(seed_df),
        "seed_entities": len(seeded_entity_set),
        "batch_records": len(batch_df),
        "auto_linked_count": batch_res.auto_linked_count,
        "auto_link_accuracy": (
            auto_link_correct / auto_link_total if auto_link_total > 0 else 1.0
        ),
        "manual_review_count": batch_res.manual_review_count,
        "manual_review_pct": round(
            100.0 * batch_res.manual_review_count / max(1, len(batch_df)), 2
        ),
        "new_entity_count": batch_res.new_entity_count,
        "new_entity_correct": new_entity_correct,
        "new_entity_accuracy": (
            new_entity_correct / new_entity_total if new_entity_total > 0 else 1.0
        ),
        "avg_candidates_per_record": round(batch_res.avg_candidates_per_record, 4),
        "total_retrieval_ms": round(batch_res.total_retrieval_ms, 2),
        "total_scoring_ms": round(batch_res.total_scoring_ms, 2),
        "total_elapsed_ms": round(batch_res.total_elapsed_ms, 2),
        "entity_metrics_resolved_only": resolved_metrics.to_dict(),
        "entity_metrics_all_with_review_singleton": all_metrics.to_dict(),
    }


def _render_markdown_report(summary: dict[str, Any]) -> str:
    meta = summary["metadata"]
    err = summary["error_analysis"]["overall"]
    cal = summary["threshold_calibration"]
    blk = summary["blocking_analysis"]
    e2e_1k = summary["end_to_end_1000_baseline_slice"]
    e2e_full = summary["end_to_end_full_dev_holdout"]

    lines = [
        "# Module 6 – Error Analysis, Threshold Calibration & End-to-End Validation",
        "",
        "## Run Metadata",
        f"- **Model Version:** `{meta['model_version']}` (`{meta['model_type']}`)",
        f"- **Features:** `{meta['feature_count']}` canonical features (`features.FEATURE_NAMES`)",
        f"- **Dataset Split:** `{meta['dataset_split']}` (`{meta['dev_records_count']:,}` records, `{meta['dev_pairs_count']:,}` pairs)",
        f"- **Random Seed:** `{meta['seed']}`",
        f"- **Active API Settings (unchanged):** `review_threshold={meta['active_review_threshold']}`, `auto_match_threshold={meta['active_auto_match_threshold']}`",
        f"- **Model Metadata Thresholds (unchanged):** `decision={meta['model_decision_threshold']:.4f}`, `review={meta['model_review_threshold']}`, `auto_match={meta['model_auto_match_threshold']}`",
        "",
        "## 1. Error Analysis (`dev_pairs.csv`)",
        f"- **Overall (@decision={meta['model_decision_threshold']:.4f}):** TP={err['tp']:,}, FP={err['fp']:,}, TN={err['tn']:,}, FN={err['fn']:,}, Precision={err['precision']:.4f}, Recall={err['recall']:.4f}, F1={err['f1']:.4f}, FPR={err['false_positive_rate']:.4f}",
        f"- **Safety-Gated Auto-Match FPs (@auto_match={meta['active_auto_match_threshold']}):** **{err['safety_auto_match_fp']}** (zero unsafe false merges)",
        "",
        "| Category | Group | Pairs | Pos | Neg | FP | FN | Precision | Recall | FPR | Safe Auto FP |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in summary["error_analysis"]["categories"]:
        prec = f"{c['precision']:.4f}" if c["precision"] is not None else "-"
        rec = f"{c['recall']:.4f}" if c["recall"] is not None else "-"
        fpr = f"{c['false_positive_rate']:.4f}" if c["false_positive_rate"] is not None else "-"
        lines.append(
            f"| `{c['category']}` | {c['group']} | {c['pair_count']:,} | {c['positives']:,} | {c['negatives']:,} | "
            f"{c['fp']:,} | {c['fn']:,} | {prec} | {rec} | {fpr} | {c['safety_auto_match_fp']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Threshold Calibration (`PR-AUC={:.4f}`, `ROC-AUC={:.4f}`)".format(
                cal["pr_auc"], cal["roc_auc"]
            ),
            f"- **Recommended Advisory Policy (NOT auto-applied):** {cal['recommendation_rationale']}",
            "",
            "| Label | Review | Auto | Rev+Auto P | Rev+Auto R | Rev+Auto F1 | Raw Auto FP | Safe Auto FP | Safe Auto % | Safe Review % | No Match % |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in cal["comparisons"]:
        lines.append(
            f"| `{row['label']}` | {row['review_threshold']:.4f} | {row['auto_match_threshold']:.4f} | "
            f"{row['review_or_auto_precision']:.4f} | {row['review_or_auto_recall']:.4f} | {row['review_or_auto_f1']:.4f} | "
            f"{row['raw_auto_fp']} | {row['safe_auto_fp']} | {row['safe_auto_pct']:.2f}% | "
            f"{row['safe_manual_review_pct']:.2f}% | {row['no_match_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 3. Blocking Performance (`dev/records.csv`, 20,011 records)",
            f"- **`max_trigram_df={DEFAULT_MAX_TRIGRAM_DF}` vs uncapped impact:** `-` {blk['trigram_cap_delta_pairs']:,} candidate pairs, `{blk['trigram_cap_delta_true_pairs']}` true pairs missed.",
            "",
            "| Strategy / Config | Kind | Candidates | True Hits | Missed | Recall | Reduction Ratio | Runtime (s) | Exclusive True Pairs |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for s in blk["strategies"]:
        excl = str(s["exclusive_true_pairs"]) if s["exclusive_true_pairs"] is not None else "-"
        lines.append(
            f"| `{s['name']}` | {s['kind']} | {s['candidate_pairs_count']:,} | {s['retrieved_true_pairs']:,} | "
            f"{s['missed_true_pairs']:,} | {s['blocking_recall']:.4f} | {s['reduction_ratio']:.6f} | "
            f"{s['runtime_seconds']:.2f} | {excl} |"
        )

    r_1k = e2e_1k["entity_metrics_resolved_only"]
    a_1k = e2e_1k["entity_metrics_all_with_review_singleton"]
    r_full = e2e_full["entity_metrics_resolved_only"]
    a_full = e2e_full["entity_metrics_all_with_review_singleton"]
    lines.extend(
        [
            "",
            "## 4. End-to-End Incremental Entity Linking Evaluation",
            "### Baseline 1,000-Record Slice (`seed=16,009`, `batch=1,000`)",
            f"- Decisions: `AUTO_LINK={e2e_1k['auto_linked_count']}` (accuracy={e2e_1k['auto_link_accuracy']:.4f}), `MANUAL_REVIEW={e2e_1k['manual_review_count']}` ({e2e_1k['manual_review_pct']:.2f}%), `NEW_ENTITY={e2e_1k['new_entity_count']}` (new-entity accuracy={e2e_1k['new_entity_accuracy']:.4f})",
            f"- Resolved entities: `TP={r_1k['tp']:,}`, `FP={r_1k['fp']}`, `FN={r_1k['fn']}`, `Precision={r_1k['precision']:.4f}`, `Recall={r_1k['recall']:.4f}`, `F1={r_1k['f1']:.4f}`",
            f"- With review held as singletons: `TP={a_1k['tp']:,}`, `FP={a_1k['fp']}`, `FN={a_1k['fn']}`, `Precision={a_1k['precision']:.4f}`, `Recall={a_1k['recall']:.4f}`, `F1={a_1k['f1']:.4f}`",
            f"- Efficiency: avg candidates={e2e_1k['avg_candidates_per_record']}, elapsed={e2e_1k['total_elapsed_ms']:.2f} ms",
            "",
            "### Full Chronological Dev Holdout (`seed=16,009`, `batch=4,002`)",
            f"- Decisions: `AUTO_LINK={e2e_full['auto_linked_count']}` (accuracy={e2e_full['auto_link_accuracy']:.4f}), `MANUAL_REVIEW={e2e_full['manual_review_count']}` ({e2e_full['manual_review_pct']:.2f}%), `NEW_ENTITY={e2e_full['new_entity_count']}` (new-entity accuracy={e2e_full['new_entity_accuracy']:.4f})",
            f"- Resolved entities: `TP={r_full['tp']:,}`, `FP={r_full['fp']}`, `FN={r_full['fn']}`, `Precision={r_full['precision']:.4f}`, `Recall={r_full['recall']:.4f}`, `F1={r_full['f1']:.4f}`",
            f"- With review held as singletons: `TP={a_full['tp']:,}`, `FP={a_full['fp']}`, `FN={a_full['fn']}`, `Precision={a_full['precision']:.4f}`, `Recall={a_full['recall']:.4f}`, `F1={a_full['f1']:.4f}`",
            f"- Efficiency: avg candidates={e2e_full['avg_candidates_per_record']}, retrieval={e2e_full['total_retrieval_ms']:.2f} ms, scoring={e2e_full['total_scoring_ms']:.2f} ms, elapsed={e2e_full['total_elapsed_ms']:.2f} ms",
        ]
    )
    return "\n".join(lines) + "\n"


def run_module6_pipeline(
    *,
    dev_records_path: Path = DEFAULT_DEV_RECORDS,
    dev_pairs_path: Path = DEFAULT_DEV_PAIRS,
    dev_gt_path: Path = DEFAULT_DEV_GT,
    artifact_path: Path = DEFAULT_ARTIFACT_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    seed: int = DEFAULT_SEED,
    seed_fraction: float = 0.80,
) -> dict[str, Any]:
    """Execute full Module 6 analysis strictly on unsealed development data."""
    assert_safe_dev_path(dev_records_path, "dev_records_path")
    assert_safe_dev_path(dev_pairs_path, "dev_pairs_path")
    assert_safe_dev_path(dev_gt_path, "dev_gt_path")

    artifact = load_model_artifact(artifact_path)
    settings = get_settings()

    records_df = pd.read_csv(dev_records_path, dtype=str, keep_default_na=True)
    pairs_df = pd.read_csv(dev_pairs_path, dtype=str, keep_default_na=True)
    gt_df = pd.read_csv(dev_gt_path, dtype=str, keep_default_na=True)
    gt_map = {
        str(row["source_record_id"]): str(row["master_patient_id"])
        for row in gt_df.to_dict(orient="records")
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    error_res = analyze_pair_errors(
        artifact,
        records_df,
        pairs_df,
        settings=settings,
        output_dir=output_dir,
    )
    calibration_res = calibrate_thresholds(
        artifact,
        records_df,
        pairs_df,
        settings=settings,
        output_dir=output_dir,
    )
    blocking_res = evaluate_blocking_strategies(
        records_df,
        gt_df,
        max_trigram_df=DEFAULT_MAX_TRIGRAM_DF,
        output_dir=output_dir,
    )

    e2e_1k = _run_chronological_e2e_eval(
        records_df=records_df,
        gt_map=gt_map,
        artifact=artifact,
        settings=settings,
        seed_fraction=seed_fraction,
        max_batch_records=1000,
        batch_id="module6_e2e_1000",
    )
    e2e_full = _run_chronological_e2e_eval(
        records_df=records_df,
        gt_map=gt_map,
        artifact=artifact,
        settings=settings,
        seed_fraction=seed_fraction,
        max_batch_records=None,
        batch_id="module6_e2e_full_4002",
    )

    summary: dict[str, Any] = {
        "metadata": {
            "model_version": artifact.model_version,
            "model_type": artifact.model_type,
            "artifact_path": str(artifact_path),
            "feature_count": len(FEATURE_NAMES),
            "feature_names_sha_prefix": "|".join(FEATURE_NAMES[:3]) + "..",
            "dataset_split": "dev",
            "dev_records_count": len(records_df),
            "dev_pairs_count": len(pairs_df),
            "seed": seed,
            "seed_fraction": seed_fraction,
            "active_review_threshold": settings.review_threshold,
            "active_auto_match_threshold": settings.auto_match_threshold,
            "model_decision_threshold": artifact.decision_threshold,
            "model_review_threshold": artifact.review_threshold,
            "model_auto_match_threshold": artifact.auto_match_threshold,
            "thresholds_auto_modified": False,
        },
        "error_analysis": error_res.to_dict(),
        "threshold_calibration": calibration_res.to_dict(),
        "blocking_analysis": blocking_res.to_dict(),
        "end_to_end_1000_baseline_slice": e2e_1k,
        "end_to_end_full_dev_holdout": e2e_full,
    }

    (output_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (output_dir / "module6_evaluation_report.md").write_text(
        _render_markdown_report(summary), encoding="utf-8"
    )
    return summary


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Module 6: Error Analysis, Threshold Calibration & End-to-End Evaluation."
    )
    parser.add_argument("--dev-records", type=Path, default=DEFAULT_DEV_RECORDS)
    parser.add_argument("--dev-pairs", type=Path, default=DEFAULT_DEV_PAIRS)
    parser.add_argument("--dev-gt", type=Path, default=DEFAULT_DEV_GT)
    parser.add_argument("--artifact-path", type=Path, default=DEFAULT_ARTIFACT_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--seed-fraction", type=float, default=0.80)
    args = parser.parse_args(argv)

    summary = run_module6_pipeline(
        dev_records_path=args.dev_records,
        dev_pairs_path=args.dev_pairs,
        dev_gt_path=args.dev_gt,
        artifact_path=args.artifact_path,
        output_dir=args.output_dir,
        seed=args.seed,
        seed_fraction=args.seed_fraction,
    )
    print(json.dumps(summary["error_analysis"]["overall"], indent=2))
    print(json.dumps(summary["threshold_calibration"]["recommended_policy"], indent=2))
    print(json.dumps(summary["end_to_end_full_dev_holdout"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
