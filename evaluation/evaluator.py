"""Separate development and sealed-test evaluation entrypoints.

Design guarantees:
  - Development evaluation (`evaluate_dev`) and sealed-test evaluation
    (`evaluate_sealed_test`) are explicitly separated.
  - Sealed-test evaluation ALWAYS reads ground truth exclusively through
    `EVAL_DB_USER` (`eval.v_sealed_test_ground_truth`) and returns strictly
    aggregate metrics (never exposing record-level labels or master_patient_id).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from db.connection import DBConfig
from evaluation.loader import (
    PredictionInput,
    load_dev_ground_truth_from_csv,
    load_dev_ground_truth_from_db,
    load_dev_pairs_from_csv,
    load_dev_pairs_from_db,
    load_predictions_from_csv,
    load_predictions_from_db,
    load_sealed_test_ground_truth_from_db,
    normalize_predictions,
)
from evaluation.metrics import PairwiseMetrics, compute_pairwise_f1


@dataclass(frozen=True)
class EvaluationReport:
    """Structured evaluation report containing aggregate pairwise metrics only."""

    split: str
    prediction_source: str
    ground_truth_source: str
    metrics: PairwiseMetrics
    dev_pair_diagnostics: dict[str, dict[str, int | float]] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "split": self.split,
            "prediction_source": self.prediction_source,
            "ground_truth_source": self.ground_truth_source,
            "metrics": self.metrics.to_dict(),
        }
        if self.dev_pair_diagnostics is not None:
            payload["dev_pair_diagnostics"] = self.dev_pair_diagnostics
        return payload

    def format_text(self) -> str:
        m = self.metrics
        lines = [
            f"=== Track E Evaluation Report ({self.split}) ===",
            f"Prediction source   : {self.prediction_source}",
            f"Ground truth source : {self.ground_truth_source}",
            f"Evaluated records   : {m.evaluated_records:,} "
            f"(missing={m.missing_records:,}, extra_ignored={m.extra_records_ignored:,})",
            f"Entities            : true={m.true_entities:,} | predicted={m.predicted_entities:,}",
            f"Pairs               : true={m.true_pairs:,} | predicted={m.predicted_pairs:,}",
            "----------------------------------------------",
            f"TP                  : {m.tp:,}",
            f"FP                  : {m.fp:,}",
            f"FN                  : {m.fn:,}",
            f"Precision           : {m.precision:.6f}",
            f"Recall              : {m.recall:.6f}",
            f"F1                  : {m.f1:.6f}",
        ]
        if self.dev_pair_diagnostics:
            lines.append("----------------------------------------------")
            lines.append("Dev-Pair Diagnostics (eval.dev_pairs):")
            for pair_type, stats in sorted(self.dev_pair_diagnostics.items()):
                lines.append(
                    f"  {pair_type:24s}: total={stats['total']:6,d} | "
                    f"correct={stats['correct']:6,d} | errors={stats['errors']:6,d} | "
                    f"acc={stats['accuracy']:.4f}"
                )
        return "\n".join(lines)


def _resolve_predictions(
    predictions: PredictionInput | None,
    predictions_csv: Path | str | None,
    run_id: str | None,
    cfg: DBConfig | None,
) -> tuple[dict[str, str], str]:
    provided = sum(x is not None for x in (predictions, predictions_csv, run_id))
    if provided != 1:
        raise ValueError(
            "Provide exactly one prediction source: `predictions`, `predictions_csv`, or `run_id`."
        )
    if predictions is not None:
        return normalize_predictions(predictions), "in_memory"
    if predictions_csv is not None:
        p = Path(predictions_csv)
        return load_predictions_from_csv(p), f"csv:{p}"
    assert run_id is not None
    return load_predictions_from_db(run_id, cfg=cfg), f"db:matching.record_entity_assignments(run_id={run_id})"


def _compute_dev_pair_diagnostics(
    predictions: dict[str, str],
    dev_pairs: list[tuple[str, str, int, str]],
) -> dict[str, dict[str, int | float]]:
    """Compute per-pair-type diagnostic counts on `eval.dev_pairs` (dev split ONLY)."""
    stats: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "correct": 0, "errors": 0})
    for r1, r2, true_label, pair_type in dev_pairs:
        p1 = predictions.get(r1, f"__MISSING_SINGLETON__::{r1}")
        p2 = predictions.get(r2, f"__MISSING_SINGLETON__::{r2}")
        pred_label = 1 if p1 == p2 else 0
        bucket = stats[pair_type]
        bucket["total"] += 1
        if pred_label == true_label:
            bucket["correct"] += 1
        else:
            bucket["errors"] += 1

    out: dict[str, dict[str, int | float]] = {}
    for pair_type, counts in sorted(stats.items()):
        tot = counts["total"]
        out[pair_type] = {
            "total": tot,
            "correct": counts["correct"],
            "errors": counts["errors"],
            "accuracy": (counts["correct"] / tot) if tot > 0 else 0.0,
        }
    return out


def evaluate_dev(
    *,
    predictions: PredictionInput | None = None,
    predictions_csv: Path | str | None = None,
    run_id: str | None = None,
    gt_source: str = "db",
    dev_gt_csv: Path | str | None = None,
    dev_pairs_csv: Path | str | None = None,
    missing_policy: str = "error",
    include_dev_pair_diagnostics: bool = False,
    cfg: DBConfig | None = None,
) -> EvaluationReport:
    """Evaluate predicted entity assignments against the development split ground truth."""
    pred_map, pred_src = _resolve_predictions(predictions, predictions_csv, run_id, cfg)

    if gt_source == "db":
        gt_map = load_dev_ground_truth_from_db(cfg=cfg)
        gt_src_label = "db:eval.v_dev_ground_truth (EVAL_DB_USER)"
    elif gt_source == "csv":
        gt_map = load_dev_ground_truth_from_csv(dev_gt_csv)
        gt_src_label = f"csv:{dev_gt_csv or 'dataset/splits/dev/ground_truth.csv'}"
    else:
        raise ValueError(f"Unsupported gt_source={gt_source!r}; expected 'db' or 'csv'.")

    metrics = compute_pairwise_f1(
        ground_truth=gt_map,
        predictions=pred_map,
        missing_policy=missing_policy,
    )

    diagnostics = None
    if include_dev_pair_diagnostics:
        dev_pairs = (
            load_dev_pairs_from_db(cfg=cfg)
            if gt_source == "db"
            else load_dev_pairs_from_csv(dev_pairs_csv)
        )
        diagnostics = _compute_dev_pair_diagnostics(pred_map, dev_pairs)

    return EvaluationReport(
        split="dev",
        prediction_source=pred_src,
        ground_truth_source=gt_src_label,
        metrics=metrics,
        dev_pair_diagnostics=diagnostics,
    )


def evaluate_sealed_test(
    *,
    predictions: PredictionInput | None = None,
    predictions_csv: Path | str | None = None,
    run_id: str | None = None,
    missing_policy: str = "error",
    cfg: DBConfig | None = None,
) -> EvaluationReport:
    """Evaluate predicted entity assignments against the sealed test split.

    Security guarantees:
      - Reads ground truth ONLY from PostgreSQL `eval.v_sealed_test_ground_truth`
        via `EVAL_DB_USER` (`connect_evaluator`). No CSV fallback is permitted.
      - Returns strictly aggregate metrics (TP, FP, FN, precision, recall, F1)
        with zero exposure of ground-truth IDs or per-record error breakdowns.
    """
    pred_map, pred_src = _resolve_predictions(predictions, predictions_csv, run_id, cfg)
    gt_map = load_sealed_test_ground_truth_from_db(cfg=cfg)

    metrics = compute_pairwise_f1(
        ground_truth=gt_map,
        predictions=pred_map,
        missing_policy=missing_policy,
    )

    return EvaluationReport(
        split="sealed_test",
        prediction_source=pred_src,
        ground_truth_source="db:eval.v_sealed_test_ground_truth (EVAL_DB_USER)",
        metrics=metrics,
        dev_pair_diagnostics=None,
    )
