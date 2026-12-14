"""Exact O(N) pairwise precision, recall, and F1 computation for entity resolution.

Compares predicted entity assignments (source_record_id -> predicted_entity_id)
against ground-truth identities (source_record_id -> master_patient_id) over the
set of unordered record pairs {r1, r2} (r1 != r2).

Uses exact contingency-table combinatorics C(k, 2) = k*(k-1)//2 so evaluation runs
in O(N) time and O(N) memory even if a degenerate model collapses all records into
a single predicted cluster.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Mapping


def _comb2(k: int) -> int:
    """Return exact integer number of unordered pairs C(k, 2)."""
    return (k * (k - 1)) // 2 if k >= 2 else 0


@dataclass(frozen=True)
class PairwiseMetrics:
    """Exact pairwise entity-resolution evaluation metrics."""

    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    predicted_pairs: int
    true_pairs: int
    evaluated_records: int
    true_entities: int
    predicted_entities: int
    missing_records: int = 0
    extra_records_ignored: int = 0

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


def compute_pairwise_f1(
    ground_truth: Mapping[str, str],
    predictions: Mapping[str, str],
    missing_policy: str = "error",
) -> PairwiseMetrics:
    """Compute exact pairwise TP, FP, FN, precision, recall, and F1.

    Args:
        ground_truth: Mapping of source_record_id -> master_patient_id for the
            target evaluation split.
        predictions: Mapping of source_record_id -> predicted_entity_id produced
            by the matching module. Extra record IDs outside `ground_truth` are
            ignored (and counted in `extra_records_ignored`).
        missing_policy: How to handle target split records absent from `predictions`:
            - "error" (default): raise ValueError so partial predictions cannot
              silently distort evaluation scores.
            - "singleton": assign each missing record its own unique singleton
              predicted entity ID (properly penalizes recall via FN).

    Returns:
        PairwiseMetrics with exact integer TP/FP/FN and float precision/recall/F1.
        Zero-division convention: precision=0.0 when TP+FP==0, recall=0.0 when
        TP+FN==0, f1=0.0 when precision+recall==0.
    """
    if missing_policy not in ("error", "singleton"):
        raise ValueError(
            f"Unsupported missing_policy={missing_policy!r}; expected 'error' or 'singleton'."
        )

    if not ground_truth:
        raise ValueError("ground_truth mapping is empty; cannot compute evaluation metrics.")

    gt_ids = set(ground_truth.keys())
    pred_ids = set(predictions.keys())

    missing_ids = sorted(gt_ids - pred_ids)
    extra_count = len(pred_ids - gt_ids)

    if missing_ids and missing_policy == "error":
        sample = missing_ids[:5]
        raise ValueError(
            f"Predictions are missing {len(missing_ids):,} record(s) from the evaluation split "
            f"(sample IDs: {sample}). Supply predictions for all {len(gt_ids):,} split records "
            "or pass missing_policy='singleton'."
        )

    # Validate non-empty ground-truth and predicted entity IDs while accumulating counts
    true_cluster_sizes: Counter[str] = Counter()
    pred_cluster_sizes: Counter[str] = Counter()
    joint_cluster_sizes: Counter[tuple[str, str]] = Counter()

    for rid, true_eid in ground_truth.items():
        if not rid or not str(rid).strip():
            raise ValueError("Ground truth contains an empty source_record_id.")
        if true_eid is None or not str(true_eid).strip():
            raise ValueError(f"Ground truth contains an empty master_patient_id for '{rid}'.")
        t_id = str(true_eid).strip()

        if rid in predictions:
            raw_pred = predictions[rid]
            if raw_pred is None or not str(raw_pred).strip():
                raise ValueError(
                    f"Predictions contain an empty predicted_entity_id for '{rid}'."
                )
            p_id = str(raw_pred).strip()
        else:
            # missing_policy == "singleton": unique synthetic entity ID guaranteed not to collide
            p_id = f"__MISSING_SINGLETON__::{rid}"

        true_cluster_sizes[t_id] += 1
        pred_cluster_sizes[p_id] += 1
        joint_cluster_sizes[(t_id, p_id)] += 1

    true_pairs = sum(_comb2(c) for c in true_cluster_sizes.values())
    predicted_pairs = sum(_comb2(c) for c in pred_cluster_sizes.values())
    tp = sum(_comb2(c) for c in joint_cluster_sizes.values())
    fp = predicted_pairs - tp
    fn = true_pairs - tp

    precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return PairwiseMetrics(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        predicted_pairs=predicted_pairs,
        true_pairs=true_pairs,
        evaluated_records=len(ground_truth),
        true_entities=len(true_cluster_sizes),
        predicted_entities=len(pred_cluster_sizes),
        missing_records=len(missing_ids),
        extra_records_ignored=extra_count,
    )
