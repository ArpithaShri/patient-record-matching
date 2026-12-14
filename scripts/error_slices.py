"""Evaluate development predictions and summarize pairwise error slices.

This tool accepts predictions produced by the matching pipeline; it does not
generate, infer, or fabricate predictions. It reads only unsealed dev data.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from evaluation.evaluator import evaluate_dev
from evaluation.loader import load_dev_pairs_from_csv, load_predictions_from_csv
from evaluation.metrics import compute_pairwise_f1
from features import extract_pair_features


def _present(value: Any) -> bool:
    return value is not None and str(value).strip() != ""


def _metrics(rows: list[tuple[int, int]]) -> dict[str, int | float | None]:
    tp = sum(label == 1 and predicted == 1 for label, predicted in rows)
    fp = sum(label == 0 and predicted == 1 for label, predicted in rows)
    fn = sum(label == 1 and predicted == 0 for label, predicted in rows)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else (0.0 if precision == 0.0 or recall == 0.0 else None)
    )
    return {
        "sample_count": len(rows),
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def analyze_error_slices(
    predictions_csv: Path,
    *,
    dev_ground_truth_csv: Path,
    dev_pairs_csv: Path,
    dev_records_csv: Path,
    output_dir: Path,
    confidence_csv: Path | None = None,
    incremental_record_ids: Path | None = None,
    review_threshold: float = 0.65,
    auto_match_threshold: float = 0.95,
) -> dict[str, Any]:
    """Produce aggregate dev metrics and overlapping error-slice summaries."""
    if not 0 <= review_threshold < auto_match_threshold <= 1:
        raise ValueError("thresholds must satisfy 0 <= review < auto_match <= 1")
    predictions = load_predictions_from_csv(predictions_csv)
    report = evaluate_dev(
        predictions_csv=predictions_csv,
        gt_source="csv",
        dev_gt_csv=dev_ground_truth_csv,
        dev_pairs_csv=dev_pairs_csv,
        missing_policy="singleton",
        include_dev_pair_diagnostics=True,
    )
    ground_truth = pd.read_csv(dev_ground_truth_csv, dtype=str, keep_default_na=False)
    truth_map = dict(zip(ground_truth.source_record_id, ground_truth.master_patient_id))
    pairs = load_dev_pairs_from_csv(dev_pairs_csv)
    records_frame = pd.read_csv(dev_records_csv, dtype=str, keep_default_na=False)
    records = records_frame.set_index("source_record_id", drop=False).to_dict("index")
    scores: dict[tuple[str, str], float] = {}
    if confidence_csv:
        score_frame = pd.read_csv(confidence_csv, dtype=str, keep_default_na=False)
        required = {"record_id_1", "record_id_2", "score"}
        if not required.issubset(score_frame.columns):
            raise ValueError(f"confidence CSV requires columns {sorted(required)}")
        scores = {
            (str(row.record_id_1), str(row.record_id_2)): float(row.score)
            for row in score_frame.itertuples(index=False)
        }

    buckets: dict[str, list[tuple[int, int]]] = defaultdict(list)
    all_rows: list[tuple[int, int]] = []
    for record_1_id, record_2_id, label, pair_type in pairs:
        predicted = int(
            predictions.get(record_1_id, f"__MISSING__{record_1_id}")
            == predictions.get(record_2_id, f"__MISSING__{record_2_id}")
        )
        outcome = (label, predicted)
        all_rows.append(outcome)
        left, right = records.get(record_1_id, {}), records.get(record_2_id, {})
        feature = extract_pair_features(left, right) if left and right else {}
        slices: dict[str, bool] = {
            f"pair_type:{pair_type}": True,
            "source_pair:" + "|".join(sorted((
                str(left.get("source_system", "missing") or "missing"),
                str(right.get("source_system", "missing") or "missing"),
            ))): True,
            "missing:name": bool(feature.get("name_missing_either", 0)),
            "missing:dob": bool(feature.get("dob_missing_either", 0)),
            "missing:phone": bool(feature.get("phone_missing_either", 0)),
            "missing:address": bool(feature.get("address_missing_either", 0)),
            "missing:insurance": bool(feature.get("insurance_missing_either", 0)),
            "name:low_similarity(<0.8)": float(feature.get("name_jaro_winkler", 0)) < 0.8,
            "name:initial_or_order_variation": bool(
                feature.get("name_initial_compatible", 0)
                or feature.get("name_first_last_swapped", 0)
            ),
            "dob:discrepancy": bool(
                not feature.get("dob_exact_match", 0)
                and not feature.get("dob_missing_either", 0)
            ),
            "dob:day_month_or_ambiguous": bool(
                feature.get("dob_day_month_swapped_match", 0)
                or feature.get("dob_ambiguous_either", 0)
            ),
            "phone:discrepancy": bool(
                not feature.get("phone_exact_match", 0)
                and not feature.get("phone_missing_either", 0)
            ),
            "address:variation": bool(
                float(feature.get("address_similarity", 1)) < 1
                and not feature.get("address_missing_either", 0)
            ),
            "insurance:partial_or_masked": bool(feature.get("insurance_partial_either", 0)),
            "insurance:visible_discrepancy": bool(
                float(feature.get("insurance_visible_similarity", 1)) < 1
                and not feature.get("insurance_missing_either", 0)
            ),
        }
        canonical_pair = (record_1_id, record_2_id)
        reverse_pair = (record_2_id, record_1_id)
        score = scores.get(canonical_pair, scores.get(reverse_pair))
        if score is not None:
            slices[
                f"confidence:{'low' if score < review_threshold else 'review' if score < auto_match_threshold else 'high'}"
            ] = True
        for slice_name, included in slices.items():
            if included:
                buckets[slice_name].append(outcome)

    pair_metrics = _metrics(all_rows)
    overall_entities = compute_pairwise_f1(truth_map, predictions, missing_policy="singleton")
    slice_rows = [
        {"slice": name, **_metrics(bucket)} for name, bucket in sorted(buckets.items())
    ]
    result: dict[str, Any] = {
        "split": "dev",
        "predictions": str(predictions_csv),
        "confidence_thresholds": {
            "review": review_threshold,
            "auto_match": auto_match_threshold,
            "calibrated": False,
        },
        "aggregate_pairwise_metrics": overall_entities.to_dict(),
        "dev_pair_metrics": pair_metrics,
        "evaluator_report": report.to_dict(),
        "slices": slice_rows,
        "availability": {
            "confidence_bands": "provided" if confidence_csv else "unavailable: no pair score CSV provided",
            "incremental_records": "provided but not linkable to labeled dev pairs" if incremental_record_ids else "unavailable: no incremental record list provided",
        },
    }
    if incremental_record_ids:
        result["incremental_record_ids"] = incremental_record_ids.read_text(encoding="utf-8").splitlines()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "error_slices.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    pd.DataFrame(slice_rows, columns=["slice", "sample_count", "true_positive", "false_positive", "false_negative", "precision", "recall", "f1"]).to_csv(output_dir / "error_slices.csv", index=False)
    summary = [report.format_text(), "", "Dev pair error slices:"]
    summary.extend(
        f"{row['slice']}: n={row['sample_count']} FP={row['false_positive']} FN={row['false_negative']} F1={row['f1']}"
        for row in slice_rows
    )
    summary.extend(["", "Availability:", *[f"{k}: {v}" for k, v in result["availability"].items()]])
    (output_dir / "error_slices.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True, help="CSV: source_record_id,predicted_entity_id")
    parser.add_argument("--dev-ground-truth", type=Path, default=Path("dataset/splits/dev/ground_truth.csv"))
    parser.add_argument("--dev-pairs", type=Path, default=Path("dataset/splits/dev/dev_pairs.csv"))
    parser.add_argument("--dev-records", type=Path, default=Path("dataset/splits/dev/records.csv"))
    parser.add_argument("--confidence", type=Path, help="Optional pair score CSV (record_id_1,record_id_2,score)")
    parser.add_argument("--review-threshold", type=float, default=0.65)
    parser.add_argument("--auto-match-threshold", type=float, default=0.95)
    parser.add_argument("--incremental-record-ids", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/error_slices"))
    args = parser.parse_args()
    result = analyze_error_slices(
        args.predictions,
        dev_ground_truth_csv=args.dev_ground_truth,
        dev_pairs_csv=args.dev_pairs,
        dev_records_csv=args.dev_records,
        output_dir=args.output_dir,
        confidence_csv=args.confidence,
        incremental_record_ids=args.incremental_record_ids,
        review_threshold=args.review_threshold,
        auto_match_threshold=args.auto_match_threshold,
    )
    print(json.dumps(result["dev_pair_metrics"], indent=2))


if __name__ == "__main__":
    main()
