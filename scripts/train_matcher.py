"""Stage 4 Training & Evaluation Script for Module 4: Patient Matching Classifier.

Trains Logistic Regression (baseline) and Random Forest classifiers strictly on
``dataset/splits/train/``, evaluates blocking recall, pairwise metrics, OOF
threshold validation, and end-to-end blocking+classifier metrics strictly on
``dataset/splits/dev/``, and persists the selected artifact.

Usage:
    python -m scripts.train_matcher
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import GroupKFold

from blocking import (
    DEFAULT_MAX_TRIGRAM_DF,
    STRATEGY_NAME_TRIGRAM,
    BlockingConfig,
    generate_candidate_pairs,
)
from classifier import (
    DEFAULT_ARTIFACT_PATH,
    FEATURE_NAMES,
    ModelArtifact,
    ModelType,
    build_logistic_regression_pipeline,
    build_random_forest_pipeline,
    evaluate_binary_predictions,
    evaluate_blocking_recall,
    evaluate_by_pair_type,
    extract_feature_matrix,
    ground_truth_to_map,
    make_created_timestamp,
    predict_probabilities,
    records_to_index,
    save_model_artifact,
    tune_decision_threshold,
)

DEFAULT_TRAIN_DIR = Path("dataset/splits/train")
DEFAULT_DEV_DIR = Path("dataset/splits/dev")
DEFAULT_COMPARISON_PATH = Path("artifacts/models/model_comparison.json")

_TRAIN_HASH_STRATEGIES = (
    "phonetic_surname_birth_year",
    "dob_first_initial",
    "phone_last_7",
    "sorted_name_tokens",
)


def _sample_random_negative_pairs(
    train_gt_map: dict[str, str],
    existing_pair_keys: set[tuple[str, str]],
    count: int,
    *,
    seed: int = 42,
) -> list[tuple[str, str, int]]:
    """Deterministically sample cross-entity negative pairs strictly inside train."""
    if count <= 0:
        return []
    rng = np.random.default_rng(seed)
    record_ids = sorted(train_gt_map.keys())
    n_records = len(record_ids)
    sampled: list[tuple[str, str, int]] = []
    seen = set(existing_pair_keys)

    max_attempts = count * 10
    attempts = 0
    while len(sampled) < count and attempts < max_attempts:
        attempts += 1
        i = int(rng.integers(0, n_records))
        j = int(rng.integers(0, n_records))
        if i == j:
            continue
        id1 = record_ids[i]
        id2 = record_ids[j]
        if train_gt_map[id1] == train_gt_map[id2]:
            continue
        pair_key = (id1, id2) if id1 < id2 else (id2, id1)
        if pair_key in seen:
            continue
        seen.add(pair_key)
        sampled.append((pair_key[0], pair_key[1], 0))
    return sampled


def _collect_aligned_train_pairs(
    train_records_df: pd.DataFrame,
    train_gt_map: dict[str, str],
    *,
    blocking_config: BlockingConfig,
    max_trigram_negatives: int,
    seed: int,
) -> tuple[list[tuple[str, str, int]], Any, dict[str, Any]]:
    """Run unified 5-strategy blocking on train and partition hash vs trigram-only pairs."""
    blocking_res = generate_candidate_pairs(train_records_df, config=blocking_config)
    blocking_metrics = evaluate_blocking_recall(blocking_res, train_gt_map)

    hash_pairs: list[tuple[str, str, int]] = []
    tri_pos: list[tuple[str, str, int]] = []
    tri_neg: list[tuple[str, str, int]] = []

    for pair in blocking_res.pairs:
        a, b = str(pair.record_id_1), str(pair.record_id_2)
        if a == b or a not in train_gt_map or b not in train_gt_map:
            continue
        id1, id2 = (a, b) if a < b else (b, a)
        label = 1 if train_gt_map[id1] == train_gt_map[id2] else 0
        if pair.strategies == (STRATEGY_NAME_TRIGRAM,):
            if label == 1:
                tri_pos.append((id1, id2, 1))
            else:
                tri_neg.append((id1, id2, 0))
        else:
            hash_pairs.append((id1, id2, label))

    rng = np.random.default_rng(seed)
    total_tri_neg = len(tri_neg)
    if max_trigram_negatives >= 0 and len(tri_neg) > max_trigram_negatives:
        sel = rng.choice(len(tri_neg), size=max_trigram_negatives, replace=False)
        tri_neg = [tri_neg[int(i)] for i in sorted(sel)]

    combined = hash_pairs + tri_pos + tri_neg
    stats = {
        "train_blocking_strategies": list(blocking_config.strategies),
        "max_trigram_df": blocking_config.max_trigram_df,
        "hash_or_multi_strategy_pairs": len(hash_pairs),
        "trigram_only_positives_kept": len(tri_pos),
        "trigram_only_negatives_total": total_tri_neg,
        "trigram_only_negatives_sampled": len(tri_neg),
    }
    return combined, blocking_metrics, stats


def _oof_group_threshold_validation(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    dev_pairs_df: pd.DataFrame,
    dev_gt_map: dict[str, str],
    *,
    n_splits: int = 5,
) -> dict[str, Any]:
    """Run entity-grouped k-fold OOF threshold validation on dev_pairs."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r1, r2 in zip(dev_pairs_df["record_id_1"], dev_pairs_df["record_id_2"]):
        e1, e2 = find(dev_gt_map[str(r1)]), find(dev_gt_map[str(r2)])
        if e1 != e2:
            parent[e2] = e1
    groups = np.array([find(dev_gt_map[str(r1)]) for r1 in dev_pairs_df["record_id_1"]])

    def best_f1_threshold(yt: np.ndarray, yp: np.ndarray) -> float:
        p, r, thr = precision_recall_curve(yt, yp)
        p, r = p[:-1], r[:-1]
        denom = p + r
        f1 = np.where(denom > 0, 2 * p * r / np.where(denom > 0, denom, 1.0), 0.0)
        return float(thr[int(np.argmax(f1))])

    gkf = GroupKFold(n_splits=n_splits)
    oof_preds = np.zeros_like(y_true)
    fold_thresholds: list[float] = []
    for tune_idx, eval_idx in gkf.split(y_true, y_true, groups):
        thr = best_f1_threshold(y_true[tune_idx], y_prob[tune_idx])
        fold_thresholds.append(thr)
        oof_preds[eval_idx] = (y_prob[eval_idx] >= thr).astype(np.int64)

    tp = int(np.sum((y_true == 1) & (oof_preds == 1)))
    fp = int(np.sum((y_true == 0) & (oof_preds == 1)))
    fn = int(np.sum((y_true == 1) & (oof_preds == 0)))
    tn = int(np.sum((y_true == 0) & (oof_preds == 0)))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "n_splits": n_splits,
        "fold_thresholds": fold_thresholds,
        "mean_threshold": float(np.mean(fold_thresholds)),
        "std_threshold": float(np.std(fold_thresholds)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def _evaluate_end_to_end_blocking_and_classifier(
    model: Any,
    dev_records_df: pd.DataFrame,
    dev_index: dict[str, Any],
    dev_gt_map: dict[str, str],
    threshold: float,
    *,
    blocking_config: BlockingConfig | None = None,
) -> dict[str, Any]:
    """Measure separated blocking recall, candidate-level metrics, and end-to-end F1."""
    res_h4 = generate_candidate_pairs(
        dev_records_df, config=BlockingConfig(strategies=_TRAIN_HASH_STRATEGIES)
    )
    res_all5 = generate_candidate_pairs(
        dev_records_df, config=blocking_config or BlockingConfig()
    )

    m_h4 = evaluate_blocking_recall(res_h4, dev_gt_map)
    m_all5 = evaluate_blocking_recall(res_all5, dev_gt_map)

    h4_pairs = {
        (str(p.record_id_1), str(p.record_id_2))
        if str(p.record_id_1) < str(p.record_id_2)
        else (str(p.record_id_2), str(p.record_id_1))
        for p in res_h4.pairs
    }
    all5_pairs = {
        (str(p.record_id_1), str(p.record_id_2))
        if str(p.record_id_1) < str(p.record_id_2)
        else (str(p.record_id_2), str(p.record_id_1))
        for p in res_all5.pairs
    }
    tri_only_pairs = sorted(all5_pairs - h4_pairs)
    all5_sorted = sorted(all5_pairs)
    h4_sorted = sorted(h4_pairs)

    def eval_pair_set(pair_list: list[tuple[str, str]]) -> dict[str, Any]:
        if not pair_list:
            return {}
        X_sub, _ = extract_feature_matrix(dev_index, pair_list)
        y_sub = np.array([1 if dev_gt_map[a] == dev_gt_map[b] else 0 for a, b in pair_list])
        probs_sub = predict_probabilities(model, X_sub)
        return evaluate_binary_predictions(y_sub, probs_sub, threshold=threshold).to_dict()

    h4_eval = eval_pair_set(h4_sorted)
    tri_eval = eval_pair_set(tri_only_pairs)
    all5_eval = eval_pair_set(all5_sorted)

    total_true_pairs = m_all5.total_true_pairs
    e2e_tp = int(all5_eval["tp"])
    e2e_fp = int(all5_eval["fp"])
    fn_blocking = int(m_all5.missed_true_pairs)
    fn_classifier = int(all5_eval["fn"])
    fn_total = fn_blocking + fn_classifier
    e2e_precision = e2e_tp / (e2e_tp + e2e_fp) if (e2e_tp + e2e_fp) > 0 else 0.0
    e2e_recall = e2e_tp / total_true_pairs if total_true_pairs > 0 else 0.0
    e2e_f1 = (
        2 * e2e_precision * e2e_recall / (e2e_precision + e2e_recall)
        if (e2e_precision + e2e_recall) > 0
        else 0.0
    )

    return {
        "blocking_recall_hash4": m_h4.to_dict(),
        "blocking_recall_all5": m_all5.to_dict(),
        "pairwise_among_candidates": {
            "hash4": h4_eval,
            "trigram_only_delta": tri_eval,
            "all5": all5_eval,
        },
        "end_to_end_all5_across_all_dev_true_pairs": {
            "total_true_pairs_denominator": total_true_pairs,
            "tp": e2e_tp,
            "fp": e2e_fp,
            "fn_blocking": fn_blocking,
            "fn_classifier": fn_classifier,
            "fn_total": fn_total,
            "precision": e2e_precision,
            "recall": e2e_recall,
            "f1": e2e_f1,
        },
    }


def _calibrate_band_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    decision_threshold: float,
) -> tuple[float, float]:
    """Derive conservative review and auto-match band thresholds from dev scores."""
    review_candidates = np.linspace(0.05, max(0.06, decision_threshold - 0.02), 40)
    review_threshold = min(0.45, max(0.20, decision_threshold * 0.6))
    for thr in reversed(review_candidates):
        m = evaluate_binary_predictions(y_true, y_prob, threshold=float(thr))
        if m.recall >= 0.98:
            review_threshold = float(thr)
            break

    auto_candidates = np.linspace(min(0.99, decision_threshold + 0.02), 0.995, 40)
    auto_match_threshold = max(0.95, min(0.99, decision_threshold + 0.15))
    for thr in auto_candidates:
        m = evaluate_binary_predictions(y_true, y_prob, threshold=float(thr))
        if m.precision >= 0.995 and m.tp > 0:
            auto_match_threshold = float(thr)
            break

    if review_threshold >= auto_match_threshold:
        review_threshold = max(0.1, round(decision_threshold * 0.6, 4))
        auto_match_threshold = min(0.99, max(review_threshold + 0.1, 0.95))

    return round(float(review_threshold), 4), round(float(auto_match_threshold), 4)


def run_training_and_evaluation(
    *,
    train_dir: Path = DEFAULT_TRAIN_DIR,
    dev_dir: Path = DEFAULT_DEV_DIR,
    artifact_path: Path = DEFAULT_ARTIFACT_PATH,
    comparison_path: Path = DEFAULT_COMPARISON_PATH,
    random_negatives: int = 20000,
    max_trigram_negatives: int = 50000,
    max_trigram_df: int | None = DEFAULT_MAX_TRIGRAM_DF,
    seed: int = 42,
    include_dev_blocking_recall: bool = True,
) -> dict[str, Any]:
    """Execute reproducible training, model comparison, threshold tuning, and persistence."""
    train_records_df = pd.read_csv(
        train_dir / "records.csv", dtype=str, keep_default_na=True
    )
    train_gt_df = pd.read_csv(
        train_dir / "ground_truth.csv", dtype=str, keep_default_na=True
    )
    train_index = records_to_index(train_records_df)
    train_gt_map = ground_truth_to_map(train_gt_df)

    train_blocking_cfg = BlockingConfig(max_trigram_df=max_trigram_df)
    blocked_train_pairs, train_blocking_metrics, blocking_partition_stats = (
        _collect_aligned_train_pairs(
            train_records_df,
            train_gt_map,
            blocking_config=train_blocking_cfg,
            max_trigram_negatives=max_trigram_negatives,
            seed=seed,
        )
    )

    existing_keys = {
        (id1, id2) if id1 < id2 else (id2, id1)
        for id1, id2, _ in blocked_train_pairs
    }
    extra_random_negatives = _sample_random_negative_pairs(
        train_gt_map, existing_keys, random_negatives, seed=seed
    )
    all_train_pairs = blocked_train_pairs + extra_random_negatives

    X_train, y_train = extract_feature_matrix(train_index, all_train_pairs)
    assert y_train is not None

    train_pos = int(np.sum(y_train == 1))
    train_neg = int(np.sum(y_train == 0))

    # Load development split strictly for evaluation and threshold validation.
    dev_records_df = pd.read_csv(
        dev_dir / "records.csv", dtype=str, keep_default_na=True
    )
    dev_gt_df = pd.read_csv(
        dev_dir / "ground_truth.csv", dtype=str, keep_default_na=True
    )
    dev_pairs_df = pd.read_csv(
        dev_dir / "dev_pairs.csv", dtype=str, keep_default_na=True
    )
    dev_index = records_to_index(dev_records_df)
    dev_gt_map = ground_truth_to_map(dev_gt_df)

    X_dev, y_dev = extract_feature_matrix(dev_index, dev_pairs_df)
    assert y_dev is not None
    dev_pair_types = [str(pt) for pt in dev_pairs_df["pair_type"].tolist()]

    candidates: dict[ModelType, Any] = {
        "logistic_regression": build_logistic_regression_pipeline(random_state=seed),
        "random_forest": build_random_forest_pipeline(random_state=seed),
    }

    comparison: dict[str, Any] = {}
    trained_models: dict[ModelType, tuple[Any, float, Any]] = {}

    for model_type, pipeline in candidates.items():
        pipeline.fit(X_train, y_train)
        dev_probs = predict_probabilities(pipeline, X_dev)
        default_metrics = evaluate_binary_predictions(y_dev, dev_probs, threshold=0.5)
        oof_validation = _oof_group_threshold_validation(
            y_dev, dev_probs, dev_pairs_df, dev_gt_map
        )
        best_threshold, tuned_metrics = tune_decision_threshold(y_dev, dev_probs)
        per_category = evaluate_by_pair_type(
            y_dev, dev_probs, dev_pair_types, threshold=best_threshold
        )

        comparison[model_type] = {
            "untuned_0_5": default_metrics.to_dict(),
            "oof_group_5fold_validation": oof_validation,
            "full_dev_tuned": tuned_metrics.to_dict(),
            "per_category_at_tuned_threshold": per_category,
        }
        trained_models[model_type] = (pipeline, best_threshold, tuned_metrics)

    selected_type: ModelType = max(
        trained_models.keys(),
        key=lambda m: (
            round(trained_models[m][2].f1, 12),
            round(trained_models[m][2].pr_auc, 12),
            round(trained_models[m][2].precision, 12),
        ),
    )
    selected_pipeline, selected_threshold, _selected_metrics = trained_models[selected_type]
    selected_dev_probs = predict_probabilities(selected_pipeline, X_dev)
    review_thr, auto_match_thr = _calibrate_band_thresholds(
        y_dev, selected_dev_probs, selected_threshold
    )

    dev_end_to_end: dict[str, Any] | None = None
    if include_dev_blocking_recall:
        dev_end_to_end = _evaluate_end_to_end_blocking_and_classifier(
            selected_pipeline,
            dev_records_df,
            dev_index,
            dev_gt_map,
            selected_threshold,
            blocking_config=train_blocking_cfg,
        )

    model_version = f"person2-{selected_type}-v3"
    artifact = ModelArtifact(
        model=selected_pipeline,
        model_type=selected_type,
        model_version=model_version,
        feature_names=FEATURE_NAMES,
        decision_threshold=selected_threshold,
        review_threshold=review_thr,
        auto_match_threshold=auto_match_thr,
        preprocessing_config={
            "imputer": "SimpleImputer(strategy='constant', fill_value=0.0)",
            "scaler": "StandardScaler()" if selected_type == "logistic_regression" else "none",
            "train_blocking_partition": blocking_partition_stats,
            "train_random_negatives": random_negatives,
            "seed": seed,
        },
        evaluation_metrics={
            "train_blocking_all5": train_blocking_metrics.to_dict(),
            "train_pair_counts": {
                "hash_or_multi_strategy_pairs": blocking_partition_stats[
                    "hash_or_multi_strategy_pairs"
                ],
                "trigram_only_positives_kept": blocking_partition_stats[
                    "trigram_only_positives_kept"
                ],
                "trigram_only_negatives_sampled": blocking_partition_stats[
                    "trigram_only_negatives_sampled"
                ],
                "random_negatives_added": len(extra_random_negatives),
                "total_pairs": len(all_train_pairs),
                "positives": train_pos,
                "negatives": train_neg,
            },
            "dev_end_to_end_separated": dev_end_to_end,
            "selected_model_dev": comparison[selected_type],
            "model_comparison": comparison,
        },
        created_at_utc=make_created_timestamp(),
    )

    saved_path = save_model_artifact(artifact, artifact_path)

    report = {
        "selected_model": selected_type,
        "model_version": model_version,
        "artifact_path": str(saved_path),
        "decision_threshold": selected_threshold,
        "review_threshold": review_thr,
        "auto_match_threshold": auto_match_thr,
        "train_blocking_all5": train_blocking_metrics.to_dict(),
        "train_blocking_partition": blocking_partition_stats,
        "train_pair_counts": artifact.evaluation_metrics["train_pair_counts"],
        "dev_end_to_end_separated": dev_end_to_end,
        "comparison": comparison,
    }
    comparison_path.parent.mkdir(parents=True, exist_ok=True)
    comparison_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train and evaluate Module 4 patient matching classifiers."
    )
    parser.add_argument("--train-dir", type=Path, default=DEFAULT_TRAIN_DIR)
    parser.add_argument("--dev-dir", type=Path, default=DEFAULT_DEV_DIR)
    parser.add_argument("--artifact-path", type=Path, default=DEFAULT_ARTIFACT_PATH)
    parser.add_argument("--comparison-path", type=Path, default=DEFAULT_COMPARISON_PATH)
    parser.add_argument("--random-negatives", type=int, default=20000)
    parser.add_argument("--max-trigram-negatives", type=int, default=50000)
    parser.add_argument("--max-trigram-df", type=int, default=DEFAULT_MAX_TRIGRAM_DF)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-dev-blocking", action="store_true")
    args = parser.parse_args(argv)

    report = run_training_and_evaluation(
        train_dir=args.train_dir,
        dev_dir=args.dev_dir,
        artifact_path=args.artifact_path,
        comparison_path=args.comparison_path,
        random_negatives=args.random_negatives,
        max_trigram_negatives=args.max_trigram_negatives,
        max_trigram_df=args.max_trigram_df,
        seed=args.seed,
        include_dev_blocking_recall=not args.skip_dev_blocking,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
