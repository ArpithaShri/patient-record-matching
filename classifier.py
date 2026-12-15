"""Module 4: Patient Matching Classifier.

Provides reproducible training-pair construction, Logistic Regression and
Random Forest binary pair classifiers, threshold tuning, per-category
hard-negative evaluation, and versioned model artifact persistence.

Strict data-separation guarantees:
- Training uses only the training split records and ground-truth labels.
- Model comparison and threshold tuning use only the development split.
- Sealed test data is never accessed by this module.
- ``source_record_id`` and ``master_patient_id`` are never used as features;
  only the 34 numeric features in :data:`features.FEATURE_NAMES` are used.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from blocking import BlockingConfig, BlockingResult, generate_candidate_pairs
from features import FEATURE_NAMES, FeatureConfig, extract_pair_features

__all__ = [
    "DEFAULT_ARTIFACT_PATH",
    "FEATURE_NAMES",
    "BlockingRecallMetrics",
    "ModelArtifact",
    "PairwiseClassificationMetrics",
    "build_labelled_pairs_from_blocking",
    "build_logistic_regression_pipeline",
    "build_random_forest_pipeline",
    "classify_pair",
    "evaluate_binary_predictions",
    "evaluate_blocking_recall",
    "evaluate_by_pair_type",
    "extract_feature_matrix",
    "load_model_artifact",
    "predict_pair_score",
    "predict_probabilities",
    "records_to_index",
    "save_model_artifact",
    "tune_decision_threshold",
]

DEFAULT_ARTIFACT_PATH = Path("artifacts/models/patient_matcher_model.joblib")

ModelType = Literal["logistic_regression", "random_forest"]

# Expected 34 features in exact canonical order from features.py.
EXPECTED_FEATURE_COUNT = 34
assert len(FEATURE_NAMES) == EXPECTED_FEATURE_COUNT


@dataclass(frozen=True)
class BlockingRecallMetrics:
    """Independent evaluation of blocking recall prior to classification."""

    total_records: int
    total_true_pairs: int
    candidate_pairs_count: int
    retrieved_true_pairs: int
    missed_true_pairs: int
    blocking_recall: float
    reduction_ratio: float
    strategy_pair_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PairwiseClassificationMetrics:
    """Binary classification metrics on labelled candidate pairs."""

    threshold: float
    precision: float
    recall: float
    f1: float
    accuracy: float
    pr_auc: float
    roc_auc: float | None
    tp: int
    fp: int
    fn: int
    tn: int
    total_pairs: int
    positive_count: int
    negative_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ModelArtifact:
    """Versioned trained classifier bundle with preprocessing and threshold metadata."""

    model: Pipeline
    model_type: ModelType
    model_version: str
    feature_names: tuple[str, ...]
    decision_threshold: float
    review_threshold: float
    auto_match_threshold: float
    preprocessing_config: dict[str, Any]
    evaluation_metrics: dict[str, Any]
    created_at_utc: str

    def __post_init__(self) -> None:
        if tuple(self.feature_names) != FEATURE_NAMES:
            raise ValueError(
                "feature_names must match features.FEATURE_NAMES in exact order."
            )
        if not self.model_version or not self.model_version.strip():
            raise ValueError("model_version must be a non-empty string.")
        if not (0.0 < self.decision_threshold < 1.0):
            raise ValueError("decision_threshold must be in (0.0, 1.0).")
        if not (0.0 <= self.review_threshold < self.auto_match_threshold <= 1.0):
            raise ValueError(
                "Thresholds must satisfy 0.0 <= review_threshold < auto_match_threshold <= 1.0."
            )


def records_to_index(
    records: Iterable[Mapping[str, Any]] | pd.DataFrame,
    *,
    id_column: str = "source_record_id",
) -> dict[str, Mapping[str, Any]]:
    """Index patient records by ``source_record_id`` while preserving missing values."""
    if isinstance(records, pd.DataFrame):
        # Replace pandas NA/NaN cleanly with None so normalise.py handles missingness uniformly.
        cleaned = records.where(pd.notna(records), None)
        row_iter: Iterable[Mapping[str, Any]] = cleaned.to_dict(orient="records")
    elif isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be a DataFrame or iterable of record mappings.")
    else:
        row_iter = records

    index: dict[str, Mapping[str, Any]] = {}
    for idx, rec in enumerate(row_iter):
        if not isinstance(rec, Mapping):
            raise TypeError(
                f"Each record must be a mapping, got {type(rec).__name__} at index {idx}."
            )
        if id_column not in rec or rec[id_column] is None:
            raise KeyError(
                f"Record at index {idx} is missing required identifier {id_column!r}."
            )
        rec_id = str(rec[id_column]).strip()
        if not rec_id:
            raise ValueError(
                f"Record at index {idx} has blank {id_column!r}."
            )
        if rec_id in index:
            raise ValueError(f"Duplicate {id_column!r} encountered: {rec_id!r}.")
        index[rec_id] = rec
    return index


def ground_truth_to_map(
    ground_truth: Iterable[Mapping[str, Any]] | pd.DataFrame,
    *,
    id_column: str = "source_record_id",
    entity_column: str = "master_patient_id",
) -> dict[str, str]:
    """Build a ``source_record_id -> master_patient_id`` mapping."""
    if isinstance(ground_truth, pd.DataFrame):
        row_iter: Iterable[Mapping[str, Any]] = ground_truth.to_dict(orient="records")
    else:
        row_iter = ground_truth

    gt_map: dict[str, str] = {}
    for idx, row in enumerate(row_iter):
        if id_column not in row or entity_column not in row:
            raise KeyError(
                f"Ground-truth row at index {idx} must include {id_column!r} and {entity_column!r}."
            )
        rid = str(row[id_column]).strip()
        eid = str(row[entity_column]).strip()
        if not rid or not eid:
            raise ValueError(f"Empty identifier in ground truth at index {idx}.")
        gt_map[rid] = eid
    return gt_map


def evaluate_blocking_recall(
    blocking_result: BlockingResult,
    ground_truth_map: Mapping[str, str],
) -> BlockingRecallMetrics:
    """Measure independent blocking recall against ground-truth entity clusters."""
    cluster_sizes = Counter(ground_truth_map.values())
    total_true_pairs = sum(n * (n - 1) // 2 for n in cluster_sizes.values() if n >= 2)

    retrieved_true_pairs = 0
    for pair in blocking_result.pairs:
        id1 = str(pair.record_id_1)
        id2 = str(pair.record_id_2)
        if id1 not in ground_truth_map or id2 not in ground_truth_map:
            raise KeyError(
                f"Candidate pair ({id1!r}, {id2!r}) missing from ground_truth_map."
            )
        if ground_truth_map[id1] == ground_truth_map[id2]:
            retrieved_true_pairs += 1

    missed = total_true_pairs - retrieved_true_pairs
    recall = retrieved_true_pairs / total_true_pairs if total_true_pairs > 0 else 0.0
    return BlockingRecallMetrics(
        total_records=blocking_result.total_records,
        total_true_pairs=total_true_pairs,
        candidate_pairs_count=blocking_result.unique_pairs_count,
        retrieved_true_pairs=retrieved_true_pairs,
        missed_true_pairs=missed,
        blocking_recall=recall,
        reduction_ratio=blocking_result.reduction_ratio,
        strategy_pair_counts=dict(blocking_result.strategy_pair_counts),
    )


def build_labelled_pairs_from_blocking(
    records: Iterable[Mapping[str, Any]] | pd.DataFrame,
    ground_truth: Iterable[Mapping[str, Any]] | pd.DataFrame,
    *,
    blocking_config: BlockingConfig | None = None,
) -> tuple[list[tuple[str, str, int]], BlockingResult, BlockingRecallMetrics]:
    """Generate candidate pairs via :mod:`blocking` and label them from ground truth.

    Ground-truth entity IDs are used strictly to assign binary pair labels
    (``1`` if same ``master_patient_id``, else ``0``) and are never exposed as
    predictive features.
    """
    gt_map = ground_truth_to_map(ground_truth)
    blocking_result = generate_candidate_pairs(records, config=blocking_config)
    recall_metrics = evaluate_blocking_recall(blocking_result, gt_map)

    labelled_pairs: list[tuple[str, str, int]] = []
    for pair in blocking_result.pairs:
        id1 = str(pair.record_id_1)
        id2 = str(pair.record_id_2)
        label = 1 if gt_map[id1] == gt_map[id2] else 0
        labelled_pairs.append((id1, id2, label))

    return labelled_pairs, blocking_result, recall_metrics


def extract_feature_matrix(
    records_index: Mapping[str, Mapping[str, Any]],
    pairs: Sequence[tuple[str, str]] | Sequence[tuple[str, str, int]] | pd.DataFrame,
    *,
    feature_config: FeatureConfig | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Extract the 34 ordered similarity features for labelled or unlabelled pairs.

    Returns:
        ``(X, y)`` where ``X`` is a ``float64`` array of shape
        ``(n_pairs, 34)`` ordered by :data:`features.FEATURE_NAMES`, and ``y`` is
        an ``int64`` label array when labels are present (otherwise ``None``).
    """
    cfg = feature_config or FeatureConfig()

    pair_ids: list[tuple[str, str]] = []
    labels: list[int] = []
    has_labels = False

    if isinstance(pairs, pd.DataFrame):
        if "record_id_1" not in pairs.columns or "record_id_2" not in pairs.columns:
            raise KeyError("pairs DataFrame must contain 'record_id_1' and 'record_id_2'.")
        has_labels = "label" in pairs.columns
        if has_labels:
            for r1, r2, lbl in zip(
                pairs["record_id_1"], pairs["record_id_2"], pairs["label"]
            ):
                pair_ids.append((str(r1), str(r2)))
                labels.append(int(lbl))
        else:
            for r1, r2 in zip(pairs["record_id_1"], pairs["record_id_2"]):
                pair_ids.append((str(r1), str(r2)))
    else:
        for idx, item in enumerate(pairs):
            if len(item) == 3:
                if idx == 0:
                    has_labels = True
                elif not has_labels:
                    raise ValueError("Inconsistent pair tuple lengths.")
                r1, r2, lbl = item  # type: ignore[misc]
                pair_ids.append((str(r1), str(r2)))
                labels.append(int(lbl))
            elif len(item) == 2:
                if has_labels:
                    raise ValueError("Inconsistent pair tuple lengths.")
                r1, r2 = item  # type: ignore[misc]
                pair_ids.append((str(r1), str(r2)))
            else:
                raise ValueError(
                    f"Each pair entry must have length 2 or 3, got {len(item)} at index {idx}."
                )

    n_rows = len(pair_ids)
    X = np.empty((n_rows, EXPECTED_FEATURE_COUNT), dtype=np.float64)
    for idx, (id1, id2) in enumerate(pair_ids):
        if id1 not in records_index:
            raise KeyError(f"Unknown record_id_1 {id1!r} at pair index {idx}.")
        if id2 not in records_index:
            raise KeyError(f"Unknown record_id_2 {id2!r} at pair index {idx}.")
        feat_dict = extract_pair_features(
            records_index[id1], records_index[id2], config=cfg
        )
        X[idx] = [float(feat_dict[name]) for name in FEATURE_NAMES]

    y = np.asarray(labels, dtype=np.int64) if has_labels else None
    return X, y


def build_logistic_regression_pipeline(
    *,
    random_state: int = 42,
    max_iter: int = 1000,
    C: float = 1.0,
) -> Pipeline:
    """Create the baseline Logistic Regression classifier pipeline."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=max_iter,
                    C=C,
                    random_state=random_state,
                ),
            ),
        ]
    )


def build_random_forest_pipeline(
    *,
    random_state: int = 42,
    n_estimators: int = 200,
    max_depth: int | None = 16,
    min_samples_leaf: int = 2,
    n_jobs: int = 1,
) -> Pipeline:
    """Create the Random Forest comparison classifier pipeline."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    class_weight="balanced_subsample",
                    random_state=random_state,
                    n_jobs=n_jobs,
                ),
            ),
        ]
    )


def _validate_feature_array(X: np.ndarray) -> np.ndarray:
    """Ensure feature matrix has exact width 34 matching FEATURE_NAMES."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Expected feature matrix of shape (N, {EXPECTED_FEATURE_COUNT}), got {arr.shape}."
        )
    return arr


def predict_probabilities(model: Pipeline, X: np.ndarray) -> np.ndarray:
    """Return predicted positive-class probabilities in ``[0.0, 1.0]``."""
    arr = _validate_feature_array(X)
    if arr.shape[0] == 0:
        return np.empty((0,), dtype=np.float64)
    proba = model.predict_proba(arr)
    if proba.shape[1] == 2:
        probs = proba[:, 1]
    else:
        classes = list(model.classes_)
        pos_idx = classes.index(1) if 1 in classes else 0
        probs = proba[:, pos_idx] if 1 in classes else np.zeros(arr.shape[0], dtype=np.float64)
    return np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)


def evaluate_binary_predictions(
    y_true: np.ndarray | Sequence[int],
    y_prob: np.ndarray | Sequence[float],
    *,
    threshold: float = 0.5,
) -> PairwiseClassificationMetrics:
    """Compute precision, recall, F1, confusion matrix, PR-AUC, and ROC-AUC."""
    if not (0.0 <= threshold <= 1.0):
        raise ValueError("threshold must be in [0.0, 1.0].")
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    if yt.shape != yp.shape or yt.ndim != 1 or yt.size == 0:
        raise ValueError("y_true and y_prob must be non-empty 1D arrays of matching length.")

    y_pred = (yp >= threshold).astype(np.int64)
    tn, fp, fn, tp = (
        int(v) for v in confusion_matrix(yt, y_pred, labels=[0, 1]).ravel()
    )

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        (2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0.0
        else 0.0
    )
    accuracy = (tp + tn) / len(yt)
    positives = int(np.sum(yt == 1))
    negatives = int(np.sum(yt == 0))

    pr_auc = float(average_precision_score(yt, yp)) if positives > 0 else 0.0
    roc_auc = (
        float(roc_auc_score(yt, yp)) if (positives > 0 and negatives > 0) else None
    )

    return PairwiseClassificationMetrics(
        threshold=float(threshold),
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        accuracy=float(accuracy),
        pr_auc=pr_auc,
        roc_auc=roc_auc,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        total_pairs=len(yt),
        positive_count=positives,
        negative_count=negatives,
    )


def tune_decision_threshold(
    y_true: np.ndarray | Sequence[int],
    y_prob: np.ndarray | Sequence[float],
    *,
    min_precision: float = 0.0,
    grid_steps: int = 199,
) -> tuple[float, PairwiseClassificationMetrics]:
    """Select the binary probability threshold maximizing F1 on development data.

    Evaluates thresholds along the empirical precision-recall curve as well as
    a uniform grid in ``(0.0, 1.0)`` (never optimizing accuracy alone).
    """
    if not (0.0 <= min_precision <= 1.0):
        raise ValueError("min_precision must be in [0.0, 1.0].")
    if grid_steps < 10:
        raise ValueError("grid_steps must be at least 10.")

    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    if yt.shape != yp.shape or yt.ndim != 1 or yt.size == 0:
        raise ValueError("y_true and y_prob must be non-empty 1D arrays of matching length.")

    _, _, pr_thresholds = precision_recall_curve(yt, yp)
    grid = np.linspace(0.05, 0.99, grid_steps)
    candidates = np.unique(
        np.clip(np.concatenate([grid, pr_thresholds]), 0.01, 0.999)
    )

    best_threshold: float | None = None
    best_metrics: PairwiseClassificationMetrics | None = None
    best_key: tuple[float, float, float] = (-1.0, -1.0, -1.0)

    for thr in candidates:
        metrics = evaluate_binary_predictions(yt, yp, threshold=float(thr))
        if metrics.precision < min_precision:
            continue
        # Maximize F1, breaking ties toward higher precision, then higher threshold.
        score_key = (round(metrics.f1, 12), round(metrics.precision, 12), float(thr))
        if score_key > best_key:
            best_key = score_key
            best_threshold = float(thr)
            best_metrics = metrics

    if best_metrics is None or best_threshold is None:
        # Fallback if min_precision cannot be satisfied at any threshold.
        fallback_metrics = evaluate_binary_predictions(yt, yp, threshold=0.5)
        return 0.5, fallback_metrics

    return best_threshold, best_metrics


def evaluate_by_pair_type(
    y_true: np.ndarray | Sequence[int],
    y_prob: np.ndarray | Sequence[float],
    pair_types: Sequence[str],
    *,
    threshold: float = 0.5,
) -> dict[str, dict[str, Any]]:
    """Report per-category counts, false positives, and precision/recall.

    For negative categories (e.g. ``random_negative``, ``hard_negative_family``,
    ``hard_negative_lookalike``, ``hard_negative_twin``), reports category
    ``false_positives``, ``false_positive_rate``, and ``precision``/``recall``
    measured when combining the positive ``match`` class against that specific
    negative slice (``vs_match_precision``, ``vs_match_recall``).
    """
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    if len(pair_types) != len(yt):
        raise ValueError("pair_types length must match y_true length.")

    y_pred = (yp >= threshold).astype(np.int64)
    match_mask = yt == 1
    match_tp = int(np.sum(match_mask & (y_pred == 1)))
    match_fn = int(np.sum(match_mask & (y_pred == 0)))
    match_total = int(np.sum(match_mask))

    results: dict[str, dict[str, Any]] = {}
    unique_types = sorted({str(pt) for pt in pair_types})
    pt_arr = np.asarray([str(pt) for pt in pair_types])

    for pt in unique_types:
        mask = pt_arr == pt
        sub_y = yt[mask]
        sub_pred = y_pred[mask]
        total = int(np.sum(mask))
        tp = int(np.sum((sub_y == 1) & (sub_pred == 1)))
        fp = int(np.sum((sub_y == 0) & (sub_pred == 1)))
        fn = int(np.sum((sub_y == 1) & (sub_pred == 0)))
        tn = int(np.sum((sub_y == 0) & (sub_pred == 0)))
        neg_total = int(np.sum(sub_y == 0))
        pos_total = int(np.sum(sub_y == 1))

        entry: dict[str, Any] = {
            "total": total,
            "positives": pos_total,
            "negatives": neg_total,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": (tp / (tp + fp)) if (tp + fp) > 0 else None,
            "recall": (tp / (tp + fn)) if (tp + fn) > 0 else None,
            "false_positive_rate": (fp / neg_total) if neg_total > 0 else None,
        }
        if neg_total > 0 and pos_total == 0 and match_total > 0:
            # Pairwise precision/recall evaluating matches against this specific negative slice.
            entry["vs_match_precision"] = (
                match_tp / (match_tp + fp) if (match_tp + fp) > 0 else 0.0
            )
            entry["vs_match_recall"] = (
                match_tp / (match_tp + match_fn) if (match_tp + match_fn) > 0 else 0.0
            )
        results[pt] = entry
    return results


def save_model_artifact(
    artifact: ModelArtifact,
    path: Path | str = DEFAULT_ARTIFACT_PATH,
) -> Path:
    """Persist a trained :class:`ModelArtifact` and a JSON metadata summary."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, target)

    metadata_path = target.with_suffix(".metadata.json")
    metadata = {
        "model_type": artifact.model_type,
        "model_version": artifact.model_version,
        "feature_names": list(artifact.feature_names),
        "decision_threshold": artifact.decision_threshold,
        "review_threshold": artifact.review_threshold,
        "auto_match_threshold": artifact.auto_match_threshold,
        "preprocessing_config": artifact.preprocessing_config,
        "evaluation_metrics": artifact.evaluation_metrics,
        "created_at_utc": artifact.created_at_utc,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return target


def load_model_artifact(path: Path | str = DEFAULT_ARTIFACT_PATH) -> ModelArtifact:
    """Load and validate a persisted :class:`ModelArtifact` from disk."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Model artifact not found: {target}")
    loaded = joblib.load(target)
    if not isinstance(loaded, ModelArtifact):
        raise TypeError(
            f"Loaded object must be a ModelArtifact, got {type(loaded).__name__}."
        )
    if tuple(loaded.feature_names) != FEATURE_NAMES:
        raise ValueError(
            "Loaded artifact feature_names do not match current features.FEATURE_NAMES."
        )
    return loaded


def predict_pair_score(
    artifact: ModelArtifact,
    record_1: Mapping[str, Any],
    record_2: Mapping[str, Any],
    *,
    feature_config: FeatureConfig | None = None,
) -> tuple[float, dict[str, float | int]]:
    """Extract the 34 similarity features and return ``(match_probability, features)``."""
    feat_dict = extract_pair_features(record_1, record_2, config=feature_config)
    vec = np.array(
        [[float(feat_dict[name]) for name in artifact.feature_names]],
        dtype=np.float64,
    )
    prob = float(predict_probabilities(artifact.model, vec)[0])
    if not math.isfinite(prob):
        raise ValueError("Classifier produced a non-finite probability.")
    return prob, feat_dict


def classify_pair(
    artifact: ModelArtifact,
    record_1: Mapping[str, Any],
    record_2: Mapping[str, Any],
    *,
    feature_config: FeatureConfig | None = None,
) -> dict[str, Any]:
    """Score a record pair and assign binary match + three-band disposition."""
    score, feat_dict = predict_pair_score(
        artifact, record_1, record_2, feature_config=feature_config
    )
    if score >= artifact.auto_match_threshold:
        band = "auto_match"
    elif score >= artifact.review_threshold:
        band = "review"
    else:
        band = "no_match"
    return {
        "score": score,
        "is_match": score >= artifact.decision_threshold,
        "band": band,
        "decision_threshold": artifact.decision_threshold,
        "model_version": artifact.model_version,
        "features": feat_dict,
    }


def make_created_timestamp() -> str:
    """Return an ISO-8601 UTC timestamp string for artifact metadata."""
    return datetime.now(UTC).isoformat()
