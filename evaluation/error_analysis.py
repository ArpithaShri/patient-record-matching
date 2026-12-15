"""Systematic error analysis for Module 4/5 Patient Record Matching.

Evaluates a persisted :class:`classifier.ModelArtifact` on unsealed development
candidate pairs (``dataset/splits/dev/``), decomposes overall TP/FP/TN/FN and
hard-negative/feature-slice error rates, and exports privacy-safe CSV reports
containing only synthetic record IDs and derived numeric/boolean evidence.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from api.config import Settings, get_settings
from api.services.feature_evidence import adapt_feature_evidence
from api.services.reason_codes import assess_safety, generate_reasons
from api.services.score_bands import classify_score
from classifier import (
    FEATURE_NAMES,
    ModelArtifact,
    extract_feature_matrix,
    predict_probabilities,
    records_to_index,
)

__all__ = [
    "CategoryErrorMetrics",
    "ErrorAnalysisResult",
    "analyze_pair_errors",
    "assert_safe_dev_path",
]

_HIGH_NAME_SIM_THRESHOLD = 0.85

# Derived numeric evidence columns safe to include in exported error-analysis CSVs
# (never includes raw demographic strings or ground-truth entity identifiers).
_CSV_FEATURE_COLUMNS: tuple[str, ...] = (
    "name_jaro_winkler",
    "name_edit_similarity",
    "name_token_sort_similarity",
    "name_phonetic_surname_match",
    "name_first_last_swapped",
    "name_initial_compatible",
    "name_missing_either",
    "dob_exact_match",
    "dob_day_month_swapped_match",
    "dob_one_day_diff",
    "dob_ambiguous_either",
    "dob_missing_either",
    "phone_exact_match",
    "phone_last_7_match",
    "phone_missing_either",
    "address_similarity",
    "address_exact_match",
    "address_missing_either",
    "insurance_visible_similarity",
    "insurance_partial_either",
    "insurance_exact_visible_match",
    "insurance_full_exact_match",
    "insurance_missing_either",
    "gender_agree",
    "gender_disagree",
    "gender_missing_either",
    "same_source_system",
)


def assert_safe_dev_path(path: Path | str, label: str = "path") -> None:
    """Reject any path targeting sealed or test splits to prevent leakage."""
    parts = {part.lower() for part in Path(path).parts}
    if "test_sealed" in parts or ("splits" in parts and "test" in parts):
        raise ValueError(
            f"Refusing to access sealed/test dataset path for {label}: {path}. "
            "Error analysis is restricted to unsealed development data."
        )


@dataclass(frozen=True)
class CategoryErrorMetrics:
    """Pairwise error breakdown for one pair_type or feature slice."""

    category: str
    group: str
    pair_count: int
    positives: int
    negatives: int
    tp: int
    fp: int
    tn: int
    fn: int
    precision: float | None
    recall: float | None
    false_positive_rate: float | None
    safety_auto_match_fp: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "group": self.group,
            "pair_count": self.pair_count,
            "positives": self.positives,
            "negatives": self.negatives,
            "tp": self.tp,
            "fp": self.fp,
            "tn": self.tn,
            "fn": self.fn,
            "precision": self.precision,
            "recall": self.recall,
            "false_positive_rate": self.false_positive_rate,
            "safety_auto_match_fp": self.safety_auto_match_fp,
        }


@dataclass(frozen=True)
class ErrorAnalysisResult:
    """Complete error-analysis outputs over development candidate pairs."""

    model_version: str
    decision_threshold: float
    review_threshold: float
    auto_match_threshold: float
    total_pairs: int
    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    f1: float
    false_positive_rate: float
    safety_auto_match_fp: int
    category_metrics: tuple[CategoryErrorMetrics, ...]
    misclassified_df: pd.DataFrame
    category_df: pd.DataFrame

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_version": self.model_version,
            "decision_threshold": self.decision_threshold,
            "review_threshold": self.review_threshold,
            "auto_match_threshold": self.auto_match_threshold,
            "overall": {
                "total_pairs": self.total_pairs,
                "tp": self.tp,
                "fp": self.fp,
                "tn": self.tn,
                "fn": self.fn,
                "precision": self.precision,
                "recall": self.recall,
                "f1": self.f1,
                "false_positive_rate": self.false_positive_rate,
                "safety_auto_match_fp": self.safety_auto_match_fp,
            },
            "categories": [item.to_dict() for item in self.category_metrics],
            "misclassified_count": len(self.misclassified_df),
        }


def _compute_slice_metrics(
    category: str,
    group: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    safe_auto_fp: np.ndarray,
    mask: np.ndarray,
) -> CategoryErrorMetrics:
    yt = y_true[mask]
    yp = y_pred[mask]
    sf = safe_auto_fp[mask]

    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    pos = int(np.sum(yt == 1))
    neg = int(np.sum(yt == 0))
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else None
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else None
    fpr = (fp / neg) if neg > 0 else None

    return CategoryErrorMetrics(
        category=category,
        group=group,
        pair_count=int(np.sum(mask)),
        positives=pos,
        negatives=neg,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=precision,
        recall=recall,
        false_positive_rate=fpr,
        safety_auto_match_fp=int(np.sum(sf)),
    )


def analyze_pair_errors(
    artifact: ModelArtifact,
    records_df: pd.DataFrame | Sequence[Mapping[str, Any]],
    pairs_df: pd.DataFrame,
    *,
    settings: Settings | None = None,
    decision_threshold: float | None = None,
    output_dir: Path | None = None,
) -> ErrorAnalysisResult:
    """Run systematic error and hard-negative slice analysis on dev candidate pairs.

    Evaluates binary decisions at ``decision_threshold`` (defaults to
    ``artifact.decision_threshold``) alongside the safety-gated auto-match
    policy under active ``settings`` (defaults to ``get_settings()``).
    """
    required_cols = {"record_id_1", "record_id_2", "label"}
    missing_cols = required_cols - set(pairs_df.columns)
    if missing_cols:
        raise ValueError(f"pairs_df missing required columns: {sorted(missing_cols)}")

    active_settings = settings or get_settings()
    thr = (
        float(decision_threshold)
        if decision_threshold is not None
        else float(artifact.decision_threshold)
    )
    if not (0.0 <= thr <= 1.0):
        raise ValueError("decision_threshold must be in [0.0, 1.0].")

    rec_index = records_to_index(records_df)
    X, y_true = extract_feature_matrix(rec_index, pairs_df)
    assert y_true is not None

    probs = predict_probabilities(artifact.model, X)
    y_pred = (probs >= thr).astype(np.int64)

    pair_types = (
        [str(pt) for pt in pairs_df["pair_type"].tolist()]
        if "pair_type" in pairs_df.columns
        else ["unspecified"] * len(pairs_df)
    )
    r1_ids = [str(v) for v in pairs_df["record_id_1"].tolist()]
    r2_ids = [str(v) for v in pairs_df["record_id_2"].tolist()]

    n = len(pairs_df)
    safe_auto_fp_arr = np.zeros(n, dtype=bool)
    row_evidence: list[dict[str, Any]] = []

    for idx in range(n):
        prob = float(probs[idx])
        feat_dict = {
            name: float(X[idx, col_idx])
            for col_idx, name in enumerate(FEATURE_NAMES)
        }
        raw_band = classify_score(prob, active_settings)
        adapted = adapt_feature_evidence(feat_dict)
        reasons = generate_reasons(adapted)
        safety = assess_safety(raw_band, adapted, reasons)
        is_safe_auto = (
            raw_band.value == "auto_match" and not safety.requires_review
        )
        if int(y_true[idx]) == 0 and is_safe_auto:
            safe_auto_fp_arr[idx] = True

        row_evidence.append(
            {
                "raw_band": raw_band.value,
                "recommended_action": safety.recommended_action.value,
                "safety_flags": "|".join(f.value for f in safety.safety_flags),
                "reason_codes": "|".join(r.code.value for r in reasons),
            }
        )

    # Pair-type categories
    categories: list[CategoryErrorMetrics] = []
    pt_arr = np.asarray(pair_types)
    for pt in sorted(set(pair_types)):
        categories.append(
            _compute_slice_metrics(
                pt,
                "pair_type",
                y_true,
                y_pred,
                safe_auto_fp_arr,
                pt_arr == pt,
            )
        )

    # Feature-derived diagnostic categories
    col = {
        name: np.asarray(X[:, col_idx], dtype=np.float64)
        for col_idx, name in enumerate(FEATURE_NAMES)
    }
    neg_mask = y_true == 0

    feature_slices: list[tuple[str, np.ndarray]] = [
        (
            "similar_names_different_patients",
            neg_mask
            & (col["name_missing_either"] == 0.0)
            & (
                (col["name_jaro_winkler"] >= _HIGH_NAME_SIM_THRESHOLD)
                | (col["name_token_sort_similarity"] >= _HIGH_NAME_SIM_THRESHOLD)
            ),
        ),
        (
            "similar_dob_non_match",
            neg_mask
            & (
                (col["dob_exact_match"] == 1.0)
                | (col["dob_day_month_swapped_match"] == 1.0)
                | (col["dob_one_day_diff"] == 1.0)
            ),
        ),
        ("dob_day_month_swap", col["dob_day_month_swapped_match"] == 1.0),
        (
            "conflicting_phone_numbers",
            (col["phone_missing_either"] == 0.0)
            & (col["phone_exact_match"] == 0.0)
            & (col["phone_last_7_match"] == 0.0),
        ),
        (
            "conflicting_insurance_identifiers",
            (col["insurance_missing_either"] == 0.0)
            & (col["insurance_full_exact_match"] == 0.0)
            & (col["insurance_exact_visible_match"] == 0.0)
            & (col["insurance_partial_either"] == 0.0),
        ),
        (
            "missing_demographic_information",
            (col["name_missing_either"] == 1.0)
            | (col["dob_missing_either"] == 1.0)
            | (col["phone_missing_either"] == 1.0)
            | (col["address_missing_either"] == 1.0)
            | (col["insurance_missing_either"] == 1.0)
            | (col["gender_missing_either"] == 1.0),
        ),
        (
            "partial_identifier_matches",
            ((col["phone_last_7_match"] == 1.0) & (col["phone_exact_match"] == 0.0))
            | (
                (col["insurance_partial_either"] == 1.0)
                & (col["insurance_full_exact_match"] == 0.0)
            ),
        ),
    ]
    for slice_name, slice_mask in feature_slices:
        categories.append(
            _compute_slice_metrics(
                slice_name,
                "diagnostic_slice",
                y_true,
                y_pred,
                safe_auto_fp_arr,
                slice_mask,
            )
        )

    # Misclassified pairs DataFrame (synthetic IDs + derived feature evidence only)
    mis_rows: list[dict[str, Any]] = []
    for idx in range(n):
        yt_i = int(y_true[idx])
        yp_i = int(y_pred[idx])
        if yt_i == yp_i:
            continue
        ev = row_evidence[idx]
        entry: dict[str, Any] = {
            "record_id_1": r1_ids[idx],
            "record_id_2": r2_ids[idx],
            "pair_type": pair_types[idx],
            "ground_truth_label": yt_i,
            "predicted_label": yp_i,
            "error_type": "FP" if yt_i == 0 else "FN",
            "predicted_probability": round(float(probs[idx]), 6),
            "raw_band": ev["raw_band"],
            "recommended_action": ev["recommended_action"],
            "safety_flags": ev["safety_flags"],
            "reason_codes": ev["reason_codes"],
        }
        for col_idx, feat_name in enumerate(FEATURE_NAMES):
            if feat_name in _CSV_FEATURE_COLUMNS:
                val = float(X[idx, col_idx])
                entry[feat_name] = int(val) if val in (0.0, 1.0) else round(val, 4)
        mis_rows.append(entry)

    misclassified_cols = [
        "record_id_1",
        "record_id_2",
        "pair_type",
        "ground_truth_label",
        "predicted_label",
        "error_type",
        "predicted_probability",
        "raw_band",
        "recommended_action",
        "safety_flags",
        "reason_codes",
        *_CSV_FEATURE_COLUMNS,
    ]
    misclassified_df = pd.DataFrame(mis_rows, columns=misclassified_cols)
    category_df = pd.DataFrame([c.to_dict() for c in categories])

    overall_tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    overall_fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    overall_tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    overall_fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    overall_prec = (
        overall_tp / (overall_tp + overall_fp) if (overall_tp + overall_fp) > 0 else 0.0
    )
    overall_rec = (
        overall_tp / (overall_tp + overall_fn) if (overall_tp + overall_fn) > 0 else 0.0
    )
    overall_f1 = (
        2 * overall_prec * overall_rec / (overall_prec + overall_rec)
        if (overall_prec + overall_rec) > 0
        else 0.0
    )
    overall_fpr = (
        overall_fp / (overall_fp + overall_tn) if (overall_fp + overall_tn) > 0 else 0.0
    )

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        misclassified_df.to_csv(output_dir / "error_analysis.csv", index=False)
        category_df.to_csv(output_dir / "error_category_metrics.csv", index=False)

    return ErrorAnalysisResult(
        model_version=artifact.model_version,
        decision_threshold=thr,
        review_threshold=active_settings.review_threshold,
        auto_match_threshold=active_settings.auto_match_threshold,
        total_pairs=n,
        tp=overall_tp,
        fp=overall_fp,
        tn=overall_tn,
        fn=overall_fn,
        precision=overall_prec,
        recall=overall_rec,
        f1=overall_f1,
        false_positive_rate=overall_fpr,
        safety_auto_match_fp=int(np.sum(safe_auto_fp_arr)),
        category_metrics=tuple(categories),
        misclassified_df=misclassified_df,
        category_df=category_df,
    )
