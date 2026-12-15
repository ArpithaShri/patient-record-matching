"""Threshold calibration evaluation for Module 4/5 Patient Record Matching.

Evaluates raw binary classification thresholds and combined
``(review_threshold, auto_match_threshold)`` score-band pairs strictly on
development data without mutating production configuration or model artifacts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from api.config import Settings, get_settings
from api.services.feature_evidence import adapt_feature_evidence
from api.services.reason_codes import assess_safety, generate_reasons
from api.services.score_bands import DecisionBand
from classifier import (
    FEATURE_NAMES,
    ModelArtifact,
    extract_feature_matrix,
    predict_probabilities,
    records_to_index,
)

__all__ = [
    "ThresholdCalibrationResult",
    "ThresholdEvaluationRow",
    "calibrate_thresholds",
]

DEFAULT_THRESHOLD_PAIRS: tuple[tuple[str, float, float], ...] = (
    ("api_default", 0.65, 0.95),
    ("model_metadata", 0.4472, 0.9094),
    ("balanced_0_50_0_90", 0.50, 0.90),
    ("balanced_0_55_0_92", 0.55, 0.92),
    ("strict_auto_0_60_0_95", 0.60, 0.95),
    ("strict_auto_0_65_0_93", 0.65, 0.93),
    ("conservative_0_65_0_97", 0.65, 0.97),
    ("higher_review_0_70_0_95", 0.70, 0.95),
    ("conservative_0_70_0_97", 0.70, 0.97),
    ("ultra_safe_0_75_0_98", 0.75, 0.98),
)


@dataclass(frozen=True)
class ThresholdEvaluationRow:
    """Metrics for one ``(review_threshold, auto_match_threshold)`` configuration."""

    label: str
    review_threshold: float
    auto_match_threshold: float
    pr_auc: float
    roc_auc: float
    # Review+auto acceptance boundary (score >= review_threshold)
    review_or_auto_precision: float
    review_or_auto_recall: float
    review_or_auto_f1: float
    review_or_auto_fpr: float
    # Raw auto-match boundary (score >= auto_match_threshold)
    raw_auto_precision: float
    raw_auto_recall: float
    raw_auto_f1: float
    raw_auto_fpr: float
    raw_auto_fp: int
    raw_auto_pct: float
    raw_review_pct: float
    no_match_pct: float
    # Safety-gated policy (raw AUTO_MATCH + not safety.requires_review)
    safe_auto_fp: int
    safe_auto_tp: int
    safe_auto_precision: float
    safe_auto_recall: float
    safe_auto_pct: float
    safe_manual_review_pct: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "review_threshold": self.review_threshold,
            "auto_match_threshold": self.auto_match_threshold,
            "pr_auc": self.pr_auc,
            "roc_auc": self.roc_auc,
            "review_or_auto_precision": self.review_or_auto_precision,
            "review_or_auto_recall": self.review_or_auto_recall,
            "review_or_auto_f1": self.review_or_auto_f1,
            "review_or_auto_fpr": self.review_or_auto_fpr,
            "raw_auto_precision": self.raw_auto_precision,
            "raw_auto_recall": self.raw_auto_recall,
            "raw_auto_f1": self.raw_auto_f1,
            "raw_auto_fpr": self.raw_auto_fpr,
            "raw_auto_fp": self.raw_auto_fp,
            "raw_auto_pct": self.raw_auto_pct,
            "raw_review_pct": self.raw_review_pct,
            "no_match_pct": self.no_match_pct,
            "safe_auto_fp": self.safe_auto_fp,
            "safe_auto_tp": self.safe_auto_tp,
            "safe_auto_precision": self.safe_auto_precision,
            "safe_auto_recall": self.safe_auto_recall,
            "safe_auto_pct": self.safe_auto_pct,
            "safe_manual_review_pct": self.safe_manual_review_pct,
        }


@dataclass(frozen=True)
class ThresholdCalibrationResult:
    """Comparison across threshold pairs with non-binding safety recommendation."""

    model_version: str
    total_pairs: int
    pr_auc: float
    roc_auc: float
    current_api_row: ThresholdEvaluationRow
    recommended_row: ThresholdEvaluationRow
    recommendation_rationale: str
    rows: tuple[ThresholdEvaluationRow, ...]
    comparison_df: pd.DataFrame

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_version": self.model_version,
            "total_pairs": self.total_pairs,
            "pr_auc": self.pr_auc,
            "roc_auc": self.roc_auc,
            "current_api_policy": self.current_api_row.to_dict(),
            "recommended_policy": self.recommended_row.to_dict(),
            "recommendation_rationale": self.recommendation_rationale,
            "auto_applied": False,
            "comparisons": [row.to_dict() for row in self.rows],
        }


def _safe_div(num: float, denom: float) -> float:
    return (num / denom) if denom > 0 else 0.0


def _compute_f1(p: float, r: float) -> float:
    return (2 * p * r / (p + r)) if (p + r) > 0 else 0.0


def calibrate_thresholds(
    artifact: ModelArtifact,
    records_df: pd.DataFrame | Sequence[Mapping[str, Any]],
    pairs_df: pd.DataFrame,
    *,
    settings: Settings | None = None,
    threshold_pairs: Sequence[tuple[str, float, float]] | None = None,
    output_dir: Path | None = None,
) -> ThresholdCalibrationResult:
    """Compare threshold pairs on development pairs without mutating defaults."""
    active_settings = settings or get_settings()
    candidates = list(threshold_pairs or DEFAULT_THRESHOLD_PAIRS)
    if not any(
        abs(r - active_settings.review_threshold) < 1e-9
        and abs(a - active_settings.auto_match_threshold) < 1e-9
        for _, r, a in candidates
    ):
        candidates.insert(
            0,
            (
                "current_settings",
                active_settings.review_threshold,
                active_settings.auto_match_threshold,
            ),
        )
    if not any(
        abs(r - artifact.review_threshold) < 1e-9
        and abs(a - artifact.auto_match_threshold) < 1e-9
        for _, r, a in candidates
    ):
        candidates.append(
            (
                "artifact_metadata",
                artifact.review_threshold,
                artifact.auto_match_threshold,
            )
        )

    for label, rev, auto in candidates:
        if not (0.0 <= rev < auto <= 1.0):
            raise ValueError(
                f"Invalid thresholds for '{label}': review={rev}, auto_match={auto}."
            )

    rec_index = records_to_index(records_df)
    X, y_true = extract_feature_matrix(rec_index, pairs_df)
    assert y_true is not None

    probs = predict_probabilities(artifact.model, X)
    n = len(y_true)
    pos_total = int(np.sum(y_true == 1))
    neg_total = int(np.sum(y_true == 0))
    unique_classes = len(np.unique(y_true))
    pr_auc = float(average_precision_score(y_true, probs)) if unique_classes == 2 else 0.0
    roc_auc = float(roc_auc_score(y_true, probs)) if unique_classes == 2 else 0.0

    # Precompute pair safety requirements under AUTO_MATCH once because assess_safety
    # depends only on adapted features + DecisionBand, not numeric threshold values.
    auto_requires_review = np.zeros(n, dtype=bool)
    for idx in range(n):
        feat_dict = {
            name: float(X[idx, col_idx])
            for col_idx, name in enumerate(FEATURE_NAMES)
        }
        adapted = adapt_feature_evidence(feat_dict)
        reasons = generate_reasons(adapted)
        safety = assess_safety(DecisionBand.AUTO_MATCH, adapted, reasons)
        auto_requires_review[idx] = safety.requires_review

    evaluated: list[ThresholdEvaluationRow] = []
    for label, rev_thr, auto_thr in candidates:
        in_auto = probs >= auto_thr
        in_review_band = (probs >= rev_thr) & (~in_auto)
        in_review_or_auto = probs >= rev_thr
        in_no_match = ~in_review_or_auto

        # Binary review+auto boundary metrics
        ra_tp = int(np.sum((y_true == 1) & in_review_or_auto))
        ra_fp = int(np.sum((y_true == 0) & in_review_or_auto))
        ra_p = _safe_div(ra_tp, ra_tp + ra_fp)
        ra_r = _safe_div(ra_tp, pos_total)
        ra_f1 = _compute_f1(ra_p, ra_r)
        ra_fpr = _safe_div(ra_fp, neg_total)

        # Raw auto-match boundary metrics
        raw_tp = int(np.sum((y_true == 1) & in_auto))
        raw_fp = int(np.sum((y_true == 0) & in_auto))
        raw_p = _safe_div(raw_tp, raw_tp + raw_fp)
        raw_r = _safe_div(raw_tp, pos_total)
        raw_f1 = _compute_f1(raw_p, raw_r)
        raw_fpr = _safe_div(raw_fp, neg_total)

        # Safety-gated outcomes
        safe_auto = in_auto & (~auto_requires_review)
        safe_review = in_review_band | (in_auto & auto_requires_review)
        safe_tp = int(np.sum((y_true == 1) & safe_auto))
        safe_fp = int(np.sum((y_true == 0) & safe_auto))
        safe_p = _safe_div(safe_tp, safe_tp + safe_fp)
        safe_r = _safe_div(safe_tp, pos_total)

        evaluated.append(
            ThresholdEvaluationRow(
                label=label,
                review_threshold=round(rev_thr, 4),
                auto_match_threshold=round(auto_thr, 4),
                pr_auc=pr_auc,
                roc_auc=roc_auc,
                review_or_auto_precision=ra_p,
                review_or_auto_recall=ra_r,
                review_or_auto_f1=ra_f1,
                review_or_auto_fpr=ra_fpr,
                raw_auto_precision=raw_p,
                raw_auto_recall=raw_r,
                raw_auto_f1=raw_f1,
                raw_auto_fpr=raw_fpr,
                raw_auto_fp=raw_fp,
                raw_auto_pct=_safe_div(int(np.sum(in_auto)), n) * 100.0,
                raw_review_pct=_safe_div(int(np.sum(in_review_band)), n) * 100.0,
                no_match_pct=_safe_div(int(np.sum(in_no_match)), n) * 100.0,
                safe_auto_fp=safe_fp,
                safe_auto_tp=safe_tp,
                safe_auto_precision=safe_p,
                safe_auto_recall=safe_r,
                safe_auto_pct=_safe_div(int(np.sum(safe_auto)), n) * 100.0,
                safe_manual_review_pct=_safe_div(int(np.sum(safe_review)), n) * 100.0,
            )
        )

    current_row = next(
        row
        for row in evaluated
        if abs(row.review_threshold - round(active_settings.review_threshold, 4)) < 1e-6
        and abs(
            row.auto_match_threshold - round(active_settings.auto_match_threshold, 4)
        )
        < 1e-6
    )

    # Prioritize zero safety-gated false-positive auto-merges, then high review+auto F1
    # and high safe_auto_recall while keeping raw_auto_precision highest.
    zero_fp_rows = [row for row in evaluated if row.safe_auto_fp == 0]
    pool = zero_fp_rows if zero_fp_rows else evaluated
    recommended = max(
        pool,
        key=lambda row: (
            -row.safe_auto_fp,
            round(row.review_or_auto_f1, 4),
            round(row.safe_auto_recall, 4),
            -row.raw_auto_fp,
        ),
    )
    rationale = (
        f"'{recommended.label}' (review={recommended.review_threshold}, "
        f"auto_match={recommended.auto_match_threshold}) achieves "
        f"safe_auto_fp={recommended.safe_auto_fp} with safe_auto_recall="
        f"{recommended.safe_auto_recall:.4f} and review+auto F1="
        f"{recommended.review_or_auto_f1:.4f} (manual_review="
        f"{recommended.safe_manual_review_pct:.2f}%)."
    )

    comparison_df = pd.DataFrame([row.to_dict() for row in evaluated])
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        comparison_df.to_csv(output_dir / "threshold_calibration.csv", index=False)

    return ThresholdCalibrationResult(
        model_version=artifact.model_version,
        total_pairs=n,
        pr_auc=pr_auc,
        roc_auc=roc_auc,
        current_api_row=current_row,
        recommended_row=recommended,
        recommendation_rationale=rationale,
        rows=tuple(evaluated),
        comparison_df=comparison_df,
    )
