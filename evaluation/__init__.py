"""Standalone F1 evaluation module for Track E Patient Record Matching.

Supports separate development and sealed-test pairwise evaluation while keeping
sealed test ground truth strictly isolated under the PostgreSQL evaluator role.
"""

from evaluation.evaluator import (
    EvaluationReport,
    evaluate_dev,
    evaluate_sealed_test,
)
from evaluation.metrics import (
    PairwiseMetrics,
    compute_pairwise_f1,
)

__all__ = [
    "EvaluationReport",
    "PairwiseMetrics",
    "compute_pairwise_f1",
    "evaluate_dev",
    "evaluate_sealed_test",
]
