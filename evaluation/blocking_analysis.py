"""Per-strategy and combined blocking evaluation for Module 6.

Evaluates all 5 blocking strategies from :mod:`blocking`, their unique
contributions, combined recall/reduction, runtime, and the exact impact of the
``max_trigram_df`` stop-trigram guard strictly on unsealed development records.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import pandas as pd

from blocking import (
    ALL_STRATEGIES,
    DEFAULT_MAX_TRIGRAM_DF,
    STRATEGY_NAME_TRIGRAM,
    BlockingConfig,
    BlockingResult,
    generate_candidate_pairs,
)
from classifier import evaluate_blocking_recall, ground_truth_to_map

__all__ = [
    "BlockingAnalysisResult",
    "BlockingStrategyMetrics",
    "evaluate_blocking_strategies",
]


@dataclass(frozen=True)
class BlockingStrategyMetrics:
    """Performance metrics for a single blocking configuration or strategy."""

    name: str
    kind: str
    max_trigram_df: int | None
    candidate_pairs_count: int
    retrieved_true_pairs: int
    missed_true_pairs: int
    total_true_pairs: int
    blocking_recall: float
    reduction_ratio: float
    runtime_seconds: float
    exclusive_true_pairs: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "max_trigram_df": self.max_trigram_df,
            "candidate_pairs_count": self.candidate_pairs_count,
            "retrieved_true_pairs": self.retrieved_true_pairs,
            "missed_true_pairs": self.missed_true_pairs,
            "total_true_pairs": self.total_true_pairs,
            "blocking_recall": self.blocking_recall,
            "reduction_ratio": self.reduction_ratio,
            "runtime_seconds": round(self.runtime_seconds, 4),
            "exclusive_true_pairs": self.exclusive_true_pairs,
        }


@dataclass(frozen=True)
class BlockingAnalysisResult:
    """Complete blocking performance and trigram-cap comparison report."""

    total_records: int
    total_true_pairs: int
    strategies: tuple[BlockingStrategyMetrics, ...]
    trigram_cap_delta_pairs: int
    trigram_cap_delta_true_pairs: int
    performance_df: pd.DataFrame

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_records": self.total_records,
            "total_true_pairs": self.total_true_pairs,
            "trigram_cap_delta_pairs": self.trigram_cap_delta_pairs,
            "trigram_cap_delta_true_pairs": self.trigram_cap_delta_true_pairs,
            "strategies": [s.to_dict() for s in self.strategies],
        }


def _true_pairs_set(gt_map: Mapping[str, str]) -> set[tuple[str, str]]:
    clusters: dict[str, list[str]] = {}
    for rid, eid in gt_map.items():
        clusters.setdefault(eid, []).append(rid)
    true_pairs: set[tuple[str, str]] = set()
    for ids in clusters.values():
        if len(ids) > 1:
            for a, b in combinations(sorted(ids), 2):
                true_pairs.add((a, b))
    return true_pairs


def _pair_set(result: BlockingResult) -> set[tuple[str, str]]:
    return {
        (str(p.record_id_1), str(p.record_id_2))
        if str(p.record_id_1) < str(p.record_id_2)
        else (str(p.record_id_2), str(p.record_id_1))
        for p in result.pairs
    }


def evaluate_blocking_strategies(
    records_df: pd.DataFrame | Sequence[Mapping[str, Any]],
    ground_truth_df: pd.DataFrame | Mapping[str, str],
    *,
    max_trigram_df: int | None = DEFAULT_MAX_TRIGRAM_DF,
    output_dir: Path | None = None,
) -> BlockingAnalysisResult:
    """Benchmark each individual blocking strategy, combined sets, and trigram cap."""
    gt_map = ground_truth_to_map(ground_truth_df)
    all_true_pairs = _true_pairs_set(gt_map)

    single_true_hits: dict[str, set[tuple[str, str]]] = {}
    single_metrics: list[BlockingStrategyMetrics] = []

    for strategy in ALL_STRATEGIES:
        cfg = BlockingConfig(
            strategies=(strategy,),
            max_trigram_df=max_trigram_df if strategy == STRATEGY_NAME_TRIGRAM else None,
        )
        t0 = time.perf_counter()
        res = generate_candidate_pairs(records_df, config=cfg)
        dt = time.perf_counter() - t0
        recall_metrics = evaluate_blocking_recall(res, gt_map)
        hits = _pair_set(res) & all_true_pairs
        single_true_hits[strategy] = hits
        single_metrics.append(
            BlockingStrategyMetrics(
                name=strategy,
                kind="single_strategy",
                max_trigram_df=cfg.max_trigram_df,
                candidate_pairs_count=recall_metrics.candidate_pairs_count,
                retrieved_true_pairs=recall_metrics.retrieved_true_pairs,
                missed_true_pairs=recall_metrics.missed_true_pairs,
                total_true_pairs=recall_metrics.total_true_pairs,
                blocking_recall=recall_metrics.blocking_recall,
                reduction_ratio=recall_metrics.reduction_ratio,
                runtime_seconds=dt,
                exclusive_true_pairs=0,
            )
        )

    # Compute exact exclusive true-pair contribution of each strategy relative to the other 4
    metrics_with_contrib: list[BlockingStrategyMetrics] = []
    for item in single_metrics:
        others_union: set[tuple[str, str]] = set()
        for other_strat, hits in single_true_hits.items():
            if other_strat != item.name:
                others_union |= hits
        excl = len(single_true_hits[item.name] - others_union)
        metrics_with_contrib.append(
            BlockingStrategyMetrics(
                name=item.name,
                kind=item.kind,
                max_trigram_df=item.max_trigram_df,
                candidate_pairs_count=item.candidate_pairs_count,
                retrieved_true_pairs=item.retrieved_true_pairs,
                missed_true_pairs=item.missed_true_pairs,
                total_true_pairs=item.total_true_pairs,
                blocking_recall=item.blocking_recall,
                reduction_ratio=item.reduction_ratio,
                runtime_seconds=item.runtime_seconds,
                exclusive_true_pairs=excl,
            )
        )

    # Combined runs: hash4, all5 (capped), all5 (uncapped)
    hash4_strats = tuple(s for s in ALL_STRATEGIES if s != STRATEGY_NAME_TRIGRAM)
    combined_specs: list[tuple[str, BlockingConfig]] = [
        ("combined_hash4", BlockingConfig(strategies=hash4_strats)),
        ("combined_all5_capped", BlockingConfig(strategies=ALL_STRATEGIES, max_trigram_df=max_trigram_df)),
        ("combined_all5_uncapped", BlockingConfig(strategies=ALL_STRATEGIES, max_trigram_df=None)),
    ]
    combined_results: dict[str, BlockingStrategyMetrics] = {}
    for label, cfg in combined_specs:
        t0 = time.perf_counter()
        res = generate_candidate_pairs(records_df, config=cfg)
        dt = time.perf_counter() - t0
        m = evaluate_blocking_recall(res, gt_map)
        metric_obj = BlockingStrategyMetrics(
            name=label,
            kind="combined",
            max_trigram_df=cfg.max_trigram_df,
            candidate_pairs_count=m.candidate_pairs_count,
            retrieved_true_pairs=m.retrieved_true_pairs,
            missed_true_pairs=m.missed_true_pairs,
            total_true_pairs=m.total_true_pairs,
            blocking_recall=m.blocking_recall,
            reduction_ratio=m.reduction_ratio,
            runtime_seconds=dt,
            exclusive_true_pairs=None,
        )
        metrics_with_contrib.append(metric_obj)
        combined_results[label] = metric_obj

    capped = combined_results["combined_all5_capped"]
    uncapped = combined_results["combined_all5_uncapped"]
    delta_cands = uncapped.candidate_pairs_count - capped.candidate_pairs_count
    delta_true = uncapped.retrieved_true_pairs - capped.retrieved_true_pairs

    perf_df = pd.DataFrame([m.to_dict() for m in metrics_with_contrib])
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        perf_df.to_csv(output_dir / "blocking_performance.csv", index=False)

    return BlockingAnalysisResult(
        total_records=len(records_df),
        total_true_pairs=len(all_true_pairs),
        strategies=tuple(metrics_with_contrib),
        trigram_cap_delta_pairs=delta_cands,
        trigram_cap_delta_true_pairs=delta_true,
        performance_df=perf_df,
    )
