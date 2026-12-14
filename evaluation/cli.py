"""Command-line interface for Track E pairwise F1 evaluation.

Examples:
    # Development split from PostgreSQL matching run
    python -m evaluation.cli --split dev --run-id baseline_v1 --dev-pair-diagnostics

    # Development split from predictions CSV (using DB or local dev CSV ground truth)
    python -m evaluation.cli --split dev --predictions-csv preds_dev.csv --gt-source db

    # Sealed test split (strictly via PostgreSQL evaluator role; requires explicit confirmation flag)
    python -m evaluation.cli --split sealed_test --run-id final_v1 --confirm-sealed-eval
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation.evaluator import evaluate_dev, evaluate_sealed_test


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Track E Patient Record Matching – Standalone Pairwise F1 Evaluator."
    )
    parser.add_argument(
        "--split",
        choices=["dev", "sealed_test"],
        required=True,
        help="Target evaluation split: 'dev' or 'sealed_test'.",
    )

    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--run-id",
        type=str,
        help="Matching run_id to read from PostgreSQL matching.record_entity_assignments.",
    )
    source_group.add_argument(
        "--predictions-csv",
        type=Path,
        help="Path to CSV with required columns `source_record_id,predicted_entity_id`.",
    )

    parser.add_argument(
        "--gt-source",
        choices=["db", "csv"],
        default="db",
        help="Ground-truth source for dev split ('db' default, or 'csv'). Ignored/disallowed for sealed_test.",
    )
    parser.add_argument(
        "--missing-policy",
        choices=["error", "singleton"],
        default="error",
        help="How to handle split records missing from predictions (default: error).",
    )
    parser.add_argument(
        "--dev-pair-diagnostics",
        action="store_true",
        help="Include per-pair-type accuracy breakdown on eval.dev_pairs (dev split only).",
    )
    parser.add_argument(
        "--confirm-sealed-eval",
        action="store_true",
        help="Required safeguard flag when running --split sealed_test.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print report as JSON instead of formatted text.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the JSON evaluation report.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.split == "sealed_test":
        if not args.confirm_sealed_eval:
            parser.error(
                "Evaluating --split sealed_test requires passing --confirm-sealed-eval "
                "to prevent accidental sealed-test evaluation during model development."
            )
        if args.gt_source != "db":
            parser.error(
                "--split sealed_test can ONLY read ground truth from PostgreSQL via EVAL_DB_USER (--gt-source db)."
            )
        if args.dev_pair_diagnostics:
            parser.error("--dev-pair-diagnostics is only available for --split dev.")

        report = evaluate_sealed_test(
            predictions_csv=args.predictions_csv,
            run_id=args.run_id,
            missing_policy=args.missing_policy,
        )
    else:
        report = evaluate_dev(
            predictions_csv=args.predictions_csv,
            run_id=args.run_id,
            gt_source=args.gt_source,
            missing_policy=args.missing_policy,
            include_dev_pair_diagnostics=args.dev_pair_diagnostics,
        )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(report.format_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
