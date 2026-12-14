"""Unit and live PostgreSQL integration tests for the Track E F1 evaluation module.

Covers:
  - Correct matches (label-invariant perfect grouping)
  - False positives (over-merging / twin collapse)
  - False negatives (over-splitting / all singletons)
  - Mixed TP / FP / FN and brute-force combinatorial equivalence
  - Edge cases (all singletons, 10K single-cluster collapse, missing/extra records,
    duplicates, nulls, sealed-CSV refusal, CLI safeguards)
  - Live PostgreSQL dev & sealed-test evaluation strictly via EVAL_DB_USER
"""

from __future__ import annotations

import json
import random
from itertools import combinations
from pathlib import Path

import pandas as pd
import psycopg2
import pytest
from psycopg2.extras import execute_values

from db.connection import DBConfig, ENV_PATH, connect_matcher, get_db_config
from evaluation.cli import main as cli_main
from evaluation.evaluator import evaluate_dev, evaluate_sealed_test
from evaluation.loader import (
    load_dev_ground_truth_from_csv,
    load_dev_ground_truth_from_db,
    load_predictions_from_csv,
    load_sealed_test_ground_truth_from_db,
    normalize_predictions,
)
from evaluation.metrics import compute_pairwise_f1


def _brute_force_pairwise_counts(
    gt: dict[str, str], pred: dict[str, str]
) -> tuple[int, int, int]:
    """Reference O(N^2) pair-enumeration implementation for verifying O(N) math."""
    rids = sorted(gt.keys())
    tp = fp = fn = 0
    for r1, r2 in combinations(rids, 2):
        same_true = gt[r1] == gt[r2]
        same_pred = pred[r1] == pred[r2]
        if same_true and same_pred:
            tp += 1
        elif not same_true and same_pred:
            fp += 1
        elif same_true and not same_pred:
            fn += 1
    return tp, fp, fn


# =============================================================================
# Core Pairwise F1 Unit Tests
# =============================================================================


def test_perfect_matches_label_invariant() -> None:
    """Identical partitions with completely different entity ID strings score F1 = 1.0."""
    gt = {
        "R1": "PAT_1",
        "R2": "PAT_1",
        "R3": "PAT_1",
        "R4": "PAT_2",
        "R5": "PAT_2",
        "R6": "PAT_3",  # singleton
    }
    pred = {
        "R1": "ENT_A",
        "R2": "ENT_A",
        "R3": "ENT_A",
        "R4": "ENT_B",
        "R5": "ENT_B",
        "R6": "ENT_C",
    }
    m = compute_pairwise_f1(gt, pred)
    # True pairs: C(3,2)=3 + C(2,2)=1 + C(1,2)=0 = 4
    assert m.tp == 4
    assert m.fp == 0
    assert m.fn == 0
    assert m.precision == pytest.approx(1.0)
    assert m.recall == pytest.approx(1.0)
    assert m.f1 == pytest.approx(1.0)
    assert m.true_entities == 3
    assert m.predicted_entities == 3


def test_false_positives_only_overmerging() -> None:
    """Merging two distinct 2-record entities (e.g., twins) creates 4 FP and 0 FN."""
    gt = {"R1": "P1", "R2": "P1", "R3": "P2", "R4": "P2"}
    pred = {"R1": "E1", "R2": "E1", "R3": "E1", "R4": "E1"}
    m = compute_pairwise_f1(gt, pred)
    # True pairs: 2; Predicted pairs: C(4,2)=6 -> TP=2, FP=4, FN=0
    assert m.tp == 2
    assert m.fp == 4
    assert m.fn == 0
    assert m.precision == pytest.approx(2 / 6)
    assert m.recall == pytest.approx(1.0)
    assert m.f1 == pytest.approx(0.5)


def test_false_negatives_only_oversplitting() -> None:
    """Splitting a 4-record entity into two 2-record clusters creates 4 FN and 0 FP."""
    gt = {"R1": "P1", "R2": "P1", "R3": "P1", "R4": "P1"}
    pred = {"R1": "E1", "R2": "E1", "R3": "E2", "R4": "E2"}
    m = compute_pairwise_f1(gt, pred)
    # True pairs: C(4,2)=6; Predicted pairs: 1+1=2 -> TP=2, FP=0, FN=4
    assert m.tp == 2
    assert m.fp == 0
    assert m.fn == 4
    assert m.precision == pytest.approx(1.0)
    assert m.recall == pytest.approx(2 / 6)
    assert m.f1 == pytest.approx(0.5)


def test_mixed_tp_fp_fn() -> None:
    """Simultaneous over-splitting and over-merging produces exact TP, FP, FN."""
    gt = {
        "R1": "P1",
        "R2": "P1",
        "R3": "P1",
        "R4": "P2",
        "R5": "P2",
    }
    # Predicted: {R1, R2, R4} and {R3, R5}
    # True pairs: (1,2),(1,3),(2,3),(4,5) = 4
    # Pred pairs: (1,2),(1,4),(2,4),(3,5) = 4
    # TP = {(1,2)} = 1; FP = {(1,4),(2,4),(3,5)} = 3; FN = {(1,3),(2,3),(4,5)} = 3
    pred = {"R1": "E1", "R2": "E1", "R4": "E1", "R3": "E2", "R5": "E2"}
    m = compute_pairwise_f1(gt, pred)
    assert (m.tp, m.fp, m.fn) == (1, 3, 3)
    assert m.precision == pytest.approx(0.25)
    assert m.recall == pytest.approx(0.25)
    assert m.f1 == pytest.approx(0.25)


def test_matches_brute_force_on_random_partitions() -> None:
    """Verify O(N) contingency-table formula matches brute-force O(N^2) across 25 random trials."""
    rng = random.Random(42)
    for _ in range(25):
        n = rng.randint(5, 60)
        gt = {f"R{i}": f"P{rng.randint(1, max(2, n // 3))}" for i in range(n)}
        pred = {f"R{i}": f"E{rng.randint(1, max(2, n // 3))}" for i in range(n)}
        expected = _brute_force_pairwise_counts(gt, pred)
        m = compute_pairwise_f1(gt, pred)
        assert (m.tp, m.fp, m.fn) == expected


# =============================================================================
# Edge Cases & Input Validation
# =============================================================================


def test_edge_all_singletons_zero_division() -> None:
    """When neither ground truth nor predictions contain any pairs, metrics safely return 0.0."""
    gt = {"R1": "P1", "R2": "P2", "R3": "P3"}
    pred = {"R1": "E1", "R2": "E2", "R3": "E3"}
    m = compute_pairwise_f1(gt, pred)
    assert (m.tp, m.fp, m.fn) == (0, 0, 0)
    assert (m.precision, m.recall, m.f1) == (0.0, 0.0, 0.0)


def test_edge_all_predicted_singletons_zero_precision_and_recall() -> None:
    """When ground truth has pairs but predictions are all singletons, TP=0, FP=0, FN>0."""
    gt = {"R1": "P1", "R2": "P1", "R3": "P2"}
    pred = {"R1": "E1", "R2": "E2", "R3": "E3"}
    m = compute_pairwise_f1(gt, pred)
    assert (m.tp, m.fp, m.fn) == (0, 0, 1)
    assert (m.precision, m.recall, m.f1) == (0.0, 0.0, 0.0)


def test_edge_large_single_cluster_collapse_fast_and_exact() -> None:
    """Collapsing 10,000 records into 1 predicted cluster runs in O(N) without OOM."""
    n = 10_000
    gt = {f"R{i}": f"P{i // 2}" for i in range(n)}  # 5,000 pairs -> true_pairs = 5,000
    pred = {f"R{i}": "ONE_BIG_CLUSTER" for i in range(n)}
    m = compute_pairwise_f1(gt, pred)
    total_pairs = (n * (n - 1)) // 2
    assert m.tp == 5_000
    assert m.fp == total_pairs - 5_000
    assert m.fn == 0
    assert m.recall == pytest.approx(1.0)
    assert m.precision == pytest.approx(5_000 / total_pairs)


def test_edge_missing_and_extra_records() -> None:
    """Missing predictions raise under 'error' policy and become singletons under 'singleton'."""
    gt = {"R1": "P1", "R2": "P1", "R3": "P2"}
    partial_pred = {"R1": "E1", "R3": "E3", "EXTRA_1": "E99", "EXTRA_2": "E99"}

    with pytest.raises(ValueError, match="missing 1 record"):
        compute_pairwise_f1(gt, partial_pred, missing_policy="error")

    m = compute_pairwise_f1(gt, partial_pred, missing_policy="singleton")
    assert m.missing_records == 1
    assert m.extra_records_ignored == 2
    assert (m.tp, m.fp, m.fn) == (0, 0, 1)


def test_loader_rejects_duplicates_nulls_and_sealed_csv(tmp_path: Path) -> None:
    """Loader rejects duplicate record IDs, empty entity IDs, and sealed CSV paths."""
    dup_df = pd.DataFrame(
        {"source_record_id": ["R1", "R1"], "predicted_entity_id": ["E1", "E2"]}
    )
    with pytest.raises(ValueError, match="Duplicate source_record_id"):
        normalize_predictions(dup_df)

    bad_csv = tmp_path / "bad_preds.csv"
    bad_csv.write_text("source_record_id,predicted_entity_id\nR1,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty or null predicted_entity_id"):
        load_predictions_from_csv(bad_csv)

    with pytest.raises(PermissionError, match="Refusing to load sealed test"):
        load_dev_ground_truth_from_csv("dataset/splits/test_sealed/ground_truth.csv")

    with pytest.raises(PermissionError, match="Refusing to load sealed test"):
        load_dev_ground_truth_from_csv("dataset/ground_truth.csv")


def test_cli_dev_csv_and_sealed_safeguards(tmp_path: Path) -> None:
    """CLI evaluates dev split from CSV and enforces --confirm-sealed-eval on sealed_test."""
    dev_gt_path = Path("dataset/splits/dev/ground_truth.csv")
    if not dev_gt_path.exists():
        pytest.skip("dev ground_truth.csv not present")

    # Build a synthetic perfect dev predictions CSV in tmp_path
    dev_gt = pd.read_csv(dev_gt_path, dtype=str, keep_default_na=False)
    pred_csv = tmp_path / "dev_preds.csv"
    pd.DataFrame(
        {
            "source_record_id": dev_gt["source_record_id"],
            "predicted_entity_id": "PRED_" + dev_gt["master_patient_id"],
        }
    ).to_csv(pred_csv, index=False)

    out_json = tmp_path / "dev_report.json"
    rc = cli_main(
        [
            "--split",
            "dev",
            "--predictions-csv",
            str(pred_csv),
            "--gt-source",
            "csv",
            "--dev-pair-diagnostics",
            "--output",
            str(out_json),
        ]
    )
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["split"] == "dev"
    assert payload["metrics"]["f1"] == pytest.approx(1.0)
    assert payload["metrics"]["fp"] == 0
    assert payload["metrics"]["fn"] == 0
    assert payload["dev_pair_diagnostics"]["hard_negative_twin"]["accuracy"] == pytest.approx(1.0)

    # CLI must refuse sealed_test without --confirm-sealed-eval
    with pytest.raises(SystemExit):
        cli_main(["--split", "sealed_test", "--predictions-csv", str(pred_csv)])

    # CLI must refuse --gt-source csv for sealed_test
    with pytest.raises(SystemExit):
        cli_main(
            [
                "--split",
                "sealed_test",
                "--predictions-csv",
                str(pred_csv),
                "--gt-source",
                "csv",
                "--confirm-sealed-eval",
            ]
        )


# =============================================================================
# Live PostgreSQL Integration & Evaluator-Role Security Tests
# =============================================================================


def _require_live_db():
    if not ENV_PATH.exists():
        pytest.skip(".env not configured; skipping live PostgreSQL evaluation tests.")
    return get_db_config()


def test_live_db_dev_evaluation_from_matching_run() -> None:
    """End-to-end DB test: matcher role writes a test run into matching.*, evaluator role scores dev split."""
    cfg = _require_live_db()
    dev_gt = load_dev_ground_truth_from_db(cfg)
    assert len(dev_gt) == 20_011

    test_run_id = "__pytest_eval_dev_smoke__"
    # Simulate all-singleton predictions written by MATCHING_DB_USER
    dev_rids = sorted(dev_gt.keys())

    conn_m = connect_matcher(cfg)
    try:
        with conn_m.cursor() as cur:
            cur.execute(
                "DELETE FROM matching.record_entity_assignments WHERE run_id = %s;",
                (test_run_id,),
            )
            cur.execute(
                "DELETE FROM matching.predicted_entities WHERE run_id = %s;",
                (test_run_id,),
            )
            # Bulk insert predicted entities and assignments via matching role
            execute_values(
                cur,
                "INSERT INTO matching.predicted_entities (run_id, predicted_entity_id) VALUES %s;",
                [(test_run_id, f"S_{rid}") for rid in dev_rids],
                page_size=2000,
            )
            execute_values(
                cur,
                "INSERT INTO matching.record_entity_assignments (run_id, source_record_id, predicted_entity_id, confidence_score) VALUES %s;",
                [(test_run_id, rid, f"S_{rid}", 1.0) for rid in dev_rids],
                page_size=2000,
            )
        conn_m.commit()

        # Evaluate via EVAL_DB_USER strictly reading matching.record_entity_assignments + eval.v_dev_ground_truth
        report = evaluate_dev(
            run_id=test_run_id,
            gt_source="db",
            include_dev_pair_diagnostics=True,
            cfg=cfg,
        )
        assert report.split == "dev"
        assert report.metrics.evaluated_records == 20_011
        assert report.metrics.tp == 0
        assert report.metrics.fp == 0
        assert report.metrics.fn == 10_976
        assert report.metrics.f1 == pytest.approx(0.0)
        assert report.dev_pair_diagnostics is not None
        assert report.dev_pair_diagnostics["match"]["errors"] == 10_976
        assert report.dev_pair_diagnostics["hard_negative_twin"]["accuracy"] == pytest.approx(1.0)
    finally:
        with conn_m.cursor() as cur:
            cur.execute(
                "DELETE FROM matching.record_entity_assignments WHERE run_id = %s;",
                (test_run_id,),
            )
            cur.execute(
                "DELETE FROM matching.predicted_entities WHERE run_id = %s;",
                (test_run_id,),
            )
        conn_m.commit()
        conn_m.close()


def test_live_db_sealed_test_evaluation_via_evaluator_role_only() -> None:
    """Verify evaluate_sealed_test reads eval.v_sealed_test_ground_truth strictly as EVAL_DB_USER
    and returns aggregate metrics without exposing any ground-truth IDs.
    """
    cfg = _require_live_db()
    try:
        sealed_gt = load_sealed_test_ground_truth_from_db(cfg)
    except RuntimeError:
        pytest.skip("Sealed test ground truth not loaded (Team Mode database).")

    assert len(sealed_gt) == 40_011

    # Predict every sealed test record as its own singleton (no knowledge of labels)
    singleton_preds = {rid: f"PRED_{rid}" for rid in sealed_gt.keys()}
    report = evaluate_sealed_test(predictions=singleton_preds, cfg=cfg)
    assert report.split == "sealed_test"
    assert report.dev_pair_diagnostics is None
    assert report.metrics.evaluated_records == 40_011
    assert report.metrics.tp == 0
    assert report.metrics.fp == 0
    assert report.metrics.fn > 0

    # Confirm serialized report contains zero master_patient_id leakage
    serialized = json.dumps(report.to_dict())
    assert "PAT_" not in serialized
    assert "master_patient_id" not in serialized


def test_live_db_matching_role_cannot_load_sealed_test_ground_truth() -> None:
    """Even if a misconfigured caller passes MATCHING_DB_USER credentials as eval_user,
    both `_assert_evaluator_session` and PostgreSQL RBAC block access to sealed test GT.
    """
    cfg = _require_live_db()
    spoofed_cfg = DBConfig(
        host=cfg.host,
        port=cfg.port,
        database=cfg.database,
        admin_user=cfg.admin_user,
        admin_password=cfg.admin_password,
        matching_user=cfg.matching_user,
        matching_password=cfg.matching_password,
        eval_user=cfg.matching_user,
        eval_password=cfg.matching_password,
    )
    with pytest.raises((PermissionError, psycopg2.errors.InsufficientPrivilege)):
        load_sealed_test_ground_truth_from_db(spoofed_cfg)
