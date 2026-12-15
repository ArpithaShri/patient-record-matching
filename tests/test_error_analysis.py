"""Tests for Module 6 systematic error analysis and blocking performance."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import pytest

from api.config import Settings
from classifier import (
    FEATURE_NAMES,
    ModelArtifact,
    build_logistic_regression_pipeline,
    extract_feature_matrix,
    load_model_artifact,
    make_created_timestamp,
    records_to_index,
)
from evaluation.blocking_analysis import evaluate_blocking_strategies
from evaluation.error_analysis import analyze_pair_errors, assert_safe_dev_path
from scripts.run_error_analysis import _run_chronological_e2e_eval, run_module6_pipeline


def _fixture_records_and_pairs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    records = [
        # Entity E1 (clean match + formatting difference)
        {
            "source_record_id": "R1",
            "patient_name": "John Smith",
            "date_of_birth": "1990-05-12",
            "gender": "M",
            "phone_number": "555-111-2222",
            "address": "10 Main St",
            "insurance_member_number": "MEM100001",
            "source_system": "Hospital A",
            "record_date": "2024-01-01",
        },
        {
            "source_record_id": "R2",
            "patient_name": "Smith, Dr. John",
            "date_of_birth": "12/05/1990",
            "gender": "Male",
            "phone_number": "+1-555-111-2222",
            "address": "10 Main Street",
            "insurance_member_number": "MEM100001",
            "source_system": "Clinic B",
            "record_date": "2024-02-01",
        },
        # Entity E2 vs E3 twin hard-negative + partial insurance
        {
            "source_record_id": "R3",
            "patient_name": "COCHRAN, G.",
            "date_of_birth": "1960-12-07",
            "gender": "Female",
            "phone_number": "555-444-5555",
            "address": "88 Elm St",
            "insurance_member_number": "CENT-4148-****",
            "source_system": "Hospital A",
            "record_date": "2024-01-03",
        },
        {
            "source_record_id": "R4",
            "patient_name": "JILL COCHRAN",
            "date_of_birth": "19601207",
            "gender": "FEMALE",
            "phone_number": "555-444-5555",
            "address": "88 Elm St",
            "insurance_member_number": "CE-414882",
            "source_system": "Clinic B",
            "record_date": "2024-02-03",
        },
        # Entity E4 (lookalike with full insurance conflict + phone conflict)
        {
            "source_record_id": "R5",
            "patient_name": "Alice Brown",
            "date_of_birth": "1985-08-19",
            "gender": "F",
            "phone_number": "555-333-4444",
            "address": "25 Oak Ave",
            "insurance_member_number": "MEM200002",
            "source_system": "Hospital A",
            "record_date": "2024-01-04",
        },
        {
            "source_record_id": "R6",
            "patient_name": "Alice Brown",
            "date_of_birth": "1985-08-19",
            "gender": "F",
            "phone_number": "555-999-8888",
            "address": "25 Oak Ave",
            "insurance_member_number": "MEM999999",
            "source_system": "Clinic B",
            "record_date": "2024-02-04",
        },
        # Entity E1 late record with missing DOB/phone
        {
            "source_record_id": "R7",
            "patient_name": "J Smith",
            "date_of_birth": "",
            "gender": "",
            "phone_number": "",
            "address": "10 Main St",
            "insurance_member_number": "****0001",
            "source_system": "Pharmacy D",
            "record_date": "2024-03-01",
        },
        # Entity E5 totally separate random negative
        {
            "source_record_id": "R8",
            "patient_name": "Zoe Carter",
            "date_of_birth": "1975-11-30",
            "gender": "F",
            "phone_number": "312-808-9090",
            "address": "999 Lake St",
            "insurance_member_number": "MEM888777",
            "source_system": "Laboratory C",
            "record_date": "2024-03-05",
        },
    ]
    pairs = [
        {"record_id_1": "R1", "record_id_2": "R2", "label": 1, "pair_type": "match"},
        {"record_id_1": "R1", "record_id_2": "R7", "label": 1, "pair_type": "match"},
        {
            "record_id_1": "R3",
            "record_id_2": "R4",
            "label": 0,
            "pair_type": "hard_negative_twin",
        },
        {
            "record_id_1": "R5",
            "record_id_2": "R6",
            "label": 0,
            "pair_type": "hard_negative_lookalike",
        },
        {
            "record_id_1": "R1",
            "record_id_2": "R8",
            "label": 0,
            "pair_type": "random_negative",
        },
    ]
    gt = [
        {"source_record_id": "R1", "master_patient_id": "E1"},
        {"source_record_id": "R2", "master_patient_id": "E1"},
        {"source_record_id": "R7", "master_patient_id": "E1"},
        {"source_record_id": "R3", "master_patient_id": "E2"},
        {"source_record_id": "R4", "master_patient_id": "E3"},
        {"source_record_id": "R5", "master_patient_id": "E4"},
        {"source_record_id": "R6", "master_patient_id": "E5"},
        {"source_record_id": "R8", "master_patient_id": "E6"},
    ]
    return pd.DataFrame(records), pd.DataFrame(pairs), pd.DataFrame(gt)


def _trained_test_artifact(records_df: pd.DataFrame) -> ModelArtifact:
    idx = records_to_index(records_df)
    train_pairs = [
        ("R1", "R2", 1),
        ("R1", "R8", 0),
        ("R3", "R8", 0),
        ("R5", "R8", 0),
    ]
    X, y = extract_feature_matrix(idx, train_pairs)
    assert y is not None
    model = build_logistic_regression_pipeline(random_state=42)
    model.fit(X, y)
    return ModelArtifact(
        model=model,
        model_type="logistic_regression",
        model_version="test-m6-v1",
        feature_names=FEATURE_NAMES,
        decision_threshold=0.5,
        review_threshold=0.45,
        auto_match_threshold=0.90,
        preprocessing_config={},
        evaluation_metrics={},
        created_at_utc=make_created_timestamp(),
    )


class TestErrorAnalysis:
    def test_categorizes_errors_hard_negatives_and_protects_raw_pii(
        self, tmp_path: Path
    ) -> None:
        records_df, pairs_df, _ = _fixture_records_and_pairs()
        artifact = _trained_test_artifact(records_df)

        out1 = tmp_path / "run1"
        out2 = tmp_path / "run2"
        res1 = analyze_pair_errors(
            artifact,
            records_df,
            pairs_df,
            settings=Settings(review_threshold=0.45, auto_match_threshold=0.90),
            output_dir=out1,
        )
        res2 = analyze_pair_errors(
            artifact,
            records_df,
            pairs_df,
            settings=Settings(review_threshold=0.45, auto_match_threshold=0.90),
            output_dir=out2,
        )

        assert res1.total_pairs == 5
        assert res1.tp + res1.fp + res1.tn + res1.fn == 5
        # Safety gate prevents twin & lookalike false merges into AUTO_MATCH.
        assert res1.safety_auto_match_fp == 0

        categories = {c.category: c for c in res1.category_metrics}
        assert "hard_negative_twin" in categories
        assert "hard_negative_lookalike" in categories
        assert "conflicting_insurance_identifiers" in categories
        assert "dob_day_month_swap" in categories
        assert "missing_demographic_information" in categories
        assert "partial_identifier_matches" in categories

        # Reproducibility check
        assert res1.to_dict() == res2.to_dict()
        assert (out1 / "error_analysis.csv").read_text(encoding="utf-8") == (
            out2 / "error_analysis.csv"
        ).read_text(encoding="utf-8")

        # Verify zero raw demographic strings appear in error_analysis.csv
        err_csv = pd.read_csv(out1 / "error_analysis.csv")
        forbidden_cols = {
            "patient_name",
            "date_of_birth",
            "phone_number",
            "address",
            "insurance_member_number",
            "master_patient_id",
        }
        assert forbidden_cols.isdisjoint(set(err_csv.columns))
        raw_csv_text = (out1 / "error_analysis.csv").read_text(encoding="utf-8")
        assert "Zoe Carter" not in raw_csv_text
        assert "88 Elm St" not in raw_csv_text


class TestBlockingAndEndToEnd:
    def test_blocking_strategy_contributions_and_trigram_cap(self, tmp_path: Path) -> None:
        records_df, _, gt_df = _fixture_records_and_pairs()
        res = evaluate_blocking_strategies(
            records_df, gt_df, max_trigram_df=500, output_dir=tmp_path
        )
        names = {s.name for s in res.strategies}
        assert {
            "phonetic_surname_birth_year",
            "dob_first_initial",
            "phone_last_7",
            "name_trigram",
            "sorted_name_tokens",
            "combined_hash4",
            "combined_all5_capped",
            "combined_all5_uncapped",
        }.issubset(names)
        assert res.total_true_pairs == 3
        all5 = next(s for s in res.strategies if s.name == "combined_all5_capped")
        assert all5.retrieved_true_pairs == 3
        assert all5.blocking_recall == 1.0
        assert (tmp_path / "blocking_performance.csv").exists()

    def test_end_to_end_incremental_evaluation(self) -> None:
        records_df, _, gt_df = _fixture_records_and_pairs()
        gt_map = dict(zip(gt_df["source_record_id"], gt_df["master_patient_id"]))
        artifact = _trained_test_artifact(records_df)
        report = _run_chronological_e2e_eval(
            records_df=records_df,
            gt_map=gt_map,
            artifact=artifact,
            settings=Settings(review_threshold=0.45, auto_match_threshold=0.90),
            seed_fraction=0.60,
            max_batch_records=None,
            batch_id="pytest_m6_e2e",
        )
        assert report["batch_records"] >= 2
        assert report["entity_metrics_resolved_only"]["fp"] == 0
        assert 0.0 <= report["new_entity_accuracy"] <= 1.0


class TestSafetyAndGuards:
    def test_sealed_test_paths_rejected_and_missing_artifact_fails(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises(ValueError, match="sealed"):
            assert_safe_dev_path("dataset/splits/test/records.csv", "test")
        with pytest.raises(ValueError, match="sealed"):
            assert_safe_dev_path("dataset/splits/test_sealed/ground_truth.csv", "test")
        with pytest.raises(ValueError, match="sealed"):
            run_module6_pipeline(
                dev_records_path=Path("dataset/splits/test/records.csv"),
                output_dir=tmp_path,
            )

        with pytest.raises(FileNotFoundError):
            load_model_artifact(tmp_path / "nonexistent.joblib")

        bad_path = tmp_path / "corrupt.joblib"
        joblib.dump({"not": "a_model"}, bad_path)
        with pytest.raises(TypeError):
            load_model_artifact(bad_path)
