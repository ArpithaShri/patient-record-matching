"""Unit tests for Module 4: Patient Matching Classifier."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from blocking import BlockingConfig
from classifier import (
    EXPECTED_FEATURE_COUNT,
    FEATURE_NAMES,
    ModelArtifact,
    build_labelled_pairs_from_blocking,
    build_logistic_regression_pipeline,
    build_random_forest_pipeline,
    classify_pair,
    evaluate_binary_predictions,
    evaluate_blocking_recall,
    evaluate_by_pair_type,
    extract_feature_matrix,
    ground_truth_to_map,
    load_model_artifact,
    make_created_timestamp,
    predict_pair_score,
    predict_probabilities,
    records_to_index,
    save_model_artifact,
    tune_decision_threshold,
)


def _synthetic_records_and_gt() -> tuple[list[dict[str, object]], list[dict[str, str]]]:
    records = [
        {
            "source_record_id": "R1",
            "patient_name": "John Smith",
            "date_of_birth": "1990-05-12",
            "gender": "M",
            "phone_number": "555-111-2222",
            "address": "10 Main St",
            "insurance_member_number": "MEM100001",
            "source_system": "sys_a",
            "record_date": "2024-01-01",
        },
        {
            "source_record_id": "R2",
            "patient_name": "Smith, Dr. John",
            "date_of_birth": "1990-05-12",
            "gender": "Male",
            "phone_number": "+1 (555) 111-2222",
            "address": "10 Main Street",
            "insurance_member_number": "MEM100001",
            "source_system": "sys_b",
            "record_date": "2024-02-01",
        },
        {
            "source_record_id": "R3",
            "patient_name": "Alice Brown",
            "date_of_birth": "1985-08-19",
            "gender": "F",
            "phone_number": "555-333-4444",
            "address": "25 Oak Ave",
            "insurance_member_number": "MEM200002",
            "source_system": "sys_a",
            "record_date": "2024-01-05",
        },
        {
            "source_record_id": "R4",
            "patient_name": "Brown, Alice",
            "date_of_birth": "19/08/1985",
            "gender": "Female",
            "phone_number": "555-333-4444",
            "address": "25 Oak Avenue",
            "insurance_member_number": "****0002",
            "source_system": "sys_b",
            "record_date": "2024-03-01",
        },
        {
            "source_record_id": "R5",
            "patient_name": "Jane Smith",
            "date_of_birth": "1990-05-12",
            "gender": "F",
            "phone_number": "555-111-9999",
            "address": "10 Main St",
            "insurance_member_number": "MEM300003",
            "source_system": "sys_a",
            "record_date": "2024-01-10",
        },
        {
            "source_record_id": "R6",
            "patient_name": "Bob Miller",
            "date_of_birth": "1972-11-04",
            "gender": "M",
            "phone_number": "555-777-8888",
            "address": "99 Pine Rd",
            "insurance_member_number": "MEM400004",
            "source_system": "sys_a",
            "record_date": "2024-01-11",
        },
    ]
    gt = [
        {"source_record_id": "R1", "master_patient_id": "PAT_1"},
        {"source_record_id": "R2", "master_patient_id": "PAT_1"},
        {"source_record_id": "R3", "master_patient_id": "PAT_2"},
        {"source_record_id": "R4", "master_patient_id": "PAT_2"},
        {"source_record_id": "R5", "master_patient_id": "PAT_3"},
        {"source_record_id": "R6", "master_patient_id": "PAT_4"},
    ]
    return records, gt


def _train_test_artifact() -> tuple[ModelArtifact, list[dict[str, object]]]:
    records, _gt = _synthetic_records_and_gt()
    idx = records_to_index(records)
    pairs = [
        ("R1", "R2", 1),
        ("R3", "R4", 1),
        ("R1", "R5", 0),
        ("R1", "R6", 0),
        ("R3", "R6", 0),
        ("R4", "R5", 0),
    ]
    X, y = extract_feature_matrix(idx, pairs)
    assert y is not None
    pipe = build_logistic_regression_pipeline(random_state=42).fit(X, y)
    artifact = ModelArtifact(
        model=pipe,
        model_type="logistic_regression",
        model_version="test-logreg-v1",
        feature_names=FEATURE_NAMES,
        decision_threshold=0.5,
        review_threshold=0.35,
        auto_match_threshold=0.85,
        preprocessing_config={"imputer": "constant_0", "scaler": "standard"},
        evaluation_metrics={"f1": 1.0},
        created_at_utc=make_created_timestamp(),
    )
    return artifact, records


class TestFeaturePreparationAndBlockingRecall:
    def test_build_labelled_pairs_and_blocking_recall(self) -> None:
        records, gt = _synthetic_records_and_gt()
        labelled, blocking_res, recall_metrics = build_labelled_pairs_from_blocking(
            records, gt, blocking_config=BlockingConfig()
        )
        assert recall_metrics.total_records == 6
        assert recall_metrics.total_true_pairs == 2
        assert recall_metrics.retrieved_true_pairs == 2
        assert recall_metrics.missed_true_pairs == 0
        assert recall_metrics.blocking_recall == pytest.approx(1.0)
        assert len(labelled) == blocking_res.unique_pairs_count
        assert any(lbl == 1 for _, _, lbl in labelled)
        assert any(lbl == 0 for _, _, lbl in labelled)

    def test_extract_feature_matrix_preserves_34_feature_ordering_and_excludes_ids(self) -> None:
        records, _ = _synthetic_records_and_gt()
        idx = records_to_index(pd.DataFrame(records))
        pairs_df = pd.DataFrame(
            [
                {"record_id_1": "R1", "record_id_2": "R2", "label": "1"},
                {"record_id_1": "R1", "record_id_2": "R6", "label": "0"},
            ]
        )
        X, y = extract_feature_matrix(idx, pairs_df)
        assert X.shape == (2, EXPECTED_FEATURE_COUNT)
        assert len(FEATURE_NAMES) == 34
        assert X.dtype == np.float64
        assert np.all(np.isfinite(X))
        assert y is not None and y.tolist() == [1, 0]

        X_unlabelled, y_none = extract_feature_matrix(idx, [("R1", "R2")])
        assert X_unlabelled.shape == (1, 34)
        assert y_none is None

    def test_missing_and_invalid_inputs(self) -> None:
        records, gt = _synthetic_records_and_gt()
        idx = records_to_index(records)

        with pytest.raises(KeyError):
            records_to_index([{"patient_name": "No ID"}])
        with pytest.raises(ValueError):
            records_to_index([{"source_record_id": "R1"}, {"source_record_id": "R1"}])
        with pytest.raises(KeyError):
            extract_feature_matrix(idx, [("R1", "MISSING")])
        with pytest.raises(KeyError):
            ground_truth_to_map([{"source_record_id": "R1"}])

        # Missing demographic fields must produce finite feature vectors.
        idx_missing = records_to_index(
            [
                {"source_record_id": "M1", "patient_name": None},
                {"source_record_id": "M2", "patient_name": np.nan},
            ]
        )
        X_miss, _ = extract_feature_matrix(idx_missing, [("M1", "M2")])
        assert np.all(np.isfinite(X_miss))

        _, blocking_res, _ = build_labelled_pairs_from_blocking(records, gt)
        incomplete_gt = {"R1": "P1"}
        with pytest.raises(KeyError):
            evaluate_blocking_recall(blocking_res, incomplete_gt)


class TestTrainingEvaluationAndThresholdTuning:
    def test_logistic_regression_and_random_forest_fit_and_predict(self) -> None:
        records, _ = _synthetic_records_and_gt()
        idx = records_to_index(records)
        pairs = [
            ("R1", "R2", 1),
            ("R3", "R4", 1),
            ("R1", "R5", 0),
            ("R1", "R6", 0),
            ("R3", "R6", 0),
            ("R4", "R5", 0),
        ]
        X, y = extract_feature_matrix(idx, pairs)
        assert y is not None

        for pipeline in (
            build_logistic_regression_pipeline(random_state=42),
            build_random_forest_pipeline(n_estimators=25, random_state=42),
        ):
            pipeline.fit(X, y)
            # Imputer handles any unexpected NaNs safely at inference time.
            X_with_nan = X.copy()
            X_with_nan[0, 0] = np.nan
            probs = predict_probabilities(pipeline, X_with_nan)
            assert probs.shape == (6,)
            assert np.all((probs >= 0.0) & (probs <= 1.0))

    def test_evaluation_threshold_tuning_and_per_category_metrics(self) -> None:
        y_true = np.array([1, 1, 0, 0, 0, 0])
        y_prob = np.array([0.92, 0.78, 0.65, 0.40, 0.20, 0.05])
        pair_types = [
            "match",
            "match",
            "hard_negative_twin",
            "hard_negative_family",
            "hard_negative_lookalike",
            "random_negative",
        ]

        metrics = evaluate_binary_predictions(y_true, y_prob, threshold=0.70)
        assert metrics.tp == 2
        assert metrics.fp == 0
        assert metrics.fn == 0
        assert metrics.tn == 4
        assert metrics.f1 == pytest.approx(1.0)
        assert metrics.pr_auc == pytest.approx(1.0)
        assert metrics.roc_auc == pytest.approx(1.0)

        best_thr, tuned = tune_decision_threshold(y_true, y_prob)
        assert 0.65 < best_thr <= 0.78
        assert tuned.f1 == pytest.approx(1.0)

        by_type = evaluate_by_pair_type(y_true, y_prob, pair_types, threshold=0.50)
        assert by_type["hard_negative_twin"]["fp"] == 1
        assert by_type["hard_negative_twin"]["false_positive_rate"] == pytest.approx(1.0)
        assert by_type["random_negative"]["fp"] == 0
        assert by_type["match"]["recall"] == pytest.approx(1.0)


class TestPersistenceAndPairClassification:
    def test_save_and_load_model_artifact_roundtrip(self, tmp_path: Path) -> None:
        artifact, records = _train_test_artifact()
        out_path = tmp_path / "model.joblib"
        save_model_artifact(artifact, out_path)

        meta_path = tmp_path / "model.metadata.json"
        assert out_path.exists()
        assert meta_path.exists()
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta["model_version"] == "test-logreg-v1"
        assert tuple(meta["feature_names"]) == FEATURE_NAMES

        loaded = load_model_artifact(out_path)
        assert loaded.model_version == artifact.model_version
        assert loaded.decision_threshold == artifact.decision_threshold
        assert loaded.feature_names == FEATURE_NAMES

        score_orig, feat_orig = predict_pair_score(artifact, records[0], records[1])
        score_loaded, feat_loaded = predict_pair_score(loaded, records[0], records[1])
        assert score_orig == pytest.approx(score_loaded)
        assert feat_orig == feat_loaded

        res_match = classify_pair(loaded, records[0], records[1])
        res_non_match = classify_pair(loaded, records[0], records[5])
        assert res_match["score"] > res_non_match["score"]
        assert res_match["is_match"] is True
        assert res_non_match["is_match"] is False
        assert res_match["band"] in {"auto_match", "review", "no_match"}

    def test_validation_and_missing_artifact_errors(self, tmp_path: Path) -> None:
        artifact, _ = _train_test_artifact()

        with pytest.raises(FileNotFoundError):
            load_model_artifact(tmp_path / "missing.joblib")

        with pytest.raises(ValueError):
            ModelArtifact(
                model=artifact.model,
                model_type="logistic_regression",
                model_version="v1",
                feature_names=FEATURE_NAMES[:-1],
                decision_threshold=0.5,
                review_threshold=0.3,
                auto_match_threshold=0.9,
                preprocessing_config={},
                evaluation_metrics={},
                created_at_utc="2026-01-01T00:00:00Z",
            )

        with pytest.raises(ValueError):
            ModelArtifact(
                model=artifact.model,
                model_type="logistic_regression",
                model_version="v1",
                feature_names=FEATURE_NAMES,
                decision_threshold=1.0,
                review_threshold=0.3,
                auto_match_threshold=0.9,
                preprocessing_config={},
                evaluation_metrics={},
                created_at_utc="2026-01-01T00:00:00Z",
            )

        with pytest.raises(ValueError):
            predict_probabilities(artifact.model, np.zeros((2, 5)))
