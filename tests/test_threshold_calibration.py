"""Tests for Module 6 threshold calibration analysis."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from api.config import Settings
from classifier import (
    FEATURE_NAMES,
    ModelArtifact,
    build_logistic_regression_pipeline,
    extract_feature_matrix,
    make_created_timestamp,
    records_to_index,
)
from evaluation.threshold_calibration import calibrate_thresholds


def _calibration_fixture() -> tuple[pd.DataFrame, pd.DataFrame, ModelArtifact]:
    records = pd.DataFrame(
        [
            {
                "source_record_id": "A1",
                "patient_name": "Elena Rostova",
                "date_of_birth": "1998-07-21",
                "gender": "F",
                "phone_number": "312-901-4455",
                "address": "700 Lake Shore Dr",
                "insurance_member_number": "BCBS-881234",
            },
            {
                "source_record_id": "A2",
                "patient_name": "Rostova, Elena",
                "date_of_birth": "21/07/1998",
                "gender": "Female",
                "phone_number": "312.901.4455",
                "address": "700 Lake Shore Drive",
                "insurance_member_number": "BCBS-881234",
            },
            {
                "source_record_id": "B1",
                "patient_name": "Daniel Kim",
                "date_of_birth": "1984-03-10",
                "gender": "M",
                "phone_number": "415-222-3333",
                "address": "12 Market St",
                "insurance_member_number": "MEM300111",
            },
            {
                "source_record_id": "B2",
                "patient_name": "Daniel Kim",
                "date_of_birth": "1984-03-10",
                "gender": "M",
                "phone_number": "415-222-9999",
                "address": "12 Market St",
                "insurance_member_number": "MEM999111",
            },
            {
                "source_record_id": "C1",
                "patient_name": "Nora Hayes",
                "date_of_birth": "1970-01-02",
                "gender": "F",
                "phone_number": "206-555-0100",
                "address": "50 Pike Pl",
                "insurance_member_number": "MEM555111",
            },
        ]
    )
    pairs = pd.DataFrame(
        [
            {"record_id_1": "A1", "record_id_2": "A2", "label": 1, "pair_type": "match"},
            {
                "record_id_1": "B1",
                "record_id_2": "B2",
                "label": 0,
                "pair_type": "hard_negative_lookalike",
            },
            {
                "record_id_1": "A1",
                "record_id_2": "C1",
                "label": 0,
                "pair_type": "random_negative",
            },
        ]
    )
    idx = records_to_index(records)
    X, y = extract_feature_matrix(idx, [("A1", "A2", 1), ("A1", "C1", 0), ("B1", "C1", 0)])
    assert y is not None
    model = build_logistic_regression_pipeline(random_state=42)
    model.fit(X, y)
    artifact = ModelArtifact(
        model=model,
        model_type="logistic_regression",
        model_version="test-cal-v1",
        feature_names=FEATURE_NAMES,
        decision_threshold=0.60,
        review_threshold=0.4472,
        auto_match_threshold=0.9094,
        preprocessing_config={},
        evaluation_metrics={},
        created_at_utc=make_created_timestamp(),
    )
    return records, pairs, artifact


def test_threshold_comparison_selection_and_non_mutation(tmp_path: Path) -> None:
    records, pairs, artifact = _calibration_fixture()
    orig_settings = Settings()

    res = calibrate_thresholds(
        artifact,
        records,
        pairs,
        settings=orig_settings,
        output_dir=tmp_path,
    )
    assert res.total_pairs == 3
    assert 0.0 <= res.pr_auc <= 1.0
    assert 0.0 <= res.roc_auc <= 1.0
    assert res.to_dict()["auto_applied"] is False

    # Production settings & artifact metadata thresholds must never be mutated automatically.
    assert orig_settings.review_threshold == 0.65
    assert orig_settings.auto_match_threshold == 0.95
    assert artifact.review_threshold == 0.4472
    assert artifact.auto_match_threshold == 0.9094

    # Recommended policy prioritizes zero safety-gated false-positive auto merges.
    assert res.recommended_row.safe_auto_fp == 0
    assert (tmp_path / "threshold_calibration.csv").exists()

    labels = {row.label for row in res.rows}
    assert "api_default" in labels
    assert "model_metadata" in labels


def test_invalid_threshold_pairs_rejected() -> None:
    records, pairs, artifact = _calibration_fixture()
    with pytest.raises(ValueError, match="Invalid thresholds"):
        calibrate_thresholds(
            artifact,
            records,
            pairs,
            threshold_pairs=[("inverted", 0.95, 0.80)],
        )
