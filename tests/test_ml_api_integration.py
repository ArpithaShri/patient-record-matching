"""Tests for real ML matcher dependency wiring, thresholds, linking API, and E2E workflow."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from api.config import Settings
from api.dependencies import (
    clear_runtime_caches,
    get_review_service_dependency,
    get_settings_dependency,
)
from api.main import app
from api.repositories.review_repository import InMemoryReviewRepository
from api.services.review_service import ReviewService
from classifier import FEATURE_NAMES, ModelArtifact, save_model_artifact
from features import extract_pair_features

AUTH_HEADERS = {"X-Review-API-Key": "ml-api-test-key"}


def _seed_records() -> list[dict[str, str]]:
    return [
        {
            "source_record_id": "SEED_REC_001",
            "patient_name": "Elena Rostova",
            "date_of_birth": "1982-04-19",
            "gender": "Female",
            "phone_number": "555-301-8899",
            "address": "412 Oak Avenue",
            "insurance_member_number": "INS-88441122",
            "source_system": "Hospital A",
            "record_date": "2024-01-10",
        },
        {
            "source_record_id": "SEED_REC_002",
            "patient_name": "Marcus Vance",
            "date_of_birth": "1975-11-02",
            "gender": "Male",
            "phone_number": "555-822-1044",
            "address": "78 Pine Road",
            "insurance_member_number": "INS-11993377",
            "source_system": "Clinic B",
            "record_date": "2024-01-12",
        },
    ]


def _train_synthetic_artifact(artifact_path: Path, version: str = "test-rf-v1") -> Path:
    r1 = _seed_records()[0]
    r1_dup = {
        **r1,
        "source_record_id": "SEED_REC_001B",
        "patient_name": "Rostova, Elena",
        "phone_number": "1-555-301-8899",
    }
    r2 = _seed_records()[1]
    twin_r1 = {
        "source_record_id": "SEED_TWIN_001",
        "patient_name": "Sonia Rostova",
        "date_of_birth": "1982-04-19",
        "gender": "Female",
        "phone_number": "555-301-8899",
        "address": "412 Oak Avenue",
        "insurance_member_number": "INS-99990000",
        "source_system": "Clinic B",
        "record_date": "2024-01-11",
    }
    pos_feat = extract_pair_features(r1, r1_dup)
    neg_feat = extract_pair_features(r1, r2)
    hard_neg_feat = extract_pair_features(r1, twin_r1)
    X = np.array(
        [
            [float(pos_feat[name]) for name in FEATURE_NAMES],
            [float(pos_feat[name]) for name in FEATURE_NAMES],
            [float(neg_feat[name]) for name in FEATURE_NAMES],
            [float(hard_neg_feat[name]) for name in FEATURE_NAMES],
        ],
        dtype=np.float64,
    )
    y = np.array([1, 1, 0, 0], dtype=np.int64)
    model = Pipeline([("clf", RandomForestClassifier(n_estimators=25, random_state=42))])
    model.fit(X, y)
    artifact = ModelArtifact(
        model=model,
        model_type="random_forest",
        model_version=version,
        feature_names=FEATURE_NAMES,
        decision_threshold=0.60,
        review_threshold=0.45,
        auto_match_threshold=0.80,
        preprocessing_config={},
        evaluation_metrics={"dev_f1": 1.0},
        created_at_utc="2026-12-15T00:00:00Z",
    )
    return save_model_artifact(artifact, artifact_path)


def test_ml_matcher_missing_artifact_and_version_mismatch_return_503(
    tmp_path: Path,
) -> None:
    corpus_csv = tmp_path / "corpus.csv"
    pd.DataFrame(_seed_records()).to_csv(corpus_csv, index=False)
    artifact_path = _train_synthetic_artifact(tmp_path / "model.joblib", version="real-v1")

    clear_runtime_caches()
    try:
        # 1. Missing model artifact -> 503 (never falls back to stub)
        app.dependency_overrides[get_settings_dependency] = lambda: Settings(
            matcher_mode="ml",
            model_artifact_path=str(tmp_path / "does_not_exist.joblib"),
            matcher_corpus_path=str(corpus_csv),
        )
        with TestClient(app) as client:
            resp = client.post("/match", json={"patient_name": "Elena Rostova"})
            assert resp.status_code == 503
            assert "not found" in resp.json()["detail"].lower()

        # 2. Invalid model_version -> 503
        app.dependency_overrides[get_settings_dependency] = lambda: Settings(
            matcher_mode="ml",
            model_artifact_path=str(artifact_path),
            model_version="wrong-version",
            matcher_corpus_path=str(corpus_csv),
        )
        with TestClient(app) as client:
            resp = client.post("/match", json={"patient_name": "Elena Rostova"})
            assert resp.status_code == 503
            assert "MODEL_VERSION" in resp.json()["detail"]
    finally:
        app.dependency_overrides.clear()
        clear_runtime_caches()


def test_ml_matcher_api_scores_real_candidates_and_honors_threshold_overrides(
    tmp_path: Path,
) -> None:
    corpus_csv = tmp_path / "corpus.csv"
    pd.DataFrame(_seed_records()).to_csv(corpus_csv, index=False)
    artifact_path = _train_synthetic_artifact(tmp_path / "model.joblib", version="real-v2")

    clear_runtime_caches()
    try:
        app.dependency_overrides[get_settings_dependency] = lambda: Settings(
            matcher_mode="ml",
            model_artifact_path=str(artifact_path),
            model_version="real-v2",
            matcher_corpus_path=str(corpus_csv),
            review_threshold=0.50,
            auto_match_threshold=0.80,
        )
        with TestClient(app) as client:
            resp = client.post(
                "/match",
                json={
                    "source_record_id": "Q_ELENA",
                    "patient_name": "Rostova, Elena",
                    "date_of_birth": "1982-04-19",
                    "gender": "F",
                    "phone_number": "5553018899",
                    "address": "412 Oak Ave",
                    "insurance_member_number": "INS-88441122",
                    "k": 3,
                },
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["matcher_mode"] == "ml"
            assert body["model_version"] == "real-v2"
            assert body["total_matches"] >= 1
            top = body["matches"][0]
            assert top["record_id"] == "SEED_REC_001"
            assert top["band"] == "auto_match"

            # Override thresholds strictly higher without rebuilding artifact/corpus
            app.dependency_overrides[get_settings_dependency] = lambda: Settings(
                matcher_mode="ml",
                model_artifact_path=str(artifact_path),
                model_version="real-v2",
                matcher_corpus_path=str(corpus_csv),
                review_threshold=0.50,
                auto_match_threshold=0.9999,
            )
            resp2 = client.post(
                "/match",
                json={
                    "source_record_id": "Q_ELENA",
                    "patient_name": "Rostova, Elena",
                    "date_of_birth": "1982-04-19",
                    "gender": "F",
                    "phone_number": "5553018899",
                    "address": "412 Oak Ave",
                    "insurance_member_number": "INS-88441122",
                },
            )
            assert resp2.status_code == 200
            top2 = resp2.json()["matches"][0]
            if top2["score"] < 0.9999:
                assert top2["band"] == "review"
    finally:
        app.dependency_overrides.clear()
        clear_runtime_caches()


def test_end_to_end_batch_link_review_approve_reject_reconcile_and_entities(
    tmp_path: Path,
) -> None:
    artifact_path = _train_synthetic_artifact(tmp_path / "model.joblib", version="e2e-v1")
    state_path = tmp_path / "entity_index_state.json"
    eval_summary = tmp_path / "eval_summary.json"
    eval_summary.write_text('{"dev_f1": 0.97, "blocking_recall": 0.98}', encoding="utf-8")

    review_repo = InMemoryReviewRepository()
    review_service = ReviewService(review_repo)
    settings = Settings(
        matcher_mode="ml",
        model_artifact_path=str(artifact_path),
        model_version="e2e-v1",
        entity_index_state_path=str(state_path),
        evaluation_summary_path=str(eval_summary),
        review_api_key="ml-api-test-key",
        reviewer_id="lead-reviewer",
        review_threshold=0.45,
        auto_match_threshold=0.80,
    )

    clear_runtime_caches()
    app.dependency_overrides[get_settings_dependency] = lambda: settings
    app.dependency_overrides[get_review_service_dependency] = lambda: review_service

    try:
        with TestClient(app) as client:
            # Batch 1: seed distinct patient
            seed_resp = client.post(
                "/link-batch",
                json={
                    "batch_id": "batch_seed_1",
                    "run_id": "run_e2e",
                    "records": [_seed_records()[0]],
                },
            )
            assert seed_resp.status_code == 200
            seed_body = seed_resp.json()
            assert seed_body["new_entities"] == 1
            seed_entity_id = seed_body["decisions"][0]["assigned_entity_id"]
            assert seed_entity_id is not None

            # Batch 2: incoming conflicting-insurance exact-demographic candidate -> MANUAL_REVIEW
            conflict_resp = client.post(
                "/link-batch",
                json={
                    "batch_id": "batch_conflict_2",
                    "run_id": "run_e2e",
                    "records": [
                        {
                            "source_record_id": "INC_REVIEW_001",
                            "patient_name": "Elena Rostova",
                            "date_of_birth": "1982-04-19",
                            "gender": "Female",
                            "phone_number": "555-301-8899",
                            "address": "412 Oak Avenue",
                            "insurance_member_number": "INS-77776666",
                            "source_system": "Lab C",
                            "record_date": "2024-02-01",
                        }
                    ],
                },
            )
            assert conflict_resp.status_code == 200
            conflict_body = conflict_resp.json()
            assert conflict_body["manual_review"] == 1
            assert conflict_body["enqueued_reviews"] == 1
            review_id = conflict_body["decisions"][0]["review_id"]
            assert review_id is not None

            # Approve review via API -> automatic reconciliation updates EntityIndex
            decision_resp = client.post(
                f"/review-queue/{review_id}/decision",
                headers=AUTH_HEADERS,
                json={
                    "decision": "approve",
                    "decision_reason": "Policy renewed; verified same Elena Rostova.",
                },
            )
            assert decision_resp.status_code == 200
            decision_body = decision_resp.json()
            assert decision_body["status"] == "approved"
            assert decision_body["reconciliation_status"] == "completed"
            assert decision_body["assigned_entity_id"] == seed_entity_id

            # Inspect Entity Explorer endpoints
            entities_resp = client.get("/entities")
            assert entities_resp.status_code == 200
            assert entities_resp.json()["total"] == 1
            detail_resp = client.get(f"/entities/{seed_entity_id}")
            assert detail_resp.status_code == 200
            assert detail_resp.json()["record_ids"] == ["INC_REVIEW_001", "SEED_REC_001"]

            # Batch 3: another manual-review candidate that gets REJECTED
            rej_batch = client.post(
                "/link-batch",
                json={
                    "batch_id": "batch_reject_3",
                    "run_id": "run_e2e",
                    "records": [
                        {
                            "source_record_id": "INC_REJECT_002",
                            "patient_name": "Sonia Rostova",
                            "date_of_birth": "1982-04-19",
                            "gender": "Female",
                            "phone_number": "555-301-8899",
                            "address": "412 Oak Avenue",
                            "insurance_member_number": "INS-99990000",
                            "source_system": "Clinic B",
                            "record_date": "2024-02-05",
                        }
                    ],
                },
            )
            assert rej_batch.status_code == 200
            rej_decision = rej_batch.json()["decisions"][0]
            if rej_decision["outcome"] == "MANUAL_REVIEW":
                rej_review_id = rej_decision["review_id"]
                rej_post = client.post(
                    f"/review-queue/{rej_review_id}/decision",
                    headers=AUTH_HEADERS,
                    json={
                        "decision": "reject",
                        "decision_reason": "Twin sister with distinct full insurance.",
                    },
                )
                assert rej_post.status_code == 200
                rej_body = rej_post.json()
                assert rej_body["status"] == "rejected"
                assert rej_body["reconciliation_status"] == "completed"
                assert rej_body["assigned_entity_id"] != seed_entity_id

                # Re-running /reviews/reconcile on completed reviews is cleanly idempotent
                reconcile_resp = client.post(
                    "/reviews/reconcile",
                    headers=AUTH_HEADERS,
                    json={"review_ids": [review_id, rej_review_id]},
                )
                assert reconcile_resp.status_code == 200
                assert reconcile_resp.json()["idempotent_replays"] == 2
                assert reconcile_resp.json()["failed"] == 0

            # Evaluation summary endpoint
            eval_resp = client.get("/evaluation/summary")
            assert eval_resp.status_code == 200
            assert eval_resp.json()["dev_f1"] == 0.97
            assert state_path.exists()
    finally:
        app.dependency_overrides.clear()
        clear_runtime_caches()


def test_ml_endpoints_require_ml_mode_without_stub_fallback() -> None:
    clear_runtime_caches()
    app.dependency_overrides[get_settings_dependency] = lambda: Settings(matcher_mode="stub")
    try:
        with TestClient(app) as client:
            resp = client.post(
                "/link-batch",
                json={"records": [{"source_record_id": "S1", "patient_name": "Alice"}]},
            )
            assert resp.status_code == 503
            assert "MATCHER_MODE=ml" in resp.json()["detail"]
    finally:
        app.dependency_overrides.clear()
        clear_runtime_caches()


def test_reconcile_retry_recovers_failed_reconciliation_without_losing_decision(
    tmp_path: Path,
) -> None:
    artifact_path = _train_synthetic_artifact(tmp_path / "model.joblib", version="retry-v1")
    review_repo = InMemoryReviewRepository()
    review_service = ReviewService(review_repo)
    settings = Settings(
        matcher_mode="ml",
        model_artifact_path=str(artifact_path),
        model_version="retry-v1",
        entity_index_state_path=str(tmp_path / "state.json"),
        review_api_key="ml-api-test-key",
        reviewer_id="lead-reviewer",
    )
    clear_runtime_caches()
    app.dependency_overrides[get_settings_dependency] = lambda: settings
    app.dependency_overrides[get_review_service_dependency] = lambda: review_service

    try:
        with TestClient(app) as client:
            seed_resp = client.post(
                "/link-batch",
                json={"batch_id": "seed_retry", "records": [_seed_records()[0]]},
            )
            seed_entity_id = seed_resp.json()["decisions"][0]["assigned_entity_id"]

            # Enqueue a candidate directly via ReviewService whose incoming record
            # is not yet registered in EntityIndex -> initial auto-reconcile fails.
            queued = review_service.enqueue(
                {
                    "record_a": "MISSING_INC_001",
                    "record_b": "SEED_REC_001",
                    "target_entity_id": seed_entity_id,
                    "score": 0.85,
                    "raw_band": "review",
                    "recommended_action": "manual_review",
                    "reasons": [],
                    "safety_flags": [],
                    "features": {"name_jaro_winkler": 0.94},
                    "model_version": "retry-v1",
                    "matcher_mode": "ml",
                }
            )
            dec_resp = client.post(
                f"/review-queue/{queued.review_id}/decision",
                headers=AUTH_HEADERS,
                json={"decision": "approve", "decision_reason": "Verified patient."},
            )
            assert dec_resp.status_code == 200
            dec_body = dec_resp.json()
            assert dec_body["status"] == "approved"
            assert dec_body["reconciliation_status"] == "failed"
            assert dec_body["reconciliation_error"] is not None

            # Supply the missing record into EntityIndex and retry /reviews/reconcile
            from api.dependencies import get_linking_runtime_dependency

            runtime = get_linking_runtime_dependency(settings)
            runtime.entity_index.mark_pending_review(
                "MISSING_INC_001",
                {
                    "record": {
                        **_seed_records()[0],
                        "source_record_id": "MISSING_INC_001",
                    }
                },
            )
            retry_resp = client.post("/reviews/reconcile", headers=AUTH_HEADERS, json={})
            assert retry_resp.status_code == 200
            retry_body = retry_resp.json()
            assert retry_body["approved_linked"] == 1
            assert retry_body["failed"] == 0
            assert retry_body["items"][0]["assigned_entity_id"] == seed_entity_id
            assert review_service.get_review(queued.review_id).reconciliation_status == "completed"
    finally:
        app.dependency_overrides.clear()
        clear_runtime_caches()


def test_real_trained_artifact_dev_slice_end_to_end(tmp_path: Path) -> None:
    artifact_file = Path("artifacts/models/patient_matcher_model.joblib")
    dev_records_file = Path("dataset/splits/dev/records.csv")
    if not artifact_file.exists() or not dev_records_file.exists():
        pytest.skip("Production artifact or synthetic dev split unavailable in checkout.")

    dev_df = pd.read_csv(dev_records_file, dtype=str).fillna("").head(25)
    corpus_csv = tmp_path / "dev_corpus_25.csv"
    dev_df.iloc[:20].to_csv(corpus_csv, index=False)

    review_service = ReviewService(InMemoryReviewRepository())
    settings = Settings(
        matcher_mode="ml",
        model_artifact_path=str(artifact_file),
        model_version="person2-random_forest-v1",
        matcher_corpus_path=str(corpus_csv),
        entity_index_state_path=str(tmp_path / "prod_dev_state.json"),
        review_api_key="ml-api-test-key",
        reviewer_id="dev-auditor",
    )
    clear_runtime_caches()
    app.dependency_overrides[get_settings_dependency] = lambda: settings
    app.dependency_overrides[get_review_service_dependency] = lambda: review_service
    try:
        with TestClient(app) as client:
            first_row = dev_df.iloc[0].to_dict()
            match_resp = client.post(
                "/match",
                json={
                    "source_record_id": f"{first_row['source_record_id']}_QUERY",
                    "patient_name": first_row["patient_name"],
                    "date_of_birth": first_row["date_of_birth"] or None,
                    "phone_number": first_row["phone_number"] or None,
                },
            )
            assert match_resp.status_code == 200
            assert match_resp.json()["matcher_mode"] == "ml"
            assert match_resp.json()["model_version"] == "person2-random_forest-v1"
            assert any(
                m["record_id"] == first_row["source_record_id"]
                for m in match_resp.json()["matches"]
            )

            batch_resp = client.post(
                "/link-batch",
                json={
                    "batch_id": "real_dev_5",
                    "records": dev_df.iloc[20:25].to_dict(orient="records"),
                },
            )
            assert batch_resp.status_code == 200
            assert batch_resp.json()["total_records"] == 5
            assert batch_resp.json()["model_version"] == "person2-random_forest-v1"
    finally:
        app.dependency_overrides.clear()
        clear_runtime_caches()


def test_settings_derives_matcher_database_url_from_pg_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PGHOST", "127.0.0.1")
    monkeypatch.setenv("PGPORT", "5432")
    monkeypatch.setenv("PGDATABASE", "patient_matching")
    monkeypatch.setenv("MATCHING_DB_USER", "track_e_matcher")
    monkeypatch.setenv("MATCHING_DB_PASSWORD", "s@fe/p@ss#1")

    derived = Settings(_env_file=None)
    assert derived.database_url is not None
    rendered = derived.database_url.get_secret_value()
    assert rendered.startswith("postgresql+psycopg2://track_e_matcher:")
    assert "@127.0.0.1:5432/patient_matching" in rendered
