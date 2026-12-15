"""Unit and API integration tests for Module 4 inference (matcher.py)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.config import Settings
from api.dependencies import get_matcher_dependency, get_settings_dependency
from api.main import app
from api.schemas import CandidateEvidence
from api.services.matcher import RealMatcher
from api.services.score_bands import classify_score
from classifier import (
    DEFAULT_ARTIFACT_PATH,
    FEATURE_NAMES,
    ModelArtifact,
    build_logistic_regression_pipeline,
    extract_feature_matrix,
    load_model_artifact,
    make_created_timestamp,
    records_to_index,
)
from matcher import (
    MLMatchingEngine,
    PatientMatcher,
    adapt_query_record,
    load_ml_matcher,
)


def _corpus_records() -> list[dict[str, object]]:
    return [
        {
            "source_record_id": "CORP_1",
            "patient_name": "John Smith",
            "date_of_birth": "1990-05-12",
            "gender": "M",
            "phone_number": "555-111-2222",
            "address": "10 Main St",
            "insurance_member_number": "MEM100001",
            "source_system": "ehr_a",
            "record_date": "2024-01-01",
        },
        {
            "source_record_id": "CORP_2",
            "patient_name": "Alice Brown",
            "date_of_birth": "1985-08-19",
            "gender": "F",
            "phone_number": "555-333-4444",
            "address": "25 Oak Ave",
            "insurance_member_number": "MEM200002",
            "source_system": "ehr_a",
            "record_date": "2024-01-05",
        },
        {
            "source_record_id": "CORP_3",
            "patient_name": "Bob Miller",
            "date_of_birth": "1972-11-04",
            "gender": "M",
            "phone_number": "555-777-8888",
            "address": "99 Pine Rd",
            "insurance_member_number": "MEM400004",
            "source_system": "ehr_a",
            "record_date": "2024-01-11",
        },
    ]


def _trained_artifact_for_tests() -> ModelArtifact:
    corpus = _corpus_records()
    extra = [
        {
            "source_record_id": "Q_JOHN",
            "patient_name": "Smith, Dr. John",
            "date_of_birth": "1990-05-12",
            "gender": "Male",
            "phone_number": "+1-555-111-2222",
            "address": "10 Main Street",
            "insurance_member_number": "MEM100001",
            "source_system": "claims_b",
            "record_date": "2024-02-01",
        },
        {
            "source_record_id": "Q_ALICE",
            "patient_name": "Brown, Alice",
            "date_of_birth": "19/08/1985",
            "gender": "Female",
            "phone_number": "555-333-4444",
            "address": "25 Oak Avenue",
            "insurance_member_number": "****0002",
            "source_system": "claims_b",
            "record_date": "2024-02-02",
        },
    ]
    idx = records_to_index(corpus + extra)
    pairs = [
        ("Q_JOHN", "CORP_1", 1),
        ("Q_ALICE", "CORP_2", 1),
        ("Q_JOHN", "CORP_2", 0),
        ("Q_JOHN", "CORP_3", 0),
        ("Q_ALICE", "CORP_3", 0),
        ("CORP_1", "CORP_3", 0),
    ]
    X, y = extract_feature_matrix(idx, pairs)
    assert y is not None
    model = build_logistic_regression_pipeline(random_state=42).fit(X, y)
    return ModelArtifact(
        model=model,
        model_type="logistic_regression",
        model_version="test-ml-v1",
        feature_names=FEATURE_NAMES,
        decision_threshold=0.5,
        review_threshold=0.4,
        auto_match_threshold=0.9,
        preprocessing_config={},
        evaluation_metrics={},
        created_at_utc=make_created_timestamp(),
    )


@pytest.fixture(autouse=True)
def reset_api_overrides() -> None:
    yield
    app.dependency_overrides.clear()
    get_settings_dependency().model_copy()


class TestQueryAdaptationAndEngine:
    def test_adapt_query_record_supports_api_and_teammate_schemas(self) -> None:
        qid, adapted = adapt_query_record(
            {
                "record_id": "API_1",
                "first_name": "John",
                "last_name": "Smith",
                "date_of_birth": "1990-05-12",
                "postal_code": "10001",
                "address": "10 Main St",
                "insurance_member_partial": "****1234",
            }
        )
        assert qid == "API_1"
        assert adapted["source_record_id"] == "API_1"
        assert adapted["patient_name"] == "John Smith"
        assert adapted["address"] == "10 Main St 10001"
        assert adapted["insurance_member_number"] == "****1234"

    def test_ml_matching_engine_and_patient_matcher_exclude_self_and_validate(self) -> None:
        artifact = _trained_artifact_for_tests()
        corpus = _corpus_records()
        engine = MLMatchingEngine(artifact, corpus)
        matcher = PatientMatcher(engine)

        assert matcher.mode == "ml"
        assert matcher.model_version == "test-ml-v1"

        results = matcher.find_matches(
            {
                "source_record_id": "CORP_1",
                "patient_name": "Smith, John",
                "date_of_birth": "1990-05-12",
                "phone_number": "555-111-2222",
            },
            k=3,
        )
        # Self-match CORP_1 is excluded.
        assert all(item["record_id"] != "CORP_1" for item in results)

        top = matcher.find_matches(
            {
                "source_record_id": "NEW_Q",
                "patient_name": "Dr. John Smith",
                "date_of_birth": "1990-05-12",
                "gender": "M",
                "phone_number": "555-111-2222",
                "address": "10 Main St",
                "insurance_member_number": "MEM100001",
            },
            k=2,
        )
        assert len(top) == 1
        assert top[0]["record_id"] == "CORP_1"
        assert 0.0 <= top[0]["score"] <= 1.0
        assert set(top[0]["features"].keys()) == set(FEATURE_NAMES)
        CandidateEvidence.model_validate(top[0])

        with pytest.raises(ValueError):
            matcher.find_matches({"patient_name": "John Smith"}, k=0)
        with pytest.raises(ValueError):
            matcher.find_matches({"patient_name": "John Smith"}, k=True)  # type: ignore[arg-type]


class TestFastAPIMatchIntegration:
    def test_match_endpoint_with_persisted_model_artifact(self, tmp_path) -> None:
        from classifier import save_model_artifact

        artifact_path = tmp_path / "matcher.joblib"
        save_model_artifact(_trained_artifact_for_tests(), artifact_path)

        real_matcher = load_ml_matcher(_corpus_records(), artifact_path=artifact_path)
        assert isinstance(real_matcher, RealMatcher)
        app.dependency_overrides[get_matcher_dependency] = lambda: real_matcher

        client = TestClient(app)
        response = client.post(
            "/match",
            json={
                "source_record_id": "API_QUERY_ALICE",
                "patient_name": "Brown, Alice",
                "date_of_birth": "19/08/1985",
                "gender": "Female",
                "phone_number": "555-333-4444",
                "address": "25 Oak Avenue",
                "insurance_member_number": "****0002",
                "k": 3,
            },
        )
        assert response.status_code == 200
        body = response.json()
        assert body["matcher_mode"] == "ml"
        assert body["model_version"] == "test-ml-v1"
        assert body["total_matches"] >= 1
        first = body["matches"][0]
        assert first["record_id"] == "CORP_2"
        assert 0.0 <= first["score"] <= 1.0
        assert first["band"] in {"auto_match", "review", "no_match"}
        assert set(first["features"].keys()) == set(FEATURE_NAMES)
        reason_codes = {r["code"] for r in first["reasons"]}
        assert "NAME_EXACT_MATCH" in reason_codes
        assert "DOB_EXACT_MATCH" in reason_codes
        assert "PHONE_EXACT_MATCH" in reason_codes
        # Partial insurance vs full corpus ID triggers uncertainty/review safety.
        assert len(first["reasons"]) > 0

    def test_persisted_trained_artifact_loads_and_integrates_with_api(self) -> None:
        if not DEFAULT_ARTIFACT_PATH.exists():
            pytest.skip("Trained artifact not present.")
        artifact = load_model_artifact(DEFAULT_ARTIFACT_PATH)
        assert artifact.model_version == "person2-random_forest-v1"
        assert artifact.feature_names == FEATURE_NAMES

        real_matcher = load_ml_matcher(
            _corpus_records(), artifact_path=DEFAULT_ARTIFACT_PATH
        )
        app.dependency_overrides[get_matcher_dependency] = lambda: real_matcher
        client = TestClient(app)

        resp = client.post(
            "/match",
            json={
                "source_record_id": "QUERY_JOHN_LIVE",
                "patient_name": "Dr. John Smith",
                "date_of_birth": "1990-05-12",
                "gender": "Male",
                "phone_number": "+1 (555) 111-2222",
                "address": "10 Main St",
                "insurance_member_number": "MEM100001",
                "k": 3,
            },
        )
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["matcher_mode"] == "ml"
        assert payload["model_version"] == "person2-random_forest-v1"
        assert payload["matches"][0]["record_id"] == "CORP_1"
        assert payload["matches"][0]["score"] >= 0.95
        assert payload["matches"][0]["band"] == "auto_match"
        assert payload["matches"][0]["recommended_action"] == "auto_match_eligible"

    def test_settings_override_coupling_and_unconfigured_503(self, tmp_path) -> None:
        from classifier import save_model_artifact

        artifact_path = tmp_path / "matcher_settings.joblib"
        save_model_artifact(_trained_artifact_for_tests(), artifact_path)

        client = TestClient(app)

        # Unconfigured ML mode still returns HTTP 503.
        app.dependency_overrides[get_settings_dependency] = lambda: Settings(
            matcher_mode="ml"
        )
        unconfigured_resp = client.post(
            "/match", json={"record_id": "SYN_QUERY_HIGH"}
        )
        assert unconfigured_resp.status_code == 503

        # Load matcher without fixed settings so active API Settings always govern band.
        real_matcher = load_ml_matcher(_corpus_records(), artifact_path=artifact_path)
        app.dependency_overrides[get_matcher_dependency] = lambda: real_matcher

        query_payload = {
            "source_record_id": "API_SETTINGS_TEST",
            "patient_name": "Brown, Alice",
            "date_of_birth": "19/08/1985",
            "gender": "Female",
            "phone_number": "555-333-4444",
            "address": "25 Oak Avenue",
            "insurance_member_number": "****0002",
            "k": 3,
        }

        # 1) Default settings
        default_settings = Settings()
        app.dependency_overrides[get_settings_dependency] = lambda: default_settings
        resp_default = client.post("/match", json=query_payload)
        assert resp_default.status_code == 200
        cand_default = resp_default.json()["matches"][0]
        assert (
            cand_default["band"]
            == classify_score(cand_default["score"], default_settings).value
        )

        # 2) Custom overridden API Settings (tighter thresholds -> no auto_match unless >= 0.99)
        strict_settings = Settings(review_threshold=0.20, auto_match_threshold=0.999)
        app.dependency_overrides[get_settings_dependency] = lambda: strict_settings
        resp_strict = client.post("/match", json=query_payload)
        assert resp_strict.status_code == 200
        cand_strict = resp_strict.json()["matches"][0]
        assert (
            cand_strict["band"]
            == classify_score(cand_strict["score"], strict_settings).value
        )

        # 3) Explicit settings passed to load_ml_matcher matching active API Settings
        custom_settings = Settings(review_threshold=0.30, auto_match_threshold=0.80)
        custom_matcher = load_ml_matcher(
            _corpus_records(), artifact_path=artifact_path, settings=custom_settings
        )
        app.dependency_overrides[get_matcher_dependency] = lambda: custom_matcher
        app.dependency_overrides[get_settings_dependency] = lambda: custom_settings
        resp_custom = client.post("/match", json=query_payload)
        assert resp_custom.status_code == 200
        cand_custom = resp_custom.json()["matches"][0]
        assert (
            cand_custom["band"]
            == classify_score(cand_custom["score"], custom_settings).value
        )
