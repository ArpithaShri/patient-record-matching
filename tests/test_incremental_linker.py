"""Comprehensive tests for Module 5 Incremental Patient Entity Linking."""

from __future__ import annotations

from pathlib import Path

import joblib
import pytest

from api.config import Settings
from api.repositories.review_repository import InMemoryReviewRepository
from api.schemas import ReasonCode, ReviewStatus
from api.services.review_service import ReviewService
from classifier import (
    DEFAULT_ARTIFACT_PATH,
    FEATURE_NAMES,
    ModelArtifact,
    build_logistic_regression_pipeline,
    extract_feature_matrix,
    make_created_timestamp,
    records_to_index,
)
from entity_index import DuplicateEntityRecordError, EntityIndex
from incremental_linker import (
    BatchConflictError,
    DuplicateBatchRecordError,
    IncrementalLinker,
    InvalidBatchRecordError,
    LinkDecision,
)
from scripts.run_incremental_linking import (
    _assert_not_sealed_path,
    run_dev_incremental_simulation,
)


def _seed_records() -> list[dict[str, object]]:
    return [
        {
            "source_record_id": "SEED_JOHN",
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
            "source_record_id": "SEED_ALICE",
            "patient_name": "Alice Brown",
            "date_of_birth": "1985-08-19",
            "gender": "F",
            "phone_number": "555-333-4444",
            "address": "25 Oak Ave",
            "insurance_member_number": "MEM200002",
            "source_system": "Clinic B",
            "record_date": "2024-01-02",
        },
        {
            "source_record_id": "SEED_TWIN_A",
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
            "source_record_id": "SEED_AMB_1",
            "patient_name": "David Lee",
            "date_of_birth": "1979-03-14",
            "gender": "M",
            "phone_number": "555-777-1111",
            "address": "42 Pine Rd",
            "insurance_member_number": "MEM777111",
            "source_system": "Hospital A",
            "record_date": "2024-01-04",
        },
        {
            "source_record_id": "SEED_AMB_2",
            "patient_name": "David Lee",
            "date_of_birth": "1979-03-14",
            "gender": "M",
            "phone_number": "555-777-2222",
            "address": "42 Pine Rd",
            "insurance_member_number": "MEM777222",
            "source_system": "Clinic B",
            "record_date": "2024-01-05",
        },
    ]


def _seed_entity_map() -> dict[str, str]:
    return {
        "SEED_JOHN": "MP_JOHN",
        "SEED_ALICE": "MP_ALICE",
        "SEED_TWIN_A": "MP_TWIN",
        "SEED_AMB_1": "MP_DAVID_1",
        "SEED_AMB_2": "MP_DAVID_2",
    }


def _synthetic_trained_artifact() -> ModelArtifact:
    corpus = _seed_records() + [
        {
            "source_record_id": "POS_JOHN",
            "patient_name": "Smith, Dr. John",
            "date_of_birth": "1990-05-12",
            "gender": "Male",
            "phone_number": "+1-555-111-2222",
            "address": "10 Main Street",
            "insurance_member_number": "MEM100001",
            "source_system": "Clinic B",
            "record_date": "2024-02-01",
        },
        {
            "source_record_id": "POS_ALICE",
            "patient_name": "Brown, Alice",
            "date_of_birth": "19/08/1985",
            "gender": "Female",
            "phone_number": "555.333.4444",
            "address": "25 Oak Avenue",
            "insurance_member_number": "MEM200002",
            "source_system": "Hospital A",
            "record_date": "2024-02-02",
        },
        {
            "source_record_id": "POS_DAVID",
            "patient_name": "Lee, David",
            "date_of_birth": "19790314",
            "gender": "MALE",
            "phone_number": "",
            "address": "42 Pine Road",
            "insurance_member_number": "",
            "source_system": "Pharmacy D",
            "record_date": "2024-02-03",
        },
    ]
    idx = records_to_index(corpus)
    pairs = [
        ("POS_JOHN", "SEED_JOHN", 1),
        ("POS_ALICE", "SEED_ALICE", 1),
        ("POS_DAVID", "SEED_AMB_1", 1),
        ("SEED_JOHN", "SEED_ALICE", 0),
        ("SEED_JOHN", "SEED_AMB_1", 0),
        ("SEED_ALICE", "SEED_TWIN_A", 0),
        ("SEED_AMB_1", "SEED_TWIN_A", 0),
    ]
    X, y = extract_feature_matrix(idx, pairs)
    assert y is not None
    pipeline = build_logistic_regression_pipeline(random_state=42)
    pipeline.set_params(classifier__C=50.0)
    pipeline.fit(X, y)
    return ModelArtifact(
        model=pipeline,
        model_type="logistic_regression",
        model_version="test-inc-v1",
        feature_names=FEATURE_NAMES,
        decision_threshold=0.70,
        review_threshold=0.60,
        auto_match_threshold=0.90,
        preprocessing_config={},
        evaluation_metrics={},
        created_at_utc=make_created_timestamp(),
    )


def _build_linker(
    *,
    with_review: bool = False,
    settings: Settings | None = None,
) -> tuple[EntityIndex, IncrementalLinker, ReviewService | None]:
    index = EntityIndex.from_records(_seed_records(), entity_map=_seed_entity_map())
    review_service = (
        ReviewService(InMemoryReviewRepository()) if with_review else None
    )
    active_settings = settings or Settings(
        review_threshold=0.60,
        auto_match_threshold=0.90,
    )
    linker = IncrementalLinker(
        index=index,
        artifact=_synthetic_trained_artifact(),
        settings=active_settings,
        review_service=review_service,
    )
    return index, linker, review_service


class TestCoreLinkingScenarios:
    def test_exact_match_and_formatted_name_auto_link(self) -> None:
        index, linker, _ = _build_linker()
        batch = [
            {
                "source_record_id": "INC_EXACT",
                "patient_name": "John Smith",
                "date_of_birth": "1990-05-12",
                "gender": "M",
                "phone_number": "555-111-2222",
                "address": "10 Main St",
                "insurance_member_number": "MEM100001",
                "source_system": "Pharmacy D",
                "record_date": "2025-01-10",
            },
            {
                "source_record_id": "INC_FMT",
                "patient_name": "BROWN, MS. ALICE",
                "date_of_birth": "19850819",
                "gender": "Female",
                "phone_number": "+1 (555) 333-4444",
                "address": "25 Oak Avenue",
                "insurance_member_number": "MEM200002",
                "source_system": "Laboratory C",
                "record_date": "2025-01-11",
            },
        ]
        res = linker.process_batch(batch, batch_id="batch_exact_fmt")
        assert res.auto_linked_count == 2
        assert res.manual_review_count == 0
        assert res.new_entity_count == 0

        r_exact, r_fmt = res.results
        assert r_exact.decision is LinkDecision.AUTO_LINK
        assert r_exact.assigned_entity_id == "MP_JOHN"
        assert r_exact.matched_record_id == "SEED_JOHN"
        assert r_fmt.decision is LinkDecision.AUTO_LINK
        assert r_fmt.assigned_entity_id == "MP_ALICE"
        assert r_fmt.matched_record_id == "SEED_ALICE"

        # Existing IDs preserved; index gained both records.
        assert index.get_entity_id("INC_EXACT") == "MP_JOHN"
        assert index.get_entity_id("INC_FMT") == "MP_ALICE"
        assert index.entity_count == 5
        assert index.record_count == 7

    def test_partial_phone_missing_dob_insurance_conflict_twin_and_ambiguity_review(
        self,
    ) -> None:
        index, linker, review_service = _build_linker(with_review=True)
        assert review_service is not None

        batch = [
            # Scenario 3: partial phone suffix match (same last 7 digits, different prefix)
            {
                "source_record_id": "INC_PHONE_PARTIAL",
                "patient_name": "John Smith",
                "date_of_birth": "1990-05-12",
                "gender": "M",
                "phone_number": "800-111-2222",
                "address": "10 Main St",
                "insurance_member_number": "MEM100001",
            },
            # Scenario 4: missing DOB combined with gender disagreement
            {
                "source_record_id": "INC_MISSING_DOB",
                "patient_name": "John Smith",
                "date_of_birth": "",
                "gender": "F",
                "phone_number": "555-111-2222",
                "address": "10 Main St",
                "insurance_member_number": "MEM100001",
            },
            # Scenario 5: full insurance conflict (neither partial nor missing)
            {
                "source_record_id": "INC_INS_CONFLICT",
                "patient_name": "Alice Brown",
                "date_of_birth": "1985-08-19",
                "gender": "F",
                "phone_number": "555-333-4444",
                "address": "25 Oak Ave",
                "insurance_member_number": "MEM999999",
            },
            # Scenario 6: two distinct entities (MP_DAVID_1 and MP_DAVID_2) score similarly high
            {
                "source_record_id": "INC_AMBIG_MULTI",
                "patient_name": "David Lee",
                "date_of_birth": "1979-03-14",
                "gender": "M",
                "phone_number": "",
                "address": "42 Pine Rd",
                "insurance_member_number": "",
            },
            # Scenario 7: twin hard negative sharing DOB + address + partial insurance suffix
            {
                "source_record_id": "INC_TWIN_B",
                "patient_name": "JILL COCHRAN",
                "date_of_birth": "19601207",
                "gender": "FEMALE",
                "phone_number": "555-444-5555",
                "address": "88 Elm St",
                "insurance_member_number": "CE-414882",
            },
        ]

        res = linker.process_batch(batch, batch_id="batch_safety_cases")
        assert res.manual_review_count == 5
        assert res.auto_linked_count == 0
        assert res.new_entity_count == 0

        by_id = {r.source_record_id: r for r in res.results}
        assert ReasonCode.PHONE_SUFFIX_MATCH in by_id["INC_PHONE_PARTIAL"].safety_flags
        assert ReasonCode.GENDER_CONFLICT in by_id["INC_MISSING_DOB"].safety_flags
        assert ReasonCode.INSURANCE_CONFLICT in by_id["INC_INS_CONFLICT"].safety_flags
        assert by_id["INC_AMBIG_MULTI"].decision_reason == "multi_entity_ambiguity"
        assert ReasonCode.POSSIBLE_TWIN in by_id["INC_TWIN_B"].safety_flags

        # None of these records were merged into existing entities.
        for rec_id in by_id:
            assert index.get_entity_id(rec_id) is None
            assert index.is_pending_review(rec_id)

        listed = review_service.list_reviews(
            status=ReviewStatus.PENDING, limit=20, offset=0
        )
        assert listed.total == 5
        assert all(item.is_synthetic is False for item in listed.items)

    def test_new_entity_creation_and_subsequent_batch_linking(self) -> None:
        index, linker, _ = _build_linker()

        # Scenario 8: no existing candidate found -> NEW_ENTITY
        batch1 = [
            {
                "source_record_id": "INC_NEW_1",
                "patient_name": "Elena Rostova",
                "date_of_birth": "1998-07-21",
                "gender": "F",
                "phone_number": "312-901-4455",
                "address": "700 Lake Shore Dr",
                "insurance_member_number": "BCBS-881234",
            }
        ]
        res1 = linker.process_batch(batch1, batch_id="batch_new_entity")
        assert res1.new_entity_count == 1
        created_eid = res1.results[0].assigned_entity_id
        assert created_eid == "ENT_000001"
        assert index.get_entity_id("INC_NEW_1") == created_eid

        # Scenario 12: newly created entity is available in the next batch
        batch2 = [
            {
                "source_record_id": "INC_FOLLOWUP",
                "patient_name": "Rostova, Elena",
                "date_of_birth": "21-Jul-1998",
                "gender": "Female",
                "phone_number": "312.901.4455",
                "address": "700 Lake Shore Drive",
                "insurance_member_number": "BCBS-881234",
            }
        ]
        res2 = linker.process_batch(batch2, batch_id="batch_followup")
        assert res2.auto_linked_count == 1
        assert res2.results[0].decision is LinkDecision.AUTO_LINK
        assert res2.results[0].assigned_entity_id == created_eid
        assert index.get_entity_records(created_eid) == ("INC_FOLLOWUP", "INC_NEW_1")


class TestIdempotencyDuplicatesAndRecovery:
    def test_duplicate_id_within_batch_rejected_atomically(self) -> None:
        index, linker, _ = _build_linker()
        bad_batch = [
            {
                "source_record_id": "DUP_ID",
                "patient_name": "John Smith",
                "date_of_birth": "1990-05-12",
            },
            {
                "source_record_id": "DUP_ID",
                "patient_name": "John Smith",
                "date_of_birth": "1990-05-12",
            },
        ]
        with pytest.raises(DuplicateBatchRecordError):
            linker.process_batch(bad_batch, batch_id="bad_dup_batch")
        assert index.record_count == 5

        with pytest.raises(InvalidBatchRecordError):
            linker.process_batch(
                [{"source_record_id": "NO_DATA", "patient_name": "   "}],
                batch_id="empty_id_batch",
            )

    def test_idempotent_batch_resubmission_and_conflict_guard(self) -> None:
        index, linker, review_service = _build_linker(with_review=True)
        assert review_service is not None
        batch = [
            {
                "source_record_id": "IDEM_1",
                "patient_name": "John Smith",
                "date_of_birth": "1990-05-12",
                "gender": "M",
                "phone_number": "555-111-2222",
                "address": "10 Main St",
                "insurance_member_number": "MEM100001",
            },
            {
                "source_record_id": "IDEM_2",
                "patient_name": "Alice Brown",
                "date_of_birth": "1985-08-19",
                "gender": "F",
                "phone_number": "555-333-4444",
                "address": "25 Oak Ave",
                "insurance_member_number": "MEM999999",
            },
            {
                "source_record_id": "IDEM_3",
                "patient_name": "Unique Person",
                "date_of_birth": "1999-11-11",
                "phone_number": "777-123-4567",
            },
        ]

        first = linker.process_batch(batch, batch_id="batch_idem")
        assert first.idempotent_replay is False
        entity_count_after_first = index.entity_count
        record_count_after_first = index.record_count

        # Scenario 10: resubmitting exact same batch returns cached result with zero duplicates.
        second = linker.process_batch(batch, batch_id="batch_idem")
        assert second.idempotent_replay is True
        assert second.auto_linked_count == first.auto_linked_count
        assert second.manual_review_count == first.manual_review_count
        assert second.new_entity_count == first.new_entity_count
        assert index.entity_count == entity_count_after_first
        assert index.record_count == record_count_after_first
        assert (
            review_service.list_reviews(
                status=ReviewStatus.PENDING, limit=20, offset=0
            ).total
            == 1
        )

        # Reusing same batch_id with altered payload fails loudly.
        with pytest.raises(BatchConflictError):
            linker.process_batch(batch[:1], batch_id="batch_idem")

        # Submitting same record ID under a different batch_id fails cleanly.
        with pytest.raises(DuplicateEntityRecordError):
            linker.process_batch(batch[:1], batch_id="batch_other")

    def test_interrupted_batch_checkpoint_and_retry(self, tmp_path: Path) -> None:
        _index, linker, _ = _build_linker()
        state_file = tmp_path / "checkpoint_state.json"

        batch = [
            {
                "source_record_id": "CRASH_1",
                "patient_name": "Marcus Vance",
                "date_of_birth": "1982-04-15",
                "phone_number": "415-222-3333",
            },
            {
                "source_record_id": "CRASH_2",
                "patient_name": "John Smith",
                "date_of_birth": "1990-05-12",
                "gender": "M",
                "phone_number": "555-111-2222",
                "address": "10 Main St",
                "insurance_member_number": "MEM100001",
            },
            {
                "source_record_id": "CRASH_3",
                "patient_name": "Vance, Marcus",
                "date_of_birth": "19820415",
                "phone_number": "415-222-3333",
            },
        ]

        def fail_on_second(res) -> None:
            if res.source_record_id == "CRASH_2":
                raise RuntimeError("Simulated mid-batch failure")

        with pytest.raises(RuntimeError, match="Simulated mid-batch failure"):
            linker.process_batch(
                batch,
                batch_id="batch_crash_recover",
                state_path=state_file,
                checkpoint_every=1,
                on_record_committed=fail_on_second,
            )

        # Reload persisted state from disk to simulate fresh worker retry after crash.
        reloaded_index = EntityIndex.load_state(state_file)
        retry_linker = IncrementalLinker(
            index=reloaded_index,
            artifact=linker.artifact,
            settings=linker.settings,
        )
        resumed = retry_linker.process_batch(
            batch,
            batch_id="batch_crash_recover",
            state_path=state_file,
        )
        assert resumed.status == "resumed_completed"
        assert resumed.resumed_skipped_count == 2
        assert resumed.total_records == 3
        # CRASH_1 created ENT_000001 and CRASH_3 linked onto ENT_000001 after retry!
        assert resumed.results[0].reused_from_checkpoint is True
        assert resumed.results[1].reused_from_checkpoint is True
        assert resumed.results[2].reused_from_checkpoint is False
        assert resumed.results[2].decision is LinkDecision.AUTO_LINK
        assert (
            resumed.results[2].assigned_entity_id
            == resumed.results[0].assigned_entity_id
        )
        # No duplicate entities created on retry.
        assert reloaded_index.entity_count == 6


class TestArtifactRequirementAndDevEvaluation:
    def test_missing_or_incompatible_artifact_fails_without_stub_fallback(
        self, tmp_path: Path
    ) -> None:
        index = EntityIndex()
        with pytest.raises(FileNotFoundError):
            IncrementalLinker.from_artifact(
                index, artifact_path=tmp_path / "does_not_exist.joblib"
            )

        bad_artifact = _synthetic_trained_artifact()
        object.__setattr__(bad_artifact, "feature_names", ("wrong_feature",))
        bad_path = tmp_path / "bad_artifact.joblib"
        joblib.dump(bad_artifact, bad_path)
        with pytest.raises(ValueError, match="FEATURE_NAMES"):
            IncrementalLinker.from_artifact(index, artifact_path=bad_path)

        wrong_type_path = tmp_path / "wrong_type.joblib"
        joblib.dump({"not": "a model artifact"}, wrong_type_path)
        with pytest.raises(TypeError, match="ModelArtifact"):
            IncrementalLinker.from_artifact(index, artifact_path=wrong_type_path)

    def test_sealed_path_guard(self) -> None:
        with pytest.raises(ValueError, match="sealed"):
            _assert_not_sealed_path("dataset/splits/test/records.csv", "test")
        with pytest.raises(ValueError, match="sealed"):
            _assert_not_sealed_path("dataset/splits/test_sealed/gt.csv", "test")

    def test_persisted_artifact_on_dev_slice_simulation(self, tmp_path: Path) -> None:
        dev_records = Path("dataset/splits/dev/records.csv")
        dev_gt = Path("dataset/splits/dev/ground_truth.csv")
        if not (
            DEFAULT_ARTIFACT_PATH.exists()
            and dev_records.exists()
            and dev_gt.exists()
        ):
            pytest.skip("Trained artifact or dev split CSVs not present.")

        report = run_dev_incremental_simulation(
            dev_records_path=dev_records,
            dev_gt_path=dev_gt,
            artifact_path=DEFAULT_ARTIFACT_PATH,
            seed_fraction=0.90,
            max_batch_records=200,
            batch_id="pytest_dev_sim",
            output_report_path=tmp_path / "sim_report.json",
        )
        assert report["batch_records"] == 200
        batch_sum = report["batch_summary"]
        assert (
            batch_sum["auto_linked_count"]
            + batch_sum["manual_review_count"]
            + batch_sum["new_entity_count"]
        ) == 200
        resolved_metrics = report["entity_metrics_resolved_only"]
        assert resolved_metrics["precision"] >= 0.99
        assert resolved_metrics["f1"] >= 0.90
