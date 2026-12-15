"""Tests for Task 1: Review decision reconciliation and ReviewService handoff."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.config import Settings
from api.dependencies import (
    get_review_service_dependency,
    get_settings_dependency,
)
from api.main import app
from api.repositories.review_repository import InMemoryReviewRepository
from api.schemas import ReviewStatus
from api.services.review_service import ReviewService
from entity_index import EntityIndex
from incremental_linker import (
    IncrementalLinker,
    LinkDecision,
    ReviewReconciliationConflictError,
    ReviewReconciliationError,
)
from tests.test_incremental_linker import (
    _seed_entity_map,
    _seed_records,
    _synthetic_trained_artifact,
)


def _setup_review_linker() -> tuple[EntityIndex, IncrementalLinker, ReviewService]:
    index = EntityIndex.from_records(_seed_records(), entity_map=_seed_entity_map())
    review_service = ReviewService(InMemoryReviewRepository())
    linker = IncrementalLinker(
        index=index,
        artifact=_synthetic_trained_artifact(),
        settings=Settings(
            review_threshold=0.60,
            auto_match_threshold=0.90,
            review_api_key="dev-secret-key",
            reviewer_id="clinical-reviewer-1",
        ),
        review_service=review_service,
    )
    return index, linker, review_service


class TestApprovedReviewReconciliation:
    def test_approved_review_links_preserves_entity_updates_blocking_and_clears_pending(
        self,
    ) -> None:
        index, linker, review_service = _setup_review_linker()
        batch = [
            {
                "source_record_id": "INC_REV_JOHN",
                "patient_name": "John Smith",
                "date_of_birth": "1990-05-12",
                "gender": "M",
                "phone_number": "800-111-2222",
                "address": "10 Main St",
                "insurance_member_number": "MEM100001",
            }
        ]
        res = linker.process_batch(batch, batch_id="rev_batch_1")
        assert res.manual_review_count == 1
        review_id = res.results[0].review_id
        assert review_id is not None
        assert index.is_pending_review("INC_REV_JOHN")
        assert index.get_entity_id("INC_REV_JOHN") is None

        # Approve via ReviewService, then reconcile into EntityIndex.
        decided = review_service.decide(
            review_id,
            {"decision": "approve", "decision_reason": "Verified phone update with patient"},
            reviewer_id="clinical-reviewer-1",
        )
        summary = linker.apply_review_decisions([decided])

        assert summary.total_processed == 1
        assert summary.approved_linked_count == 1
        assert summary.rejected_count == 0
        assert summary.idempotent_replay_count == 0

        item = summary.items[0]
        assert item.action == "linked"
        assert item.assigned_entity_id == "MP_JOHN"
        assert item.pending_removed is True
        assert index.get_entity_id("INC_REV_JOHN") == "MP_JOHN"
        assert not index.is_pending_review("INC_REV_JOHN")
        assert set(index.get_entity_records("MP_JOHN")) == {"INC_REV_JOHN", "SEED_JOHN"}

        # Blocking index now retrieves INC_REV_JOHN via its 800-111-2222 phone bucket too.
        cands = index.retrieve_candidates(
            {
                "source_record_id": "Q_NEW_PHONE",
                "patient_name": "John Smith",
                "date_of_birth": "1990-05-12",
                "phone_number": "800-111-2222",
            }
        )
        assert any(
            c.record_id == "INC_REV_JOHN" and c.entity_id == "MP_JOHN" for c in cands
        )

        # Follow-up batch sharing the newly linked record's phone resolves cleanly onto MP_JOHN.
        followup = linker.process_batch(
            [
                {
                    "source_record_id": "INC_REV_FOLLOWUP",
                    "patient_name": "John Smith",
                    "date_of_birth": "1990-05-12",
                    "gender": "M",
                    "phone_number": "800-111-2222",
                    "address": "10 Main St",
                    "insurance_member_number": "MEM100001",
                }
            ],
            batch_id="rev_batch_followup",
        )
        assert followup.results[0].decision is LinkDecision.AUTO_LINK
        assert followup.results[0].assigned_entity_id == "MP_JOHN"

    def test_reconcile_review_decision_via_fastapi_review_endpoint(self) -> None:
        index, linker, review_service = _setup_review_linker()
        res = linker.process_batch(
            [
                {
                    "source_record_id": "API_REV_1",
                    "patient_name": "Alice Brown",
                    "date_of_birth": "1985-08-19",
                    "gender": "F",
                    "phone_number": "888-333-4444",
                    "address": "25 Oak Ave",
                    "insurance_member_number": "MEM200002",
                }
            ],
            batch_id="api_rev_batch",
        )
        review_id = res.results[0].review_id
        assert review_id is not None

        app.dependency_overrides[get_settings_dependency] = lambda: Settings(
            review_api_key="dev-secret-key",
            reviewer_id="clinical-reviewer-1",
        )
        app.dependency_overrides[get_review_service_dependency] = lambda: review_service
        try:
            client = TestClient(app)
            resp = client.post(
                f"/review-queue/{review_id}/decision",
                headers={"X-Review-API-Key": "dev-secret-key"},
                json={"decision": "approve", "decision_reason": "Confirmed match"},
            )
            assert resp.status_code == 200
            assert resp.json()["status"] == "approved"
        finally:
            app.dependency_overrides.clear()

        # Reconcile automatically by pulling decided reviews from review_service.
        summary = linker.apply_review_decisions()
        assert summary.approved_linked_count == 1
        assert index.get_entity_id("API_REV_1") == "MP_ALICE"


class TestRejectedReviewReconciliation:
    def test_rejected_review_never_merges_and_blocks_future_auto_merge(self) -> None:
        index, linker, _review_service = _setup_review_linker()
        twin_rec = {
            "source_record_id": "INC_TWIN_REJECT",
            "patient_name": "JILL COCHRAN",
            "date_of_birth": "19601207",
            "gender": "FEMALE",
            "phone_number": "555-444-5555",
            "address": "88 Elm St",
            "insurance_member_number": "CE-414882",
        }
        res = linker.process_batch([twin_rec], batch_id="twin_batch")
        assert res.manual_review_count == 1
        review_id = res.results[0].review_id
        assert review_id is not None

        decided, summary = linker.reconcile_review_decision(
            review_id,
            {"decision": "reject", "decision_reason": "Verified twin sibling"},
            reviewer_id="clinical-reviewer-1",
        )
        assert decided.status is ReviewStatus.REJECTED
        assert summary.rejected_count == 1
        item = summary.items[0]
        assert item.action == "rejected_singleton"
        assert item.rejected_entity_id == "MP_TWIN"
        assert item.assigned_entity_id is not None
        assert item.assigned_entity_id != "MP_TWIN"
        assert not index.is_pending_review("INC_TWIN_REJECT")
        assert index.get_entity_records("MP_TWIN") == ("SEED_TWIN_A",)
        assert index.is_pair_rejected("INC_TWIN_REJECT", "SEED_TWIN_A")
        assert index.is_entity_rejected("INC_TWIN_REJECT", "MP_TWIN")

        # Subsequent scoring guard prevents automatic merge onto rejected entity.
        candidates, _, _ = linker._score_candidates("INC_TWIN_REJECT", twin_rec)
        decision, target_eid, _, reason = linker._decide(
            candidates, incoming_record_id="INC_TWIN_REJECT"
        )
        assert decision is LinkDecision.MANUAL_REVIEW
        assert target_eid is None
        assert reason == "previously_rejected_match"


class TestIdempotencyConflictsAndRollback:
    def test_repeated_approval_and_rejection_are_idempotent_and_reject_conflicts(
        self, tmp_path: Path
    ) -> None:
        index, linker, review_service = _setup_review_linker()
        batch = [
            {
                "source_record_id": "IDEM_APP",
                "patient_name": "John Smith",
                "date_of_birth": "1990-05-12",
                "gender": "M",
                "phone_number": "800-111-2222",
                "address": "10 Main St",
                "insurance_member_number": "MEM100001",
            },
            {
                "source_record_id": "IDEM_REJ",
                "patient_name": "Alice Brown",
                "date_of_birth": "1985-08-19",
                "gender": "F",
                "phone_number": "555-333-4444",
                "address": "25 Oak Ave",
                "insurance_member_number": "MEM999999",
            },
        ]
        res = linker.process_batch(batch, batch_id="idem_rev_batch")
        rev_app = review_service.decide(
            res.results[0].review_id or "",
            {"decision": "approve", "decision_reason": "Same patient"},
            reviewer_id="r1",
        )
        rev_rej = review_service.decide(
            res.results[1].review_id or "",
            {"decision": "reject", "decision_reason": "Different policy holder"},
            reviewer_id="r1",
        )

        state_file = tmp_path / "reconciled.json"
        first = linker.apply_review_decisions([rev_app, rev_rej], state_path=state_file)
        assert first.approved_linked_count == 1
        assert first.rejected_count == 1
        rej_eid = index.get_entity_id("IDEM_REJ")

        # Repeated reconciliation is strictly idempotent.
        second = linker.apply_review_decisions([rev_app, rev_rej])
        assert second.idempotent_replay_count == 2
        assert second.approved_linked_count == 0
        assert second.rejected_count == 0
        assert index.get_entity_records("MP_JOHN") == ("IDEM_APP", "SEED_JOHN")
        assert index.get_entity_id("IDEM_REJ") == rej_eid
        assert not index.is_pending_review("IDEM_REJ")

        # State round-trip preserves resolved/rejected guards.
        reloaded = EntityIndex.load_state(state_file)
        assert reloaded.is_pair_rejected("IDEM_REJ", "SEED_ALICE")
        assert reloaded.is_entity_rejected("IDEM_REJ", "MP_ALICE")

        # Conflicting decision for already-reconciled review raises safely.
        conflicting = rev_app.model_copy(update={"status": ReviewStatus.REJECTED})
        with pytest.raises(ReviewReconciliationConflictError):
            linker.apply_review_decisions([conflicting])

    def test_missing_inputs_and_persistence_failure_rollback(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        index, linker, _review_service = _setup_review_linker()
        linker.process_batch(
            [
                {
                    "source_record_id": "ROLLBACK_REC",
                    "patient_name": "John Smith",
                    "date_of_birth": "1990-05-12",
                    "gender": "M",
                    "phone_number": "800-111-2222",
                    "address": "10 Main St",
                    "insurance_member_number": "MEM100001",
                }
            ],
            batch_id="rollback_batch",
        )

        # Pending review cannot be applied before approval/rejection.
        with pytest.raises(ReviewReconciliationError, match="still pending"):
            linker.apply_review_decisions(
                [
                    {
                        "review_id": "r-pend",
                        "record_a": "ROLLBACK_REC",
                        "record_b": "SEED_JOHN",
                        "status": "pending",
                    }
                ]
            )

        # Missing target entity fails cleanly.
        with pytest.raises(ReviewReconciliationError, match="does not exist"):
            linker.apply_review_decisions(
                [
                    {
                        "review_id": "r-missing-ent",
                        "record_a": "ROLLBACK_REC",
                        "record_b": "UNKNOWN_SEED",
                        "status": "approved",
                    }
                ]
            )

        # Missing record payload fails cleanly.
        with pytest.raises(ReviewReconciliationError, match="unavailable"):
            linker.apply_review_decisions(
                [
                    {
                        "review_id": "r-missing-rec",
                        "record_a": "UNKNOWN_REC",
                        "record_b": "SEED_JOHN",
                        "status": "approved",
                    }
                ]
            )

        # Simulated persistence failure rolls back in-memory EntityIndex completely.
        def fail_save(_path: Path | str) -> Path:
            raise OSError("Simulated disk write failure")

        monkeypatch.setattr(index, "save_state", fail_save)
        with pytest.raises(OSError, match="Simulated disk write failure"):
            linker.apply_review_decisions(
                [
                    {
                        "review_id": "r-fail",
                        "record_a": "ROLLBACK_REC",
                        "record_b": "SEED_JOHN",
                        "status": "approved",
                        "score": 0.91,
                    }
                ],
                state_path=tmp_path / "fail.json",
            )

        assert index.get_entity_id("ROLLBACK_REC") is None
        assert index.is_pending_review("ROLLBACK_REC")
        assert index.get_entity_records("MP_JOHN") == ("SEED_JOHN",)
        assert "r-fail" not in index.resolved_reviews
