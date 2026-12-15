"""Unit tests for EntityIndex (Module 5 candidate retrieval and state management)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from blocking import STRATEGY_NAME_TRIGRAM, STRATEGY_PHONE_LAST_7, BlockingConfig
from entity_index import DuplicateEntityRecordError, EntityIndex
from evaluation.loader import load_predictions_from_csv


def _sample_reference_records() -> list[dict[str, object]]:
    return [
        {
            "source_record_id": "REF_1",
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
            "source_record_id": "REF_2",
            "patient_name": "Alice Brown",
            "date_of_birth": "1985-08-19",
            "gender": "F",
            "phone_number": "555-333-4444",
            "address": "25 Oak Ave",
            "insurance_member_number": "MEM200002",
            "source_system": "ehr_a",
            "record_date": "2024-01-02",
        },
    ]


class TestEntityIndexConstructionAndUpdates:
    def test_preserves_existing_entity_ids_and_supports_incremental_adds(self) -> None:
        df = pd.DataFrame(_sample_reference_records())
        index = EntityIndex.from_records(
            df, entity_map={"REF_1": "MP_001", "REF_2": "MP_002"}
        )

        assert index.record_count == 2
        assert index.entity_count == 2
        assert index.get_entity_id("REF_1") == "MP_001"
        assert index.get_entity_id("REF_2") == "MP_002"
        assert index.get_record("REF_1")["patient_name"] == "John Smith"

        new_eid = index.allocate_new_entity_id()
        assert new_eid == "ENT_000001"
        index.add_record(
            {
                "source_record_id": "INC_1",
                "patient_name": "Clara Diaz",
                "date_of_birth": "1992-03-04",
                "phone_number": "555-999-0000",
            },
            new_eid,
            confidence_score=0.98,
        )
        assert index.record_count == 3
        assert index.entity_count == 3
        assert index.get_entity_id("INC_1") == new_eid
        assert index.get_entity_records(new_eid) == ("INC_1",)

    def test_rejects_duplicate_record_ids_and_missing_entity_mapping(self) -> None:
        index = EntityIndex.from_records(
            _sample_reference_records(),
            entity_map={"REF_1": "MP_001", "REF_2": "MP_002"},
        )
        with pytest.raises(DuplicateEntityRecordError):
            index.add_record(
                {
                    "source_record_id": "REF_1",
                    "patient_name": "John Smith",
                    "date_of_birth": "1990-05-12",
                },
                "MP_001",
            )

        with pytest.raises(KeyError):
            EntityIndex.from_records(
                _sample_reference_records(), entity_map={"REF_1": "MP_001"}
            )


class TestCandidateRetrievalAndProvenance:
    def test_retrieves_deduplicated_candidates_with_provenance_and_pruning(self) -> None:
        records = _sample_reference_records() + [
            {
                "source_record_id": "REF_3",
                "patient_name": "Johnathan Smyth",
                "date_of_birth": "1990-05-12",
                "phone_number": "555-888-2222",
            }
        ]
        index = EntityIndex.from_records(
            records,
            entity_map={"REF_1": "MP_001", "REF_2": "MP_002", "REF_3": "MP_003"},
        )
        matches = index.retrieve_candidates(
            {
                "source_record_id": "Q_JOHN",
                "patient_name": "Smith, John",
                "date_of_birth": "1990-05-12",
                "phone_number": "+1-555-111-2222",
            }
        )
        assert [m.record_id for m in matches] == ["REF_1", "REF_3"]
        ref1_match = matches[0]
        assert ref1_match.entity_id == "MP_001"
        assert STRATEGY_PHONE_LAST_7 in ref1_match.strategies
        assert len(ref1_match.blocking_keys) >= 2

        # Trigram cap prunes stop trigrams while preserving hash bucket passes.
        dense_records = [
            {
                "source_record_id": "D1",
                "patient_name": "John Smith",
                "phone_number": "555-111-2222",
            },
            {
                "source_record_id": "D2",
                "patient_name": "John Smith",
                "phone_number": "555-999-8888",
            },
            {
                "source_record_id": "D3",
                "patient_name": "John Smith",
                "phone_number": "555-777-6666",
            },
        ]
        capped_index = EntityIndex.from_records(
            dense_records,
            entity_map={"D1": "MP_D1", "D2": "MP_D2", "D3": "MP_D3"},
            blocking_config=BlockingConfig(max_trigram_df=2),
        )
        capped_matches = capped_index.retrieve_candidates(
            {
                "source_record_id": "Q_TRIGRAM",
                "patient_name": "John Smith",
                "phone_number": "555-111-2222",
            }
        )
        assert any(
            m.record_id == "D1" and STRATEGY_PHONE_LAST_7 in m.strategies
            for m in capped_matches
        )
        assert all(
            STRATEGY_NAME_TRIGRAM not in m.strategies for m in capped_matches
        )


class TestPersistenceAndExports:
    def test_atomic_save_load_roundtrip_and_predictions_csv_export(
        self, tmp_path: Path
    ) -> None:
        index = EntityIndex.from_records(
            _sample_reference_records(),
            entity_map={"REF_1": "MP_001", "REF_2": "MP_002"},
        )
        new_eid = index.allocate_new_entity_id()
        index.add_record(
            {
                "source_record_id": "INC_1",
                "patient_name": "Robert Taylor",
                "date_of_birth": "1980-01-01",
            },
            new_eid,
            confidence_score=0.97,
        )
        index.mark_pending_review("REV_1", {"score": 0.82})
        index.set_batch_state("B1", {"status": "completed"})

        state_file = tmp_path / "entity_state.json"
        index.save_state(state_file)

        restored = EntityIndex.load_state(state_file)
        assert restored.record_count == 3
        assert restored.entity_count == 3
        assert restored.get_entity_id("INC_1") == new_eid
        assert restored.is_pending_review("REV_1")
        assert restored.get_batch_state("B1") == {"status": "completed"}
        assert restored.allocate_new_entity_id() == "ENT_000002"

        csv_path = tmp_path / "preds.csv"
        restored.write_predictions_csv(csv_path)
        loaded_preds = load_predictions_from_csv(csv_path)
        assert loaded_preds == {
            "INC_1": new_eid,
            "REF_1": "MP_001",
            "REF_2": "MP_002",
        }
