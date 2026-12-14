"""Synthetic fixtures verify the error-slice utility without claiming model results."""

import json

import pandas as pd

from scripts.error_slices import _metrics, analyze_error_slices


def test_empty_slice_metrics_are_explicitly_undefined() -> None:
    assert _metrics([]) == {
        "sample_count": 0,
        "true_positive": 0,
        "false_positive": 0,
        "false_negative": 0,
        "precision": None,
        "recall": None,
        "f1": None,
    }


def test_error_slices_uses_dev_interfaces_and_writes_aggregate_outputs(tmp_path) -> None:
    gt = tmp_path / "ground_truth.csv"
    pairs = tmp_path / "dev_pairs.csv"
    records = tmp_path / "records.csv"
    predictions = tmp_path / "predictions.csv"
    pd.DataFrame(
        [
            {"source_record_id": "A1", "master_patient_id": "P1"},
            {"source_record_id": "A2", "master_patient_id": "P1"},
            {"source_record_id": "B1", "master_patient_id": "P2"},
        ]
    ).to_csv(gt, index=False)
    pd.DataFrame(
        [
            {"record_id_1": "A1", "record_id_2": "A2", "label": 1, "pair_type": "positive"},
            {"record_id_1": "A1", "record_id_2": "B1", "label": 0, "pair_type": "hard_negative"},
        ]
    ).to_csv(pairs, index=False)
    pd.DataFrame(
        [
            {"source_record_id": "A1", "patient_name": "Jane Smith", "date_of_birth": "1980-02-05", "phone_number": "5551112222", "address": "1 Main St", "insurance_member_number": "123456", "source_system": "A"},
            {"source_record_id": "A2", "patient_name": "Jane Smith", "date_of_birth": "1980-02-05", "phone_number": "5551112222", "address": "1 Main Street", "insurance_member_number": "123456", "source_system": "B"},
            {"source_record_id": "B1", "patient_name": "John Doe", "date_of_birth": "1990-03-06", "phone_number": "5559998888", "address": "9 Other Rd", "insurance_member_number": "999999", "source_system": "C"},
        ]
    ).to_csv(records, index=False)
    pd.DataFrame(
        [
            {"source_record_id": "A1", "predicted_entity_id": "P1"},
            {"source_record_id": "A2", "predicted_entity_id": "P1"},
            {"source_record_id": "B1", "predicted_entity_id": "P1"},
        ]
    ).to_csv(predictions, index=False)

    result = analyze_error_slices(
        predictions,
        dev_ground_truth_csv=gt,
        dev_pairs_csv=pairs,
        dev_records_csv=records,
        output_dir=tmp_path / "out",
    )

    assert result["dev_pair_metrics"]["false_positive"] == 1
    assert result["aggregate_pairwise_metrics"]["fp"] == 2
    assert result["availability"]["confidence_bands"].startswith("unavailable")
    assert {"error_slices.csv", "error_slices.json", "error_slices.txt"}.issubset(
        {path.name for path in (tmp_path / "out").iterdir()}
    )
    assert json.loads((tmp_path / "out" / "error_slices.json").read_text())["split"] == "dev"
