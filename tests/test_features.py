"""Unit tests for Module 3: Similarity Feature Engineering."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from blocking import BlockingConfig, CandidatePair, generate_candidate_pairs
from features import (
    FEATURE_DESCRIPTIONS,
    FEATURE_NAMES,
    FeatureConfig,
    extract_candidate_pair_features,
    extract_pair_features,
)


def _make_record(
    record_id: object = "R1",
    *,
    patient_name: object = None,
    date_of_birth: object = None,
    gender: object = None,
    phone_number: object = None,
    address: object = None,
    insurance_member_number: object = None,
    source_system: object = None,
    record_date: object = "2025-01-15",
) -> dict[str, object]:
    """Construct a record dictionary matching the 9-column sample schema."""
    return {
        "source_record_id": record_id,
        "patient_name": patient_name,
        "date_of_birth": date_of_birth,
        "gender": gender,
        "phone_number": phone_number,
        "address": address,
        "insurance_member_number": insurance_member_number,
        "source_system": source_system,
        "record_date": record_date,
    }


def _assert_all_ml_numeric(features: dict[str, object]) -> None:
    """Assert feature keys match FEATURE_NAMES and all values are finite ints/floats."""
    assert tuple(features.keys()) == FEATURE_NAMES
    for key, val in features.items():
        assert isinstance(val, (int, float)) and not isinstance(val, bool), (
            f"Feature {key!r} has non-numeric or bool type: {type(val).__name__}"
        )
        assert math.isfinite(float(val)), f"Feature {key!r} is not finite: {val!r}"


# ---------------------------------------------------------------------------
# Name features
# ---------------------------------------------------------------------------


class TestNameFeatures:
    def test_exact_after_normalisation_and_phonetic_match(self) -> None:
        r1 = _make_record("R1", patient_name="Dr. John Smith")
        r2 = _make_record("R2", patient_name="SMITH, John")
        feat = extract_pair_features(r1, r2)
        _assert_all_ml_numeric(feat)
        assert feat["name_jaro_winkler"] == pytest.approx(1.0)
        assert feat["name_edit_similarity"] == pytest.approx(1.0)
        assert feat["name_token_sort_similarity"] == pytest.approx(1.0)
        assert feat["name_phonetic_surname_match"] == 1
        assert feat["name_first_last_swapped"] == 0
        assert feat["name_initial_compatible"] == 1
        assert feat["name_missing_either"] == 0
        assert feat["name_missing_both"] == 0

    def test_swapped_first_last_name_and_phonetic_variant(self) -> None:
        r1 = _make_record("R1", patient_name="John Smith")
        r2 = _make_record("R2", patient_name="Smith John")
        feat = extract_pair_features(r1, r2)
        _assert_all_ml_numeric(feat)
        assert feat["name_token_sort_similarity"] == pytest.approx(1.0)
        assert feat["name_jaro_winkler"] < 1.0
        assert feat["name_edit_similarity"] < 1.0
        assert feat["name_first_last_swapped"] == 1

        r3 = _make_record("R3", patient_name="Jon Smyth")
        feat_phonetic = extract_pair_features(r1, r3)
        assert feat_phonetic["name_phonetic_surname_match"] == 1
        assert 0.5 < feat_phonetic["name_jaro_winkler"] < 1.0

    def test_initial_based_name_compatibility(self) -> None:
        assert (
            extract_pair_features(
                _make_record(patient_name="J. Smith"),
                _make_record(patient_name="John Smith"),
            )["name_initial_compatible"]
            == 1
        )
        assert (
            extract_pair_features(
                _make_record(patient_name="J. A. Smith"),
                _make_record(patient_name="John Alan Smith"),
            )["name_initial_compatible"]
            == 1
        )
        assert (
            extract_pair_features(
                _make_record(patient_name="John Smith"),
                _make_record(patient_name="Jane Smith"),
            )["name_initial_compatible"]
            == 0
        )
        assert (
            extract_pair_features(
                _make_record(patient_name="J. B. Smith"),
                _make_record(patient_name="John Alan Smith"),
            )["name_initial_compatible"]
            == 0
        )

    def test_name_missingness(self) -> None:
        feat_one = extract_pair_features(
            _make_record(patient_name="Jane Doe"),
            _make_record(patient_name=None),
        )
        _assert_all_ml_numeric(feat_one)
        assert feat_one["name_missing_either"] == 1
        assert feat_one["name_missing_both"] == 0
        assert feat_one["name_jaro_winkler"] == 0.0

        feat_both = extract_pair_features(
            _make_record(patient_name="  "),
            _make_record(patient_name=np.nan),
        )
        _assert_all_ml_numeric(feat_both)
        assert feat_both["name_missing_either"] == 1
        assert feat_both["name_missing_both"] == 1


# ---------------------------------------------------------------------------
# Date of birth features
# ---------------------------------------------------------------------------


class TestDOBFeatures:
    def test_exact_dob_match(self) -> None:
        feat = extract_pair_features(
            _make_record(date_of_birth="1990-05-23"),
            _make_record(date_of_birth="23/05/1990"),
        )
        _assert_all_ml_numeric(feat)
        assert feat["dob_exact_match"] == 1
        assert feat["dob_day_month_swapped_match"] == 0
        assert feat["dob_one_day_diff"] == 0
        assert feat["dob_ambiguous_either"] == 0

    def test_day_month_swapped_and_ambiguous_dob(self) -> None:
        feat_swapped = extract_pair_features(
            _make_record(date_of_birth="1990-05-12"),
            _make_record(date_of_birth="1990-12-05"),
        )
        _assert_all_ml_numeric(feat_swapped)
        assert feat_swapped["dob_exact_match"] == 0
        assert feat_swapped["dob_day_month_swapped_match"] == 1
        assert feat_swapped["dob_ambiguous_either"] == 0

        feat_ambiguous = extract_pair_features(
            _make_record(date_of_birth="05/12/1990"),
            _make_record(date_of_birth="1990-05-12"),
        )
        _assert_all_ml_numeric(feat_ambiguous)
        assert feat_ambiguous["dob_exact_match"] == 0
        assert feat_ambiguous["dob_day_month_swapped_match"] == 1
        assert feat_ambiguous["dob_ambiguous_either"] == 1

    def test_one_day_difference_indicator(self) -> None:
        feat_1day = extract_pair_features(
            _make_record(date_of_birth="1990-01-31"),
            _make_record(date_of_birth="1990-02-01"),
        )
        assert feat_1day["dob_one_day_diff"] == 1
        assert feat_1day["dob_exact_match"] == 0

        feat_2day = extract_pair_features(
            _make_record(date_of_birth="1990-01-31"),
            _make_record(date_of_birth="1990-02-02"),
        )
        assert feat_2day["dob_one_day_diff"] == 0

    def test_dob_missing_and_malformed(self) -> None:
        feat = extract_pair_features(
            _make_record(date_of_birth="not-a-date"),
            _make_record(date_of_birth=pd.NaT),
        )
        _assert_all_ml_numeric(feat)
        assert feat["dob_missing_either"] == 1
        assert feat["dob_missing_both"] == 1

        with pytest.raises(ValueError):
            extract_pair_features(
                _make_record(date_of_birth="not-a-date"),
                _make_record(date_of_birth="1990-01-01"),
                config=FeatureConfig(dob_errors="raise"),
            )


# ---------------------------------------------------------------------------
# Phone, Address, Insurance, and Other features
# ---------------------------------------------------------------------------


class TestPhoneAddressInsuranceOtherFeatures:
    def test_phone_exact_and_last_7(self) -> None:
        feat_exact = extract_pair_features(
            _make_record(phone_number="+1 (555) 123-4567"),
            _make_record(phone_number="555-123-4567 ext. 89"),
        )
        assert feat_exact["phone_exact_match"] == 1
        assert feat_exact["phone_last_7_match"] == 1
        assert feat_exact["phone_missing_either"] == 0

        feat_last7 = extract_pair_features(
            _make_record(phone_number="(212) 555-0142"),
            _make_record(phone_number="(646) 555-0142"),
        )
        assert feat_last7["phone_exact_match"] == 0
        assert feat_last7["phone_last_7_match"] == 1

    def test_address_similarity_and_exact_match(self) -> None:
        feat_exact = extract_pair_features(
            _make_record(address="123 N. Main St., Apt. 4B"),
            _make_record(address="123 North Main Street, Apartment 4B"),
        )
        _assert_all_ml_numeric(feat_exact)
        assert feat_exact["address_exact_match"] == 1
        assert feat_exact["address_similarity"] == pytest.approx(1.0)

        feat_reordered = extract_pair_features(
            _make_record(address="123 Main St Apt 4B"),
            _make_record(address="Apt 4B 123 Main Street"),
        )
        assert feat_reordered["address_similarity"] == pytest.approx(1.0)

    def test_insurance_masked_suffix_not_treated_as_definitive_match(self) -> None:
        feat_masked = extract_pair_features(
            _make_record(insurance_member_number="****5678"),
            _make_record(insurance_member_number="XXXX-5678"),
        )
        _assert_all_ml_numeric(feat_masked)
        assert feat_masked["insurance_visible_similarity"] == pytest.approx(1.0)
        assert feat_masked["insurance_exact_visible_match"] == 1
        assert feat_masked["insurance_partial_either"] == 1
        assert feat_masked["insurance_full_exact_match"] == 0

        feat_full = extract_pair_features(
            _make_record(insurance_member_number="MEM-123456"),
            _make_record(insurance_member_number="mem123456"),
        )
        assert feat_full["insurance_exact_visible_match"] == 1
        assert feat_full["insurance_partial_either"] == 0
        assert feat_full["insurance_full_exact_match"] == 1

        feat_all_masked = extract_pair_features(
            _make_record(insurance_member_number="****"),
            _make_record(insurance_member_number="MEM123456"),
        )
        assert feat_all_masked["insurance_missing_either"] == 1
        assert feat_all_masked["insurance_full_exact_match"] == 0

    def test_gender_and_source_system_indicators(self) -> None:
        f_agree = extract_pair_features(
            _make_record(gender="Male", source_system="EHR_A"),
            _make_record(gender="m", source_system="ehr_a"),
        )
        assert f_agree["gender_agree"] == 1
        assert f_agree["gender_disagree"] == 0
        assert f_agree["gender_missing_either"] == 0
        assert f_agree["same_source_system"] == 1

        f_disagree = extract_pair_features(
            _make_record(gender="Female", source_system="EHR_A"),
            _make_record(gender="M", source_system="CLAIMS_B"),
        )
        assert f_disagree["gender_agree"] == 0
        assert f_disagree["gender_disagree"] == 1
        assert f_disagree["same_source_system"] == 0

        f_unknown = extract_pair_features(
            _make_record(gender="Unknown", source_system=None),
            _make_record(gender="F", source_system="EHR_A"),
        )
        assert f_unknown["gender_agree"] == 0
        assert f_unknown["gender_disagree"] == 0
        assert f_unknown["gender_missing_either"] == 1
        assert f_unknown["gender_missing_both"] == 0
        assert f_unknown["source_system_missing_either"] == 1


# ---------------------------------------------------------------------------
# Integration with blocking.py and DataFrame / Series inputs
# ---------------------------------------------------------------------------


class TestBlockingIntegrationAndValidation:
    def test_extract_candidate_pair_features_from_blocking_result(self) -> None:
        records_df = pd.DataFrame(
            [
                _make_record(
                    "REC_1",
                    patient_name="Dr. Alice Brown",
                    date_of_birth="1985-07-20",
                    gender="F",
                    phone_number="+1 (555) 222-3333",
                    address="12 N. Main St., Apt 2",
                    insurance_member_number="MEM123456",
                    source_system="ehr_a",
                ),
                _make_record(
                    "REC_2",
                    patient_name="Brown, Alice",
                    date_of_birth="20/07/1985",
                    gender="Female",
                    phone_number="555-222-3333",
                    address="12 North Main Street Apartment 2",
                    insurance_member_number="****3456",
                    source_system="claims_b",
                ),
                _make_record(
                    "REC_3",
                    patient_name="Zack Miller",
                    date_of_birth="1972-11-04",
                    gender="M",
                    phone_number="555-999-0000",
                    address="99 Oak Ave",
                    insurance_member_number="MEM999999",
                    source_system="ehr_a",
                ),
            ]
        )
        blocking_result = generate_candidate_pairs(
            records_df, config=BlockingConfig()
        )
        assert blocking_result.unique_pairs_count == 1

        rows_with_ids = extract_candidate_pair_features(records_df, blocking_result)
        assert len(rows_with_ids) == 1
        row = rows_with_ids[0]
        assert row["record_id_1"] == "REC_1"
        assert row["record_id_2"] == "REC_2"
        assert row["name_jaro_winkler"] == pytest.approx(1.0)
        assert row["dob_exact_match"] == 1
        assert row["phone_exact_match"] == 1
        assert row["address_exact_match"] == 1
        assert row["insurance_partial_either"] == 1
        assert row["insurance_full_exact_match"] == 0
        assert row["gender_agree"] == 1
        assert row["same_source_system"] == 0

        rows_numeric_only = extract_candidate_pair_features(
            records_df, blocking_result.pairs, include_ids=False
        )
        _assert_all_ml_numeric(rows_numeric_only[0])

    def test_pandas_series_inputs_and_feature_descriptions_complete(self) -> None:
        s1 = pd.Series(_make_record("S1", patient_name="Jane Doe"))
        s2 = pd.Series(_make_record("S2", patient_name="Doe, Jane"))
        feat = extract_pair_features(s1, s2)
        _assert_all_ml_numeric(feat)
        assert set(FEATURE_DESCRIPTIONS.keys()) == set(FEATURE_NAMES)

    def test_error_handling_for_invalid_inputs_and_configs(self) -> None:
        with pytest.raises(TypeError):
            extract_pair_features("not-a-record", _make_record())
        with pytest.raises(TypeError):
            extract_pair_features(_make_record(gender=123), _make_record())
        with pytest.raises(TypeError):
            extract_pair_features(_make_record(source_system=99), _make_record())
        with pytest.raises(KeyError):
            extract_candidate_pair_features(
                [_make_record("R1")],
                [CandidatePair("R1", "MISSING_ID", ("phone_last_7",))],
            )
        with pytest.raises(TypeError):
            extract_candidate_pair_features(
                [_make_record("R1")],
                ["not-a-candidate-pair"],  # type: ignore[list-item]
            )
        with pytest.raises(ValueError):
            FeatureConfig(phonetic_algorithm="invalid")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            FeatureConfig(dob_errors="ignore")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            FeatureConfig(member_min_full_length=0)
