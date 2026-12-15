"""Unit tests for Module 2: Candidate Blocking."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from blocking import (
    ALL_STRATEGIES,
    BlockingConfig,
    BlockingResult,
    CandidatePair,
    STRATEGY_DOB_FIRST_INITIAL,
    STRATEGY_NAME_TRIGRAM,
    STRATEGY_PHONE_LAST_7,
    STRATEGY_PHONETIC_SURNAME_BIRTH_YEAR,
    STRATEGY_SORTED_NAME_TOKENS,
    extract_name_trigrams,
    generate_candidate_pairs,
    keys_dob_first_initial,
    keys_phone_last_7,
    keys_phonetic_surname_birth_year,
    keys_sorted_name_tokens,
)


def _make_record(
    record_id: object,
    *,
    patient_name: object = None,
    date_of_birth: object = None,
    gender: object = None,
    phone_number: object = None,
    address: object = None,
    insurance_member_number: object = None,
    source_system: object = "ehr_a",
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


# ---------------------------------------------------------------------------
# Strategy 1: Phonetic surname + birth year
# ---------------------------------------------------------------------------


class TestPhoneticSurnameBirthYear:
    def test_phonetic_variants_share_key(self) -> None:
        r1 = _make_record("R1", patient_name="John Smith", date_of_birth="1990-05-12")
        r2 = _make_record("R2", patient_name="Jon Smyth", date_of_birth="1990-11-03")
        k1 = keys_phonetic_surname_birth_year(r1)
        k2 = keys_phonetic_surname_birth_year(r2)
        assert k1 == k2
        assert len(k1) == 1
        assert k1[0].endswith("|1990")

    def test_handles_last_comma_first_and_generational_suffix(self) -> None:
        r1 = _make_record("R1", patient_name="Smith, Dr. John Jr.", date_of_birth="1980-02-01")
        r2 = _make_record("R2", patient_name="John Smith", date_of_birth="1980-09-14")
        assert keys_phonetic_surname_birth_year(r1) == keys_phonetic_surname_birth_year(r2)

    def test_ambiguous_dob_still_yields_birth_year(self) -> None:
        r = _make_record("R1", patient_name="Alice Brown", date_of_birth="05/12/1988")
        keys = keys_phonetic_surname_birth_year(r)
        assert len(keys) == 1
        assert keys[0].endswith("|1988")

    def test_configurable_phonetic_algorithm(self) -> None:
        r = _make_record("R1", patient_name="Catherine Schmidt", date_of_birth="1975-06-01")
        k_meta = keys_phonetic_surname_birth_year(
            r, config=BlockingConfig(phonetic_algorithm="metaphone")
        )
        k_sndx = keys_phonetic_surname_birth_year(
            r, config=BlockingConfig(phonetic_algorithm="soundex")
        )
        k_nysiis = keys_phonetic_surname_birth_year(
            r, config=BlockingConfig(phonetic_algorithm="nysiis")
        )
        assert k_meta and k_sndx and k_nysiis
        assert k_sndx[0].startswith("S530|1975")

    def test_missing_or_non_alphabetic_fields_produce_no_key(self) -> None:
        assert keys_phonetic_surname_birth_year(_make_record("R1", patient_name="John Smith")) == ()
        assert keys_phonetic_surname_birth_year(_make_record("R2", date_of_birth="1990-01-01")) == ()
        assert (
            keys_phonetic_surname_birth_year(
                _make_record("R3", patient_name="12345", date_of_birth="1990-01-01")
            )
            == ()
        )


# ---------------------------------------------------------------------------
# Strategy 2: DOB + first initial
# ---------------------------------------------------------------------------


class TestDOBFirstInitial:
    def test_matches_across_date_formats_and_initials(self) -> None:
        r1 = _make_record("R1", patient_name="Alice Johnson", date_of_birth="1988-04-19")
        r2 = _make_record("R2", patient_name="Johnson, A.", date_of_birth="19/04/1988")
        assert keys_dob_first_initial(r1) == ("1988-04-19|a",)
        assert keys_dob_first_initial(r2) == ("1988-04-19|a",)

    def test_swapped_and_ambiguous_dob_candidates(self) -> None:
        r_iso = _make_record("R1", patient_name="Bob Lee", date_of_birth="1990-05-12")
        r_amb = _make_record("R2", patient_name="Bobby Lee", date_of_birth="05/12/1990")
        assert set(keys_dob_first_initial(r_iso)) == {"1990-05-12|b", "1990-12-05|b"}
        assert set(keys_dob_first_initial(r_amb)) == {"1990-05-12|b", "1990-12-05|b"}

        cfg_no_swap = BlockingConfig(include_swapped_dob=False)
        assert keys_dob_first_initial(r_iso, config=cfg_no_swap) == ("1990-05-12|b",)

    def test_missing_fields_produce_no_key(self) -> None:
        assert keys_dob_first_initial(_make_record("R1", patient_name="Alice")) == ()
        assert keys_dob_first_initial(_make_record("R2", date_of_birth="1990-01-01")) == ()


# ---------------------------------------------------------------------------
# Strategy 3: Last 7 digits of phone number
# ---------------------------------------------------------------------------


class TestPhoneLast7:
    def test_extracts_last_seven_digits_ignoring_area_country_and_extension(self) -> None:
        r1 = _make_record("R1", phone_number="+1 (212) 555-0142")
        r2 = _make_record("R2", phone_number="(646) 555-0142 ext. 99")
        assert keys_phone_last_7(r1) == ("5550142",)
        assert keys_phone_last_7(r2) == ("5550142",)

    def test_short_or_missing_phone_produces_no_key(self) -> None:
        assert keys_phone_last_7(_make_record("R1", phone_number="123456")) == ()
        assert keys_phone_last_7(_make_record("R2", phone_number="no phone")) == ()
        assert keys_phone_last_7(_make_record("R3", phone_number=None)) == ()


# ---------------------------------------------------------------------------
# Strategy 4: Trigram-based name similarity
# ---------------------------------------------------------------------------


class TestNameTrigram:
    def test_extract_name_trigrams_handles_short_tokens_and_skips_initials(self) -> None:
        grams = extract_name_trigrams("Al J. Li")
        assert " al" in grams and "al " in grams
        assert " li" in grams and "li " in grams
        assert " j " not in grams

    def test_retrieves_fuzzy_typos_without_matching_single_shared_name(self) -> None:
        records = [
            _make_record("R1", patient_name="Michael Williams"),
            _make_record("R2", patient_name="Micheal Williams"),
            _make_record("R3", patient_name="John Smith"),
            _make_record("R4", patient_name="John Doe"),
        ]
        cfg = BlockingConfig(strategies=(STRATEGY_NAME_TRIGRAM,))
        res = generate_candidate_pairs(records, config=cfg)
        pair_ids = {(p.record_id_1, p.record_id_2) for p in res.pairs}
        assert ("R1", "R2") in pair_ids
        assert ("R3", "R4") not in pair_ids

    def test_trigram_threshold_configurable(self) -> None:
        records = [
            _make_record("R1", patient_name="John Smith"),
            _make_record("R2", patient_name="John Doe"),
        ]
        strict = generate_candidate_pairs(
            records,
            config=BlockingConfig(strategies=(STRATEGY_NAME_TRIGRAM,), trigram_threshold=0.5),
        )
        loose = generate_candidate_pairs(
            records,
            config=BlockingConfig(strategies=(STRATEGY_NAME_TRIGRAM,), trigram_threshold=0.25),
        )
        assert strict.unique_pairs_count == 0
        assert loose.unique_pairs_count == 1

    def test_max_trigram_df_prunes_stop_trigrams_without_affecting_hash_passes(self) -> None:
        records = [
            _make_record("R1", patient_name="Ada Smith", phone_number="555-123-4567"),
            _make_record("R2", patient_name="Bob Smith", phone_number="555-123-4567"),
            _make_record("R3", patient_name="Cal Smith", phone_number="555-999-0000"),
            _make_record("R4", patient_name="Dan Smith", phone_number="555-888-0000"),
        ]
        # All 4 share "smith" trigrams (df=4) and have disjoint first-name trigrams;
        # max_trigram_df=2 skips the trigram pass while phone_last_7 still retrieves (R1, R2).
        cfg = BlockingConfig(
            strategies=(STRATEGY_NAME_TRIGRAM, STRATEGY_PHONE_LAST_7),
            max_trigram_df=2,
        )
        res = generate_candidate_pairs(records, config=cfg)
        assert res.strategy_pair_counts[STRATEGY_NAME_TRIGRAM] == 0
        assert res.strategy_pair_counts[STRATEGY_PHONE_LAST_7] == 1
        assert res.unique_pairs_count == 1
        assert res.pairs[0].strategies == (STRATEGY_PHONE_LAST_7,)

        with pytest.raises(ValueError):
            BlockingConfig(max_trigram_df=1)

    def test_prefix_filter_trigram_matches_exact_jaccard_across_lengths(self) -> None:
        records = [
            _make_record("A1", patient_name="Al Li"),
            _make_record("A2", patient_name="Al Li"),
            _make_record("A3", patient_name="Jonathan Anderson"),
            _make_record("A4", patient_name="Johnathan Anderson"),
            _make_record("A5", patient_name="Michael Williams"),
            _make_record("A6", patient_name="Micheal Williams"),
        ]
        res_45 = generate_candidate_pairs(
            records, config=BlockingConfig(strategies=(STRATEGY_NAME_TRIGRAM,), trigram_threshold=0.45)
        )
        pair_ids_45 = {(p.record_id_1, p.record_id_2) for p in res_45.pairs}
        assert ("A1", "A2") in pair_ids_45
        assert ("A3", "A4") in pair_ids_45
        assert ("A5", "A6") in pair_ids_45

        res_100 = generate_candidate_pairs(
            records, config=BlockingConfig(strategies=(STRATEGY_NAME_TRIGRAM,), trigram_threshold=1.0)
        )
        assert {(p.record_id_1, p.record_id_2) for p in res_100.pairs} == {("A1", "A2")}


# ---------------------------------------------------------------------------
# Strategy 5: Sorted name tokens
# ---------------------------------------------------------------------------


class TestSortedNameTokens:
    def test_matches_swapped_titled_and_accented_names(self) -> None:
        r1 = _make_record("R1", patient_name="Dr. José García")
        r2 = _make_record("R2", patient_name="Garcia, Jose")
        assert keys_sorted_name_tokens(r1) == ("garcia jose",)
        assert keys_sorted_name_tokens(r2) == ("garcia jose",)

    def test_missing_or_title_only_produces_no_key(self) -> None:
        assert keys_sorted_name_tokens(_make_record("R1", patient_name="Dr.")) == ()
        assert keys_sorted_name_tokens(_make_record("R2", patient_name=None)) == ()


# ---------------------------------------------------------------------------
# Multi-pass orchestration, deduplication, missing fields, and edge cases
# ---------------------------------------------------------------------------


class TestGenerateCandidatePairs:
    def test_multi_strategy_deduplication_and_provenance(self) -> None:
        records = [
            _make_record(
                "REC-10",
                patient_name="Dr. Jane Doe",
                date_of_birth="1990-05-12",
                phone_number="(555) 123-4567",
            ),
            _make_record(
                "REC-02",
                patient_name="Doe, Jane",
                date_of_birth="12/05/1990",
                phone_number="+1-800-123-4567",
            ),
            _make_record(
                "REC-99",
                patient_name="Completely Different",
                date_of_birth="1950-01-01",
                phone_number="999-888-7777",
            ),
        ]
        result = generate_candidate_pairs(records)
        assert isinstance(result, BlockingResult)
        assert result.total_records == 3
        assert result.all_pairs_count == 3
        assert result.unique_pairs_count == 1
        assert result.reduction_ratio == pytest.approx(2 / 3)

        pair = result.pairs[0]
        assert isinstance(pair, CandidatePair)
        assert pair.record_id_1 == "REC-02"
        assert pair.record_id_2 == "REC-10"
        assert set(pair.strategies) == set(ALL_STRATEGIES)
        assert len(pair.blocking_keys) == len(ALL_STRATEGIES)
        assert pair.to_dict()["record_id_1"] == "REC-02"

        for strategy in ALL_STRATEGIES:
            assert result.strategy_pair_counts[strategy] == 1

    def test_no_self_pairs_and_no_artificial_keys_on_missing_records(self) -> None:
        records = [
            _make_record("A1", patient_name=None, date_of_birth=np.nan, phone_number=pd.NA),
            _make_record("A2", patient_name="", date_of_birth="", phone_number=""),
            _make_record("A3", patient_name="Dr.", date_of_birth="invalid", phone_number="123"),
        ]
        result = generate_candidate_pairs(records)
        assert result.unique_pairs_count == 0
        assert result.pairs == ()

    def test_dataframe_input_and_schema_support(self) -> None:
        df = pd.DataFrame(
            [
                _make_record(
                    101,
                    patient_name="Alice Brown",
                    date_of_birth="1985-07-20",
                    gender="F",
                    phone_number="555-222-3333",
                    address="12 Main St",
                    insurance_member_number="MEM123456",
                ),
                _make_record(
                    102,
                    patient_name="Brown, Alice",
                    date_of_birth="1985-07-20",
                    gender="F",
                    phone_number="555-222-3333",
                    address="12 Main Street",
                    insurance_member_number="MEM123456",
                ),
                _make_record(
                    103,
                    patient_name="Zack Miller",
                    date_of_birth="1972-11-04",
                    gender="M",
                    phone_number="555-999-0000",
                    address="99 Oak Ave",
                    insurance_member_number="MEM999999",
                ),
            ]
        )
        result = generate_candidate_pairs(df)
        assert result.total_records == 3
        assert result.unique_pairs_count == 1
        assert result.pairs[0].record_id_1 == 101
        assert result.pairs[0].record_id_2 == 102
        assert "Reduction ratio:" in result.summary()

    def test_max_block_size_skips_oversized_buckets(self) -> None:
        records = [
            _make_record(f"R{i}", phone_number="555-000-0000") for i in range(4)
        ]
        cfg = BlockingConfig(strategies=(STRATEGY_PHONE_LAST_7,), max_block_size=3)
        res = generate_candidate_pairs(records, config=cfg)
        assert res.unique_pairs_count == 0

    def test_empty_and_single_record_inputs(self) -> None:
        empty_res = generate_candidate_pairs([])
        assert empty_res.total_records == 0
        assert empty_res.all_pairs_count == 0
        assert empty_res.unique_pairs_count == 0
        assert empty_res.reduction_ratio == 0.0

        single_res = generate_candidate_pairs([_make_record("R1", patient_name="Jane Doe")])
        assert single_res.total_records == 1
        assert single_res.all_pairs_count == 0
        assert single_res.unique_pairs_count == 0

    def test_error_handling_for_ids_config_and_malformed_inputs(self) -> None:
        with pytest.raises(KeyError):
            generate_candidate_pairs([{"patient_name": "Jane Doe"}])

        with pytest.raises(ValueError):
            generate_candidate_pairs([_make_record(None, patient_name="Jane Doe")])

        with pytest.raises(ValueError):
            generate_candidate_pairs([_make_record("R1"), _make_record("R1")])

        with pytest.raises(ValueError):
            generate_candidate_pairs(
                [_make_record("R1", patient_name="Jane Doe", date_of_birth="not-a-date")],
                config=BlockingConfig(dob_errors="raise"),
            )

        with pytest.raises(TypeError):
            generate_candidate_pairs("not-a-record-list")

        with pytest.raises(TypeError):
            generate_candidate_pairs(["not-a-dict"])  # type: ignore[list-item]

        with pytest.raises(ValueError):
            BlockingConfig(strategies=())
        with pytest.raises(ValueError):
            BlockingConfig(strategies=("unknown_strategy",))
        with pytest.raises(ValueError):
            BlockingConfig(
                strategies=(STRATEGY_PHONE_LAST_7, STRATEGY_PHONE_LAST_7)
            )
        with pytest.raises(ValueError):
            BlockingConfig(trigram_threshold=0.0)
        with pytest.raises(ValueError):
            BlockingConfig(trigram_size=0)
        with pytest.raises(ValueError):
            BlockingConfig(max_block_size=1)
