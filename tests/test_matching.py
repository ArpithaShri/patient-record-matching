"""Unit tests for Module 1: Patient Record Normalisation."""

from __future__ import annotations

from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from normalise import (
    NormalizedDOB,
    NormalizedMemberNumber,
    normalize_address,
    normalize_dob,
    normalize_member_number,
    normalize_name,
    normalize_phone,
)

MISSING_VALUES = [None, "", "   ", "\t\n", float("nan"), np.nan, pd.NA, pd.NaT]


# ---------------------------------------------------------------------------
# normalize_name
# ---------------------------------------------------------------------------


class TestNormalizeName:
    @pytest.mark.parametrize("missing", MISSING_VALUES)
    def test_missing_values_preserved(self, missing: object) -> None:
        assert normalize_name(missing) is None  # type: ignore[arg-type]

    def test_lowercase_and_title_removal(self) -> None:
        assert normalize_name("Mr. John Smith") == "john smith"
        assert normalize_name("Mrs. Jane Doe") == "doe jane"
        assert normalize_name("Dr. Alice Brown") == "alice brown"
        assert normalize_name("Prof. Robert Taylor") == "robert taylor"

    def test_last_comma_first_and_token_sorting(self) -> None:
        expected = "jane mary"
        assert normalize_name("Mary Jane") == expected
        assert normalize_name("Jane Mary") == expected
        assert normalize_name("JANE, Mary") == expected
        assert normalize_name("JANE, Dr. Mary") == expected
        assert normalize_name("Mr. Mary Jane") == expected

    def test_punctuation_and_apostrophe_handling(self) -> None:
        assert normalize_name("O'Connor, Mary-Jane") == "jane mary oconnor"
        assert normalize_name("Mary Jane OConnor") == "jane mary oconnor"
        assert normalize_name("J.R. Smith") == "j r smith"
        assert normalize_name("J. R. Smith") == "j r smith"

    def test_unicode_accents_folded(self) -> None:
        assert normalize_name("José García") == "garcia jose"
        assert normalize_name("Jose Garcia") == "garcia jose"

    def test_sort_tokens_disabled_preserves_reordered_order(self) -> None:
        assert normalize_name("Smith, Dr. John", sort_tokens=False) == "john smith"

    def test_custom_titles(self) -> None:
        assert normalize_name("Mx. Alex Rivera", titles=["mx"]) == "alex rivera"

    def test_title_only_or_punctuation_only_returns_none(self) -> None:
        assert normalize_name("Dr.") is None
        assert normalize_name("--- !!! ...") is None

    @pytest.mark.parametrize("bad_input", [12345, ["John", "Doe"], {"name": "John"}])
    def test_invalid_types_raise_type_error(self, bad_input: object) -> None:
        with pytest.raises(TypeError):
            normalize_name(bad_input)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# normalize_dob
# ---------------------------------------------------------------------------


class TestNormalizeDOB:
    @pytest.mark.parametrize("missing", MISSING_VALUES)
    def test_missing_values_preserved(self, missing: object) -> None:
        assert normalize_dob(missing) is None  # type: ignore[arg-type]

    def test_unambiguous_iso_with_swappable_day_month(self) -> None:
        result = normalize_dob("1990-05-12")
        assert isinstance(result, NormalizedDOB)
        assert result.canonical == "1990-05-12"
        assert result.swapped == "1990-12-05"
        assert result.candidates == ("1990-05-12", "1990-12-05")
        assert result.is_ambiguous is False
        assert result.matched_formats == ("%Y-%m-%d",)

    def test_unambiguous_date_when_day_exceeds_12(self) -> None:
        result = normalize_dob("23/05/1990")
        assert result is not None
        assert result.canonical == "1990-05-23"
        assert result.swapped is None
        assert result.candidates == ("1990-05-23",)
        assert result.is_ambiguous is False
        assert result.matched_formats == ("%d/%m/%Y",)

    def test_ambiguous_date_never_silently_guessed(self) -> None:
        result = normalize_dob("05/12/1990")
        assert result is not None
        assert result.canonical is None
        assert result.swapped is None
        assert result.is_ambiguous is True
        assert result.candidates == ("1990-05-12", "1990-12-05")
        assert set(result.matched_formats) == {"%d/%m/%Y", "%m/%d/%Y"}

    def test_configurable_format_disambiguates_date(self) -> None:
        result = normalize_dob("05/12/1990", formats=("%d/%m/%Y",))
        assert result is not None
        assert result.canonical == "1990-12-05"
        assert result.swapped == "1990-05-12"
        assert result.candidates == ("1990-12-05", "1990-05-12")
        assert result.is_ambiguous is False

    def test_equal_day_and_month_not_ambiguous_and_not_swapped(self) -> None:
        result = normalize_dob("05/05/1990")
        assert result is not None
        assert result.canonical == "1990-05-05"
        assert result.swapped is None
        assert result.candidates == ("1990-05-05",)
        assert result.is_ambiguous is False

    def test_date_and_datetime_objects_and_to_dict(self) -> None:
        res_date = normalize_dob(date(1985, 3, 9))
        res_dt = normalize_dob(datetime(1985, 3, 9, 14, 30))
        assert res_date == res_dt
        assert res_date is not None
        assert res_date.to_dict() == {
            "canonical": "1985-03-09",
            "swapped": "1985-09-03",
            "candidates": ["1985-03-09", "1985-09-03"],
            "is_ambiguous": False,
            "matched_formats": [],
        }

    def test_leap_day_and_whitespace_handling(self) -> None:
        res = normalize_dob("  29   Feb   2020 ")
        assert res is not None
        assert res.canonical == "2020-02-29"
        assert res.swapped is None

    def test_hyphenated_month_abbreviation_format(self) -> None:
        res = normalize_dob("17-Nov-1978")
        assert res is not None
        assert res.canonical == "1978-11-17"
        assert res.is_ambiguous is False
        assert res.swapped is None

    @pytest.mark.parametrize(
        "malformed",
        ["not-a-date", "2021-02-29", "32/13/1990", "1990/15"],
    )
    def test_malformed_dates_raise_or_coerce(self, malformed: str) -> None:
        with pytest.raises(ValueError):
            normalize_dob(malformed)
        assert normalize_dob(malformed, errors="coerce") is None

    def test_invalid_configuration_raises(self) -> None:
        with pytest.raises(ValueError):
            normalize_dob("1990-01-01", formats=[])
        with pytest.raises(TypeError):
            normalize_dob("1990-01-01", formats=[123])  # type: ignore[list-item]
        with pytest.raises(ValueError):
            normalize_dob("1990-01-01", errors="ignore")  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_input", [19900512, ["1990-05-12"]])
    def test_invalid_types_raise_type_error(self, bad_input: object) -> None:
        with pytest.raises(TypeError):
            normalize_dob(bad_input)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# normalize_phone
# ---------------------------------------------------------------------------


class TestNormalizePhone:
    @pytest.mark.parametrize("missing", MISSING_VALUES)
    def test_missing_values_preserved(self, missing: object) -> None:
        assert normalize_phone(missing) is None  # type: ignore[arg-type]

    def test_standard_ten_digit_formats(self) -> None:
        assert normalize_phone("(555) 123-4567") == "5551234567"
        assert normalize_phone("555.123.4567") == "5551234567"

    def test_country_code_extracts_last_ten_digits(self) -> None:
        assert normalize_phone("+1 (555) 123-4567") == "5551234567"
        assert normalize_phone("0044 20 7946 0958") == "2079460958"

    def test_extensions_stripped_before_digit_extraction(self) -> None:
        assert normalize_phone("+1 (555) 123-4567 ext. 89") == "5551234567"
        assert normalize_phone("555-123-4567x104") == "5551234567"
        assert normalize_phone("555-123-4567 extension #5") == "5551234567"
        assert normalize_phone("ext 123") is None

    def test_short_local_number_and_min_length(self) -> None:
        assert normalize_phone("555-0199") == "5550199"
        assert normalize_phone("12345", min_length=7) is None

    def test_digitless_strings_return_none(self) -> None:
        assert normalize_phone("---") is None
        assert normalize_phone("no phone") is None

    def test_invalid_parameters_and_types(self) -> None:
        with pytest.raises(ValueError):
            normalize_phone("5551234567", target_length=0)
        with pytest.raises(ValueError):
            normalize_phone("5551234567", min_length=0)
        with pytest.raises(TypeError):
            normalize_phone(5551234567)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# normalize_address
# ---------------------------------------------------------------------------


class TestNormalizeAddress:
    @pytest.mark.parametrize("missing", MISSING_VALUES)
    def test_missing_values_preserved(self, missing: object) -> None:
        assert normalize_address(missing) is None  # type: ignore[arg-type]

    def test_expands_street_unit_and_directional_abbreviations(self) -> None:
        assert (
            normalize_address("123 N. Main St., Apt. 4B")
            == "123 north main street apartment 4b"
        )
        assert (
            normalize_address("456 Oak Ave, Ste 200, S.W.")
            == "456 oak avenue suite 200 southwest"
        )
        assert normalize_address("P.O. Box 789") == "post office box 789"
        assert normalize_address("789 Elm Blvd., Fl. 3") == "789 elm boulevard floor 3"

    def test_does_not_expand_substrings_inside_words(self) -> None:
        assert normalize_address("100 Eastern Pkwy") == "100 eastern parkway"
        assert normalize_address("200 High Street") == "200 high street"

    def test_custom_abbreviations_and_accents(self) -> None:
        assert normalize_address("10 Café Ln", abbreviations={"ln": "lane"}) == "10 cafe lane"

    def test_punctuation_only_returns_none(self) -> None:
        assert normalize_address(".,/#-") is None

    @pytest.mark.parametrize("bad_input", [123, ["123 Main St"]])
    def test_invalid_types_raise_type_error(self, bad_input: object) -> None:
        with pytest.raises(TypeError):
            normalize_address(bad_input)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# normalize_member_number
# ---------------------------------------------------------------------------


class TestNormalizeMemberNumber:
    @pytest.mark.parametrize("missing", MISSING_VALUES)
    def test_missing_values_preserved(self, missing: object) -> None:
        assert normalize_member_number(missing) is None  # type: ignore[arg-type]

    def test_full_member_number_preserves_characters_and_not_partial(self) -> None:
        result = normalize_member_number("ab-123 456")
        assert isinstance(result, NormalizedMemberNumber)
        assert result.value == "AB123456"
        assert result.is_partial is False
        assert result.to_dict() == {"value": "AB123456", "is_partial": False}

    def test_single_letter_x_prefix_not_treated_as_mask(self) -> None:
        result = normalize_member_number("X-123456")
        assert result == NormalizedMemberNumber(value="X123456", is_partial=False)

    @pytest.mark.parametrize(
        "raw,expected_value",
        [
            ("****5678", "5678"),
            ("***-**-6789", "6789"),
            ("XXXX1234", "1234"),
            ("xx-xx-9012", "9012"),
            ("x-x-1234", "1234"),
            ("•••5678", "5678"),
            ("AB***89", "AB89"),
            ("AB1234****", "AB1234"),
        ],
    )
    def test_masked_member_numbers_preserve_visible_and_flag_partial(
        self, raw: str, expected_value: str
    ) -> None:
        result = normalize_member_number(raw)
        assert result == NormalizedMemberNumber(value=expected_value, is_partial=True)

    def test_short_unmasked_number_flagged_partial(self) -> None:
        assert normalize_member_number("5678") == NormalizedMemberNumber(
            value="5678", is_partial=True
        )
        assert normalize_member_number("5678", min_full_length=4) == NormalizedMemberNumber(
            value="5678", is_partial=False
        )

    def test_fully_masked_or_punctuation_only_returns_none(self) -> None:
        assert normalize_member_number("****") is None
        assert normalize_member_number("XXXX-XXXX") is None
        assert normalize_member_number("---") is None

    def test_invalid_parameters_and_types(self) -> None:
        with pytest.raises(ValueError):
            normalize_member_number("AB123456", min_full_length=0)
        with pytest.raises(TypeError):
            normalize_member_number(12345678)  # type: ignore[arg-type]
