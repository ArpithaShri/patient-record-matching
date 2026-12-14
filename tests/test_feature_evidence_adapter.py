"""Contract tests for teammate feature outputs mapped to API explanations."""

from api.services.feature_evidence import adapt_feature_evidence
from api.services.reason_codes import (
    ReasonCode,
    RecommendedAction,
    assess_safety,
    generate_reasons,
)
from api.services.score_bands import DecisionBand


def _codes(features: dict[str, object]) -> list[ReasonCode]:
    adapted = adapt_feature_evidence(features)
    return [reason.code for reason in generate_reasons(adapted)]


def test_normalized_name_similarity_maps_without_inventing_spelling_reason() -> None:
    assert _codes(
        {
            "name_jaro_winkler": 1.0,
            "name_edit_similarity": 1.0,
            "name_token_sort_similarity": 1.0,
            "name_missing_either": 0,
        }
    ) == [ReasonCode.NAME_EXACT_MATCH]
    assert _codes(
        {
            "name_jaro_winkler": 0.91,
            "name_edit_similarity": 0.85,
            "name_token_sort_similarity": 0.88,
            "name_missing_either": 0,
        }
    ) == [ReasonCode.NAME_HIGH_SIMILARITY]
    assert ReasonCode.NAME_SPELLING_VARIATION not in _codes(
        {"name_jaro_winkler": 0.95, "name_missing_either": 0}
    )


def test_missing_name_does_not_become_a_match_from_zero_filled_scores() -> None:
    codes = _codes(
        {
            "name_jaro_winkler": 1.0,
            "name_edit_similarity": 1.0,
            "name_missing_either": 1,
        }
    )
    assert ReasonCode.NAME_EXACT_MATCH not in codes
    assert ReasonCode.NAME_HIGH_SIMILARITY not in codes


def test_dob_exact_match_and_numeric_binary_values_are_supported() -> None:
    codes = _codes(
        {
            "dob_exact_match": 1,
            "dob_day_month_swapped_match": 0.0,
            "dob_one_day_diff": 0,
            "dob_ambiguous_either": 0,
            "dob_missing_either": 0,
        }
    )
    assert codes == [ReasonCode.DOB_EXACT_MATCH]


def test_ambiguous_day_month_overlap_is_uncertainty_not_dob_conflict() -> None:
    codes = _codes(
        {
            "dob_exact_match": 0,
            "dob_day_month_swapped_match": 1,
            "dob_one_day_diff": 0,
            "dob_ambiguous_either": 1,
            "dob_missing_either": 0,
        }
    )
    assert ReasonCode.DOB_DAY_MONTH_SWAP in codes
    assert ReasonCode.DOB_CONFLICT not in codes


def test_dob_missing_or_one_day_difference_is_not_a_conflict() -> None:
    missing_codes = _codes(
        {
            "dob_exact_match": 0,
            "dob_day_month_swapped_match": 0,
            "dob_one_day_diff": 0,
            "dob_ambiguous_either": 0,
            "dob_missing_either": 1,
        }
    )
    one_day_codes = _codes(
        {
            "dob_exact_match": 0,
            "dob_day_month_swapped_match": 0,
            "dob_one_day_diff": 1,
            "dob_ambiguous_either": 0,
            "dob_missing_either": 0,
        }
    )
    assert ReasonCode.DOB_CONFLICT not in missing_codes
    assert ReasonCode.DOB_CONFLICT not in one_day_codes


def test_dob_conflict_requires_complete_unambiguous_present_values() -> None:
    assert _codes(
        {
            "dob_exact_match": 0,
            "dob_day_month_swapped_match": 0,
            "dob_one_day_diff": 0,
            "dob_ambiguous_either": 0,
            "dob_missing_either": 0,
        }
    ) == [ReasonCode.DOB_CONFLICT]
    assert ReasonCode.DOB_CONFLICT not in _codes(
        {"dob_exact_match": 0, "dob_missing_either": 0}
    )


def test_phone_suffix_match_is_not_exact_and_requires_review() -> None:
    adapted = adapt_feature_evidence(
        {"phone_exact_match": 0, "phone_last_7_match": 1, "phone_missing_either": 0}
    )
    codes = [reason.code for reason in generate_reasons(adapted)]
    safety = assess_safety(DecisionBand.AUTO_MATCH, adapted)
    assert ReasonCode.PHONE_SUFFIX_MATCH in codes
    assert ReasonCode.PHONE_EXACT_MATCH not in codes
    assert ReasonCode.PHONE_CONFLICT not in codes
    assert safety.recommended_action is RecommendedAction.MANUAL_REVIEW


def test_phone_exact_conflict_and_missing_scenarios_are_distinct() -> None:
    exact = _codes(
        {"phone_exact_match": True, "phone_last_7_match": True, "phone_missing_either": False}
    )
    mismatch = _codes(
        {"phone_exact_match": 0, "phone_last_7_match": 0, "phone_missing_either": 0}
    )
    missing = _codes(
        {"phone_exact_match": 0, "phone_last_7_match": 0, "phone_missing_either": 1}
    )
    assert exact == [ReasonCode.PHONE_EXACT_MATCH]
    assert mismatch == [ReasonCode.PHONE_CONFLICT]
    assert ReasonCode.PHONE_CONFLICT not in missing
    assert ReasonCode.PHONE_MISSING in missing


def test_insurance_full_and_partial_identifiers_remain_distinct() -> None:
    full = _codes(
        {
            "insurance_full_exact_match": 1,
            "insurance_exact_visible_match": 1,
            "insurance_partial_either": 0,
        }
    )
    partial = _codes(
        {
            "insurance_full_exact_match": 0,
            "insurance_exact_visible_match": 1,
            "insurance_partial_either": 1,
        }
    )
    assert ReasonCode.INSURANCE_FULL_MATCH in full
    assert ReasonCode.INSURANCE_PARTIAL_MATCH not in full
    assert ReasonCode.INSURANCE_PARTIAL_MATCH in partial
    assert ReasonCode.INSURANCE_FULL_MATCH not in partial


def test_unknown_insurance_evidence_does_not_create_a_mismatch() -> None:
    codes = _codes(
        {
            "insurance_full_exact_match": None,
            "insurance_exact_visible_match": None,
            "insurance_partial_either": None,
            "insurance_missing_either": 1,
        }
    )
    assert ReasonCode.INSURANCE_FULL_MATCH not in codes
    assert ReasonCode.INSURANCE_PARTIAL_MATCH not in codes
    assert ReasonCode.CONFLICTING_IDENTIFIERS not in codes


def test_adapter_does_not_invent_twin_family_or_identifier_conflicts() -> None:
    codes = _codes(
        {
            "gender_disagree": 1,
            "name_phonetic_surname_match": 0,
            "same_source_system": 1,
        }
    )
    assert ReasonCode.POSSIBLE_TWIN not in codes
    assert ReasonCode.POSSIBLE_FAMILY_MEMBER not in codes
    assert ReasonCode.CONFLICTING_IDENTIFIERS not in codes
