"""Evidence-grounding and safety tests for deterministic reason generation."""

import pytest

from api.services.reason_codes import (
    ReasonCategory,
    ReasonCode,
    RecommendedAction,
    assess_safety,
    generate_reasons,
)
from api.services.score_bands import DecisionBand


def reason_codes(features: dict[str, object]) -> list[ReasonCode]:
    return [reason.code for reason in generate_reasons(features)]


def test_name_reasons_use_explicit_exact_similarity_and_spelling_evidence() -> None:
    assert reason_codes({"name_exact_match": True}) == [ReasonCode.NAME_EXACT_MATCH]
    assert reason_codes({"name_similarity": 0.95}) == [ReasonCode.NAME_HIGH_SIMILARITY]
    assert reason_codes({"name_spelling_variation": True}) == [
        ReasonCode.NAME_SPELLING_VARIATION
    ]
    assert reason_codes({"name_similarity": 0.40}) == [
        ReasonCode.INSUFFICIENT_INFORMATION
    ]
    assert reason_codes({"name_conflict": True}) == [ReasonCode.NAME_CONFLICT]


def test_dob_exact_day_month_swap_and_conflict_reasons() -> None:
    assert reason_codes({"dob_match": True}) == [ReasonCode.DOB_EXACT_MATCH]
    assert reason_codes({"dob_day_month_swap": True}) == [ReasonCode.DOB_DAY_MONTH_SWAP]
    assert reason_codes({"dob_match": False}) == [ReasonCode.DOB_CONFLICT]
    assert reason_codes({"dob_conflict": True}) == [ReasonCode.DOB_CONFLICT]


def test_phone_match_missing_and_conflict_are_distinct() -> None:
    assert reason_codes({"phone_match": True}) == [ReasonCode.PHONE_EXACT_MATCH]
    assert reason_codes({"phone_missing": True}) == [
        ReasonCode.PHONE_MISSING,
        ReasonCode.INSUFFICIENT_INFORMATION,
    ]
    assert reason_codes({"phone_match": False}) == [ReasonCode.PHONE_CONFLICT]


def test_address_and_partial_insurance_evidence() -> None:
    assert reason_codes({"address_missing": True}) == [
        ReasonCode.ADDRESS_MISSING,
        ReasonCode.INSUFFICIENT_INFORMATION,
    ]
    assert reason_codes({"address_similarity": 0.92}) == [
        ReasonCode.ADDRESS_HIGH_SIMILARITY
    ]
    assert reason_codes({"insurance_partial_match": True}) == [
        ReasonCode.INSURANCE_PARTIAL_MATCH
    ]


def test_twin_and_family_warnings_require_multiple_present_supporting_features() -> (
    None
):
    assert reason_codes({"possible_twin": True, "dob_match": True}) == [
        ReasonCode.DOB_EXACT_MATCH
    ]
    twin = {
        "possible_twin": True,
        "twin_supporting_features": ["dob_match", "name_similarity"],
        "dob_match": True,
        "name_similarity": 0.97,
    }
    family = {
        "possible_family_member": True,
        "family_supporting_features": ["name_similarity", "address_similarity"],
        "name_similarity": 0.92,
        "address_similarity": 0.91,
    }
    assert ReasonCode.POSSIBLE_TWIN in reason_codes(twin)
    assert ReasonCode.POSSIBLE_FAMILY_MEMBER in reason_codes(family)


def test_conflicting_identifiers_requires_explicit_multiple_conflicts() -> None:
    assert reason_codes({"identifier_conflict": True}) == [
        ReasonCode.CONFLICTING_IDENTIFIERS
    ]
    assert reason_codes({"conflicting_identifier_types": ["dob", "phone"]}) == [
        ReasonCode.CONFLICTING_IDENTIFIERS
    ]
    assert reason_codes({"conflicting_identifier_types": ["dob"]}) == [
        ReasonCode.INSUFFICIENT_INFORMATION
    ]


def test_empty_unknown_and_missing_features_are_not_mismatches() -> None:
    assert reason_codes({}) == [ReasonCode.INSUFFICIENT_INFORMATION]
    assert reason_codes({"future_unknown_feature": True}) == [
        ReasonCode.INSUFFICIENT_INFORMATION
    ]
    assert reason_codes({"phone_match": None}) == [ReasonCode.INSUFFICIENT_INFORMATION]
    assert reason_codes({"phone_match": False}) == [ReasonCode.PHONE_CONFLICT]


def test_reason_codes_are_unique_ordered_deterministic_and_categorized() -> None:
    features = {"dob_match": False, "dob_conflict": True, "phone_missing": True}

    first = generate_reasons(features)
    second = generate_reasons(features)

    assert first == second
    assert [reason.code for reason in first] == [
        ReasonCode.DOB_CONFLICT,
        ReasonCode.PHONE_MISSING,
    ]
    assert first[0].category is ReasonCategory.NEGATIVE
    assert first[1].category is ReasonCategory.UNCERTAINTY


@pytest.mark.parametrize(
    ("band", "features", "expected_action", "expected_review"),
    [
        (
            DecisionBand.AUTO_MATCH,
            {"name_exact_match": True},
            RecommendedAction.AUTO_MATCH_ELIGIBLE,
            False,
        ),
        (
            DecisionBand.AUTO_MATCH,
            {"identifier_conflict": True},
            RecommendedAction.MANUAL_REVIEW,
            True,
        ),
        (
            DecisionBand.REVIEW,
            {"name_similarity": 0.91},
            RecommendedAction.MANUAL_REVIEW,
            True,
        ),
        (
            DecisionBand.AUTO_MATCH,
            {"dob_day_month_swap": True},
            RecommendedAction.MANUAL_REVIEW,
            True,
        ),
        (
            DecisionBand.NO_MATCH,
            {"name_similarity": 0.2},
            RecommendedAction.NO_MATCH,
            False,
        ),
        (
            DecisionBand.AUTO_MATCH,
            {},
            RecommendedAction.MANUAL_REVIEW,
            True,
        ),
        (
            DecisionBand.AUTO_MATCH,
            {"name_exact_match": True, "insurance_conflict": True},
            RecommendedAction.MANUAL_REVIEW,
            True,
        ),
        (
            DecisionBand.AUTO_MATCH,
            {"name_exact_match": True, "gender_conflict": True},
            RecommendedAction.MANUAL_REVIEW,
            True,
        ),
    ],
)
def test_safety_recommendations_keep_raw_band_separate(
    band: DecisionBand,
    features: dict[str, object],
    expected_action: RecommendedAction,
    expected_review: bool,
) -> None:
    assessment = assess_safety(band, features)

    assert assessment.recommended_action is expected_action
    assert assessment.requires_review is expected_review
    if features.get("identifier_conflict"):
        assert ReasonCode.CONFLICTING_IDENTIFIERS in assessment.safety_flags
