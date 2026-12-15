"""Deterministic explanations and safety assessment from explicit feature evidence.

Provisional feature contract for Person 2's matcher:

* Boolean evidence keys use ``true`` for a confirmed fact and ``false`` only
  when both values were present and explicitly disagreed. An absent key means
  unknown, never mismatch.
* ``name_similarity`` and ``address_similarity`` are finite values in [0, 1].
  Values >= 0.90 are provisionally described as high similarity; similarity
  alone never implies a spelling error or identity conflict.
* ``phone_missing`` and ``address_missing`` are explicit availability signals.
* ``possible_twin`` / ``possible_family_member`` require at least two distinct,
  present keys named in ``twin_supporting_features`` /
  ``family_supporting_features``.
* ``identifier_conflict`` is an explicit strong conflict. Alternatively,
  ``conflicting_identifier_types`` must name at least two conflicting kinds.

These names and the 0.90 similarity threshold are provisional and require
confirmation with Person 2. No explanations are inferred from the overall score.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from numbers import Real
from typing import Any

from pydantic import BaseModel, ConfigDict

from api.services.score_bands import DecisionBand


class ReasonCode(StrEnum):
    NAME_EXACT_MATCH = "NAME_EXACT_MATCH"
    NAME_HIGH_SIMILARITY = "NAME_HIGH_SIMILARITY"
    NAME_SPELLING_VARIATION = "NAME_SPELLING_VARIATION"
    DOB_EXACT_MATCH = "DOB_EXACT_MATCH"
    DOB_DAY_MONTH_SWAP = "DOB_DAY_MONTH_SWAP"
    PHONE_EXACT_MATCH = "PHONE_EXACT_MATCH"
    PHONE_SUFFIX_MATCH = "PHONE_SUFFIX_MATCH"
    ADDRESS_HIGH_SIMILARITY = "ADDRESS_HIGH_SIMILARITY"
    INSURANCE_PARTIAL_MATCH = "INSURANCE_PARTIAL_MATCH"
    INSURANCE_FULL_MATCH = "INSURANCE_FULL_MATCH"
    INSURANCE_CONFLICT = "INSURANCE_CONFLICT"
    DOB_CONFLICT = "DOB_CONFLICT"
    NAME_CONFLICT = "NAME_CONFLICT"
    PHONE_CONFLICT = "PHONE_CONFLICT"
    GENDER_CONFLICT = "GENDER_CONFLICT"
    PHONE_MISSING = "PHONE_MISSING"
    ADDRESS_MISSING = "ADDRESS_MISSING"
    INSUFFICIENT_INFORMATION = "INSUFFICIENT_INFORMATION"
    POSSIBLE_TWIN = "POSSIBLE_TWIN"
    POSSIBLE_FAMILY_MEMBER = "POSSIBLE_FAMILY_MEMBER"
    CONFLICTING_IDENTIFIERS = "CONFLICTING_IDENTIFIERS"


class ReasonCategory(StrEnum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    UNCERTAINTY = "uncertainty"


class RecommendedAction(StrEnum):
    AUTO_MATCH_ELIGIBLE = "auto_match_eligible"
    MANUAL_REVIEW = "manual_review"
    NO_MATCH = "no_match"


class Reason(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: ReasonCode
    message: str
    category: ReasonCategory


@dataclass(frozen=True)
class SafetyAssessment:
    requires_review: bool
    safety_flags: tuple[ReasonCode, ...]
    recommended_action: RecommendedAction


_REASON_DETAILS: dict[ReasonCode, tuple[str, ReasonCategory]] = {
    ReasonCode.NAME_EXACT_MATCH: (
        "Patient names match exactly after normalization.",
        ReasonCategory.POSITIVE,
    ),
    ReasonCode.NAME_HIGH_SIMILARITY: (
        "Patient names are highly similar.",
        ReasonCategory.POSITIVE,
    ),
    ReasonCode.NAME_SPELLING_VARIATION: (
        "The matcher identified a supported name spelling variation.",
        ReasonCategory.POSITIVE,
    ),
    ReasonCode.DOB_EXACT_MATCH: (
        "Dates of birth are identical.",
        ReasonCategory.POSITIVE,
    ),
    ReasonCode.DOB_DAY_MONTH_SWAP: (
        "DOB values overlap under a day/month-swapped interpretation; verify them.",
        ReasonCategory.UNCERTAINTY,
    ),
    ReasonCode.PHONE_EXACT_MATCH: ("Phone numbers match.", ReasonCategory.POSITIVE),
    ReasonCode.PHONE_SUFFIX_MATCH: (
        "The final seven phone digits match; this is not a full phone match.",
        ReasonCategory.UNCERTAINTY,
    ),
    ReasonCode.ADDRESS_HIGH_SIMILARITY: (
        "Addresses are highly similar.",
        ReasonCategory.POSITIVE,
    ),
    ReasonCode.INSURANCE_PARTIAL_MATCH: (
        "Visible portions of partial insurance identifiers match.",
        ReasonCategory.UNCERTAINTY,
    ),
    ReasonCode.INSURANCE_FULL_MATCH: (
        "Full insurance member identifiers match exactly.",
        ReasonCategory.POSITIVE,
    ),
    ReasonCode.INSURANCE_CONFLICT: (
        "Full insurance member identifiers conflict.",
        ReasonCategory.NEGATIVE,
    ),
    ReasonCode.DOB_CONFLICT: (
        "Dates of birth conflict.",
        ReasonCategory.NEGATIVE,
    ),
    ReasonCode.NAME_CONFLICT: ("Patient names conflict.", ReasonCategory.NEGATIVE),
    ReasonCode.PHONE_CONFLICT: ("Phone numbers conflict.", ReasonCategory.NEGATIVE),
    ReasonCode.GENDER_CONFLICT: (
        "Recorded genders disagree alongside missing or conflicting demographic evidence; verification is required.",
        ReasonCategory.UNCERTAINTY,
    ),
    ReasonCode.PHONE_MISSING: (
        "Phone evidence is missing from at least one record.",
        ReasonCategory.UNCERTAINTY,
    ),
    ReasonCode.ADDRESS_MISSING: (
        "Address evidence is missing from at least one record.",
        ReasonCategory.UNCERTAINTY,
    ),
    ReasonCode.INSUFFICIENT_INFORMATION: (
        "There is insufficient supported feature evidence to assess this candidate.",
        ReasonCategory.UNCERTAINTY,
    ),
    ReasonCode.POSSIBLE_TWIN: (
        "Multiple features indicate a possible twin; review is required.",
        ReasonCategory.UNCERTAINTY,
    ),
    ReasonCode.POSSIBLE_FAMILY_MEMBER: (
        "Multiple features indicate a possible family lookalike; review is required.",
        ReasonCategory.UNCERTAINTY,
    ),
    ReasonCode.CONFLICTING_IDENTIFIERS: (
        "Multiple identity identifiers conflict.",
        ReasonCategory.NEGATIVE,
    ),
}

_SIMILARITY_THRESHOLD = 0.90
_CONFLICT_CODES = (
    ReasonCode.DOB_CONFLICT,
    ReasonCode.NAME_CONFLICT,
    ReasonCode.PHONE_CONFLICT,
    ReasonCode.INSURANCE_CONFLICT,
    ReasonCode.CONFLICTING_IDENTIFIERS,
)


def _is_true(features: Mapping[str, Any], key: str) -> bool:
    value = features.get(key)
    if isinstance(value, bool):
        return value
    return (
        isinstance(value, Real)
        and isfinite(float(value))
        and float(value) == 1.0
    )


def _is_false(features: Mapping[str, Any], key: str) -> bool:
    value = features.get(key)
    if isinstance(value, bool):
        return not value
    return (
        isinstance(value, Real)
        and isfinite(float(value))
        and float(value) == 0.0
    )


def _high_similarity(value: object) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        numeric_value = float(value)
    except (OverflowError, ValueError):
        return False
    return isfinite(numeric_value) and _SIMILARITY_THRESHOLD <= numeric_value <= 1


def _positive_feature(features: Mapping[str, Any], key: str) -> bool:
    value = features.get(key)
    if _is_true(features, key):
        return True
    return key in {"name_similarity", "address_similarity"} and _high_similarity(value)


def _has_multiple_supported_features(
    features: Mapping[str, Any], evidence_key: str
) -> bool:
    evidence = features.get(evidence_key)
    if not isinstance(evidence, list) or not all(
        isinstance(item, str) for item in evidence
    ):
        return False
    supported = {key for key in evidence if _positive_feature(features, key)}
    return len(supported) >= 2


def generate_reasons(features: Mapping[str, Any] | None) -> tuple[Reason, ...]:
    """Return ordered, non-duplicated reasons justified by named feature keys."""
    evidence = features or {}
    codes: list[ReasonCode] = []

    if _is_true(evidence, "name_exact_match"):
        codes.append(ReasonCode.NAME_EXACT_MATCH)
    elif _high_similarity(evidence.get("name_similarity")):
        codes.append(ReasonCode.NAME_HIGH_SIMILARITY)
    if _is_true(evidence, "name_spelling_variation"):
        codes.append(ReasonCode.NAME_SPELLING_VARIATION)

    if _is_true(evidence, "dob_day_month_swap"):
        codes.append(ReasonCode.DOB_DAY_MONTH_SWAP)
    elif _is_true(evidence, "dob_match"):
        codes.append(ReasonCode.DOB_EXACT_MATCH)
    if _is_true(evidence, "dob_conflict") or _is_false(evidence, "dob_match"):
        codes.append(ReasonCode.DOB_CONFLICT)

    if _is_true(evidence, "phone_match"):
        codes.append(ReasonCode.PHONE_EXACT_MATCH)
    if _is_true(evidence, "phone_suffix_match"):
        codes.append(ReasonCode.PHONE_SUFFIX_MATCH)
    if _is_true(evidence, "phone_conflict") or _is_false(evidence, "phone_match"):
        codes.append(ReasonCode.PHONE_CONFLICT)
    if _is_true(evidence, "phone_missing"):
        codes.append(ReasonCode.PHONE_MISSING)

    if _high_similarity(evidence.get("address_similarity")):
        codes.append(ReasonCode.ADDRESS_HIGH_SIMILARITY)
    if _is_true(evidence, "address_missing"):
        codes.append(ReasonCode.ADDRESS_MISSING)
    if _is_true(evidence, "insurance_partial_match"):
        codes.append(ReasonCode.INSURANCE_PARTIAL_MATCH)
    if _is_true(evidence, "insurance_full_match"):
        codes.append(ReasonCode.INSURANCE_FULL_MATCH)
    if _is_true(evidence, "insurance_conflict"):
        codes.append(ReasonCode.INSURANCE_CONFLICT)

    if _is_true(evidence, "name_conflict"):
        codes.append(ReasonCode.NAME_CONFLICT)
    if _is_true(evidence, "gender_conflict"):
        codes.append(ReasonCode.GENDER_CONFLICT)
    conflicting_types = evidence.get("conflicting_identifier_types")
    if _is_true(evidence, "identifier_conflict") or (
        isinstance(conflicting_types, list)
        and len({item for item in conflicting_types if isinstance(item, str)}) >= 2
    ):
        codes.append(ReasonCode.CONFLICTING_IDENTIFIERS)
    if _is_true(evidence, "possible_twin") and _has_multiple_supported_features(
        evidence, "twin_supporting_features"
    ):
        codes.append(ReasonCode.POSSIBLE_TWIN)
    if _is_true(
        evidence, "possible_family_member"
    ) and _has_multiple_supported_features(evidence, "family_supporting_features"):
        codes.append(ReasonCode.POSSIBLE_FAMILY_MEMBER)

    meaningful_evidence = (
        any(code in _CONFLICT_CODES for code in codes)
        or any(_REASON_DETAILS[code][1] is ReasonCategory.POSITIVE for code in codes)
        or ReasonCode.DOB_DAY_MONTH_SWAP in codes
        or ReasonCode.PHONE_SUFFIX_MATCH in codes
        or ReasonCode.INSURANCE_PARTIAL_MATCH in codes
        or ReasonCode.GENDER_CONFLICT in codes
    )
    if not meaningful_evidence:
        codes.append(ReasonCode.INSUFFICIENT_INFORMATION)

    # Preserve declaration order while ensuring no duplicate reason codes.
    unique_codes = tuple(dict.fromkeys(codes))
    return tuple(
        Reason(
            code=code,
            message=_REASON_DETAILS[code][0],
            category=_REASON_DETAILS[code][1],
        )
        for code in unique_codes
    )


def assess_safety(
    raw_band: DecisionBand,
    features: Mapping[str, Any] | None,
    reasons: tuple[Reason, ...] | None = None,
) -> SafetyAssessment:
    """Keep raw score classification while recommending review for conflicts."""
    active_reasons = reasons if reasons is not None else generate_reasons(features)
    reason_codes = {reason.code for reason in active_reasons}
    flags = [code for code in _CONFLICT_CODES if code in reason_codes]
    for warning in (
        ReasonCode.POSSIBLE_TWIN,
        ReasonCode.POSSIBLE_FAMILY_MEMBER,
        ReasonCode.DOB_DAY_MONTH_SWAP,
        ReasonCode.PHONE_SUFFIX_MATCH,
        ReasonCode.INSURANCE_PARTIAL_MATCH,
        ReasonCode.GENDER_CONFLICT,
    ):
        if warning in reason_codes:
            flags.append(warning)
    if (
        raw_band is DecisionBand.AUTO_MATCH
        and ReasonCode.INSUFFICIENT_INFORMATION in reason_codes
    ):
        flags.append(ReasonCode.INSUFFICIENT_INFORMATION)

    if flags or raw_band is DecisionBand.REVIEW:
        action = RecommendedAction.MANUAL_REVIEW
    elif raw_band is DecisionBand.AUTO_MATCH:
        action = RecommendedAction.AUTO_MATCH_ELIGIBLE
    else:
        action = RecommendedAction.NO_MATCH

    return SafetyAssessment(
        requires_review=action is RecommendedAction.MANUAL_REVIEW,
        safety_flags=tuple(dict.fromkeys(flags)),
        recommended_action=action,
    )
