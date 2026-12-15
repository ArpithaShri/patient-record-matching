"""Translate teammate pair features into API reason-generator evidence."""

from collections.abc import Mapping
from math import isfinite
from numbers import Real
from typing import Any

_NAME_SIMILARITY_KEYS = (
    "name_jaro_winkler",
    "name_edit_similarity",
    "name_token_sort_similarity",
)


def _binary(value: object) -> bool | None:
    """Read a boolean or numeric 0/1 flag; treat all other values as unknown."""
    if isinstance(value, bool):
        return value
    if isinstance(value, Real):
        try:
            number = float(value)
        except (OverflowError, ValueError):
            return None
        if isfinite(number) and number in (0.0, 1.0):
            return number == 1.0
    return None


def _similarity(value: object) -> float | None:
    """Return a valid normalized similarity in [0, 1]."""
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    return number if isfinite(number) and 0.0 <= number <= 1.0 else None


def _flag(features: Mapping[str, Any], key: str) -> bool | None:
    return _binary(features.get(key))


def adapt_feature_evidence(
    features: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Map verified feature semantics to reason-code inputs without guessing.

    The team feature extractor emits finite [0, 1] similarities and numeric
    0/1 flags. Only complete, present evidence is used to derive a conflict.
    Original feature keys and values remain in the returned mapping.
    """
    adapted = dict(features or {})

    name_missing = _flag(adapted, "name_missing_either")
    name_scores = {
        key: score
        for key in _NAME_SIMILARITY_KEYS
        if (score := _similarity(adapted.get(key))) is not None
    }
    if name_missing is not True and name_scores:
        jaro_winkler = name_scores.get("name_jaro_winkler")
        if jaro_winkler == 1.0:
            adapted.setdefault("name_exact_match", True)
        else:
            # Each source metric is normalized to [0, 1]. The API's existing
            # provisional high-similarity reason applies to the best reported
            # metric, without treating similarity as a conflict or spelling
            # diagnosis.
            adapted.setdefault("name_similarity", max(name_scores.values()))

    dob_exact = _flag(adapted, "dob_exact_match")
    dob_swap = _flag(adapted, "dob_day_month_swapped_match")
    dob_missing = _flag(adapted, "dob_missing_either")
    dob_ambiguous = _flag(adapted, "dob_ambiguous_either")
    dob_one_day = _flag(adapted, "dob_one_day_diff")
    if dob_exact is True:
        adapted.setdefault("dob_match", True)
    if dob_swap is True:
        # Team semantics include both true transpositions and ambiguous-format
        # candidate overlap, so the API reports uncertainty rather than proof.
        adapted.setdefault("dob_day_month_swap", True)
    if (
        dob_exact is False
        and dob_missing is False
        and dob_ambiguous is not None
        and dob_swap is False
        and dob_one_day is False
    ):
        adapted.setdefault("dob_conflict", True)

    phone_exact = _flag(adapted, "phone_exact_match")
    phone_suffix = _flag(adapted, "phone_last_7_match")
    phone_missing = _flag(adapted, "phone_missing_either")
    if phone_exact is True:
        adapted.setdefault("phone_match", True)
    elif phone_exact is False and phone_suffix is True and phone_missing is False:
        adapted.setdefault("phone_suffix_match", True)
    elif phone_exact is False and phone_suffix is False and phone_missing is False:
        adapted.setdefault("phone_conflict", True)
    if phone_missing is True:
        adapted.setdefault("phone_missing", True)

    address_missing = _flag(adapted, "address_missing_either")
    if address_missing is True:
        adapted.setdefault("address_missing", True)

    insurance_full = _flag(adapted, "insurance_full_exact_match")
    insurance_visible = _flag(adapted, "insurance_exact_visible_match")
    insurance_partial = _flag(adapted, "insurance_partial_either")
    insurance_missing = _flag(adapted, "insurance_missing_either")
    if insurance_full is True:
        adapted.setdefault("insurance_full_match", True)
    elif (
        insurance_full is False
        and insurance_visible is True
        and insurance_partial is True
    ):
        adapted.setdefault("insurance_partial_match", True)
    elif (
        insurance_full is False
        and insurance_visible is False
        and insurance_partial is False
        and insurance_missing is False
    ):
        adapted.setdefault("insurance_conflict", True)

    gender_disagree = _flag(adapted, "gender_disagree")
    gender_missing = _flag(adapted, "gender_missing_either")
    if (
        gender_disagree is True
        and gender_missing is not True
        and (
            dob_missing is True
            or adapted.get("dob_conflict") is True
            or name_missing is True
        )
    ):
        adapted.setdefault("gender_conflict", True)

    name_init_compat = _flag(adapted, "name_initial_compatible")
    surname_phonetic = _flag(adapted, "name_phonetic_surname_match")
    jw_score = name_scores.get("name_jaro_winkler")
    ts_score = name_scores.get("name_token_sort_similarity")
    addr_sim = _similarity(adapted.get("address_similarity"))
    if (
        name_missing is False
        and name_init_compat is False
        and jw_score is not None
        and ts_score is not None
        and ts_score < 0.90
        and (jw_score < 0.90 or ts_score < 0.75)
    ):
        supporting: list[str] = []
        if dob_exact is True:
            supporting.append("dob_match")
        if phone_exact is True:
            supporting.append("phone_match")
        if addr_sim is not None and addr_sim >= 0.90:
            supporting.append("address_similarity")
        if surname_phonetic is True:
            supporting.append("name_phonetic_surname_match")

        if dob_exact is True and len(supporting) >= 2:
            adapted.setdefault("possible_twin", True)
            adapted.setdefault("twin_supporting_features", supporting)
        elif dob_missing is True:
            if len(supporting) >= 2:
                adapted.setdefault("possible_family_member", True)
                adapted.setdefault("family_supporting_features", supporting)
            elif surname_phonetic is False:
                adapted.setdefault("name_conflict", True)

    return adapted
