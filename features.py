"""Module 3: Similarity Feature Engineering for Patient Record Matching.

Computes deterministic, numeric pairwise similarity and missingness features for
candidate record pairs using the normalisation outputs of :mod:`normalise` and
candidate pairs produced by :mod:`blocking`.

Expected sample schema columns (configurable via :class:`FeatureConfig`):
``source_record_id``, ``patient_name``, ``date_of_birth``, ``gender``,
``phone_number``, ``address``, ``insurance_member_number``, ``source_system``,
``record_date``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import math
import numbers
from typing import Any, Callable, Iterable, Literal, Mapping, Optional, Sequence, Union

import jellyfish
from rapidfuzz import distance as rf_distance
from rapidfuzz import fuzz as rf_fuzz

from blocking import BlockingResult, CandidatePair
from normalise import (
    NormalizedDOB,
    NormalizedMemberNumber,
    normalize_address,
    normalize_dob,
    normalize_member_number,
    normalize_name,
    normalize_phone,
)

__all__ = [
    "FEATURE_DESCRIPTIONS",
    "FEATURE_NAMES",
    "FeatureConfig",
    "extract_candidate_pair_features",
    "extract_pair_features",
]

NumericValue = Union[int, float]

_GENERATIONAL_SUFFIXES: frozenset[str] = frozenset({"jr", "sr", "ii", "iii", "iv", "v"})

_PHONETIC_ENCODERS: dict[str, Callable[[str], str]] = {
    "metaphone": jellyfish.metaphone,
    "soundex": jellyfish.soundex,
    "nysiis": jellyfish.nysiis,
}

_GENDER_ALIASES: dict[str, str] = {
    "m": "m",
    "male": "m",
    "man": "m",
    "f": "f",
    "female": "f",
    "woman": "f",
    "x": "other",
    "nb": "other",
    "nonbinary": "other",
    "non-binary": "other",
    "non binary": "other",
    "o": "other",
    "other": "other",
}

_GENDER_UNKNOWN_TOKENS: frozenset[str] = frozenset(
    {"u", "unk", "unknown", "na", "n/a", "none", "unspecified", "not specified"}
)

FEATURE_DESCRIPTIONS: dict[str, str] = {
    # Name features
    "name_jaro_winkler": "Jaro-Winkler similarity [0, 1] on title-free, ordered normalised names.",
    "name_edit_similarity": "Normalised Levenshtein similarity [0, 1] on title-free, ordered normalised names.",
    "name_token_sort_similarity": "Token-sorted RapidFuzz similarity [0, 1] on title-free normalised names.",
    "name_phonetic_surname_match": "1 if phonetic surname codes match and are non-empty, else 0.",
    "name_first_last_swapped": "1 if ordered names differ but represent swapped name tokens, else 0.",
    "name_initial_compatible": "1 if name tokens are compatible with initial abbreviations, else 0.",
    "name_missing_either": "1 if patient_name is missing in at least one record, else 0.",
    "name_missing_both": "1 if patient_name is missing in both records, else 0.",
    # Date of birth features
    "dob_exact_match": "1 if both DOBs are unambiguous and match on the exact ISO date, else 0.",
    "dob_day_month_swapped_match": "1 if DOBs match only under day/month swap or ambiguous candidate overlap, else 0.",
    "dob_one_day_diff": "1 if parsed DOBs differ by exactly 1 calendar day, else 0.",
    "dob_ambiguous_either": "1 if either DOB is ambiguous across configured formats, else 0.",
    "dob_missing_either": "1 if date_of_birth is missing or unparseable in at least one record, else 0.",
    "dob_missing_both": "1 if date_of_birth is missing or unparseable in both records, else 0.",
    # Phone features
    "phone_exact_match": "1 if normalised phone digit strings match exactly, else 0.",
    "phone_last_7_match": "1 if trailing 7 digits of both phone numbers match, else 0.",
    "phone_missing_either": "1 if phone_number is missing or has no digits in at least one record, else 0.",
    "phone_missing_both": "1 if phone_number is missing or has no digits in both records, else 0.",
    # Address features
    "address_similarity": "Token-sorted similarity [0, 1] on normalised expanded addresses.",
    "address_exact_match": "1 if normalised addresses match exactly, else 0.",
    "address_missing_either": "1 if address is missing in at least one record, else 0.",
    "address_missing_both": "1 if address is missing in both records, else 0.",
    # Insurance member number features
    "insurance_visible_similarity": "Normalised Levenshtein similarity [0, 1] on preserved visible characters.",
    "insurance_partial_either": "1 if at least one member number is masked or partial, else 0.",
    "insurance_exact_visible_match": "1 if preserved visible member-number strings are identical, else 0.",
    "insurance_full_exact_match": "1 if visible strings match identically and neither number is partial/masked, else 0.",
    "insurance_missing_either": "1 if insurance_member_number has no visible characters in at least one record, else 0.",
    "insurance_missing_both": "1 if insurance_member_number has no visible characters in both records, else 0.",
    # Other features
    "gender_agree": "1 if both normalised genders are known and identical, else 0.",
    "gender_disagree": "1 if both normalised genders are known and different, else 0.",
    "gender_missing_either": "1 if gender is missing or unknown in at least one record, else 0.",
    "gender_missing_both": "1 if gender is missing or unknown in both records, else 0.",
    "same_source_system": "1 if both records originate from the same non-missing source_system, else 0.",
    "source_system_missing_either": "1 if source_system is missing in at least one record, else 0.",
}

FEATURE_NAMES: tuple[str, ...] = tuple(FEATURE_DESCRIPTIONS.keys())


@dataclass(frozen=True)
class FeatureConfig:
    """Configuration for pairwise similarity feature extraction.

    Attributes:
        id_column: Field name containing the unique source record identifier.
        name_column: Field name containing the patient name.
        dob_column: Field name containing the date of birth.
        gender_column: Field name containing gender.
        phone_column: Field name containing the phone number.
        address_column: Field name containing the street/mailing address.
        insurance_column: Field name containing the insurance member number.
        source_system_column: Field name containing the source system identifier.
        phonetic_algorithm: Phonetic encoder for surname agreement
            (``"metaphone"``, ``"soundex"``, or ``"nysiis"``).
        dob_formats: Optional ``strptime`` formats passed to
            :func:`normalise.normalize_dob`.
        dob_errors: Error mode passed to :func:`normalise.normalize_dob`
            (defaults to ``"coerce"`` so malformed DOBs become missing rather
            than aborting feature extraction).
        address_abbreviations: Optional custom address abbreviation map passed
            to :func:`normalise.normalize_address`.
        member_min_full_length: Minimum visible length for non-partial member
            numbers passed to :func:`normalise.normalize_member_number`.
    """

    id_column: str = "source_record_id"
    name_column: str = "patient_name"
    dob_column: str = "date_of_birth"
    gender_column: str = "gender"
    phone_column: str = "phone_number"
    address_column: str = "address"
    insurance_column: str = "insurance_member_number"
    source_system_column: str = "source_system"
    phonetic_algorithm: Literal["metaphone", "soundex", "nysiis"] = "metaphone"
    dob_formats: Optional[Sequence[str]] = None
    dob_errors: Literal["coerce", "raise"] = "coerce"
    address_abbreviations: Optional[Mapping[str, str]] = None
    member_min_full_length: int = 6

    def __post_init__(self) -> None:
        if self.phonetic_algorithm not in _PHONETIC_ENCODERS:
            raise ValueError(
                f"phonetic_algorithm must be one of {tuple(_PHONETIC_ENCODERS)}, "
                f"got {self.phonetic_algorithm!r}."
            )
        if self.dob_errors not in {"coerce", "raise"}:
            raise ValueError(
                f"dob_errors must be 'coerce' or 'raise', got {self.dob_errors!r}."
            )
        if self.member_min_full_length < 1:
            raise ValueError("member_min_full_length must be at least 1.")


def _is_missing(value: Any) -> bool:
    """Return True if *value* represents a missing, null, or blank scalar."""
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        try:
            if math.isnan(float(value)):
                return True
        except (TypeError, ValueError, OverflowError):
            pass
    if type(value).__name__ in {"NAType", "NaTType"}:
        return True
    return False


def _coerce_record_mapping(record: Any, label: str) -> Mapping[str, Any]:
    """Validate and coerce a single record mapping or pandas Series."""
    if isinstance(record, Mapping):
        return record
    if hasattr(record, "to_dict") and not hasattr(record, "columns"):
        return dict(record.to_dict())
    raise TypeError(
        f"{label} must be a mapping or pandas Series, got {type(record).__name__}."
    )


def _coerce_records_index(
    records: Iterable[Mapping[str, Any]] | Any,
    id_column: str,
) -> dict[Any, Mapping[str, Any]]:
    """Index input records by *id_column* for fast candidate pair lookup."""
    if hasattr(records, "to_dict") and hasattr(records, "columns"):
        row_iter: Iterable[Any] = records.to_dict(orient="records")
    elif isinstance(records, (str, bytes, Mapping)):
        raise TypeError(
            "records must be an iterable of record mappings or a DataFrame, "
            f"got {type(records).__name__}."
        )
    else:
        row_iter = records

    index: dict[Any, Mapping[str, Any]] = {}
    for idx, item in enumerate(row_iter):
        rec = _coerce_record_mapping(item, f"records[{idx}]")
        if id_column not in rec:
            raise KeyError(
                f"Record at index {idx} is missing required identifier field {id_column!r}."
            )
        record_id = rec[id_column]
        if _is_missing(record_id):
            raise ValueError(
                f"Record at index {idx} has a missing or blank {id_column!r}."
            )
        try:
            is_dup = record_id in index
        except TypeError as exc:
            raise TypeError(
                f"{id_column!r} values must be hashable, got {type(record_id).__name__}."
            ) from exc
        if is_dup:
            raise ValueError(f"Duplicate {id_column!r} encountered: {record_id!r}.")
        index[record_id] = rec
    return index


def _strip_generational_suffixes(tokens: list[str]) -> list[str]:
    """Drop generational suffixes when other name tokens remain."""
    core = [t for t in tokens if t not in _GENERATIONAL_SUFFIXES]
    return core if core else tokens


def _surname_phonetic_code(
    ordered_name: Optional[str],
    encoder: Callable[[str], str],
) -> Optional[str]:
    """Return phonetic encoding of the surname token, or None if unavailable."""
    if not ordered_name:
        return None
    tokens = _strip_generational_suffixes(ordered_name.split())
    surname = tokens[-1]
    alpha = "".join(ch for ch in surname if ch.isalpha())
    if not alpha:
        return None
    code = encoder(alpha)
    return code if code else None


def _token_initial_compatible(tok_a: str, tok_b: str) -> bool:
    """Return True if two name tokens match or one is an initial of the other."""
    if tok_a == tok_b:
        return True
    if len(tok_a) == 1 and tok_b.startswith(tok_a):
        return True
    if len(tok_b) == 1 and tok_a.startswith(tok_b):
        return True
    return False


def _names_initial_compatible(ordered_1: str, ordered_2: str) -> bool:
    """Determine if two ordered normalised names are initial-compatible."""
    t1 = _strip_generational_suffixes(ordered_1.split())
    t2 = _strip_generational_suffixes(ordered_2.split())
    if not t1 or not t2:
        return False
    if len(t1) == 1 or len(t2) == 1:
        return _token_initial_compatible(t1[0], t2[0]) if len(t1) == len(t2) else False
    if not _token_initial_compatible(t1[0], t2[0]):
        return False
    if t1[-1] != t2[-1]:
        return False
    # When both names include middle tokens, verify middle initial compatibility too.
    m1 = t1[1:-1]
    m2 = t2[1:-1]
    if m1 and m2:
        if len(m1) != len(m2):
            return False
        return all(_token_initial_compatible(a, b) for a, b in zip(m1, m2))
    return True


def _compute_name_features(
    raw_1: Any,
    raw_2: Any,
    config: FeatureConfig,
) -> dict[str, NumericValue]:
    """Compute all name similarity and missingness features."""
    ordered_1 = normalize_name(raw_1, sort_tokens=False)
    ordered_2 = normalize_name(raw_2, sort_tokens=False)

    missing_1 = ordered_1 is None
    missing_2 = ordered_2 is None
    if missing_1 or missing_2:
        return {
            "name_jaro_winkler": 0.0,
            "name_edit_similarity": 0.0,
            "name_token_sort_similarity": 0.0,
            "name_phonetic_surname_match": 0,
            "name_first_last_swapped": 0,
            "name_initial_compatible": 0,
            "name_missing_either": 1,
            "name_missing_both": int(missing_1 and missing_2),
        }

    assert ordered_1 is not None and ordered_2 is not None
    jaro_winkler = float(rf_distance.JaroWinkler.normalized_similarity(ordered_1, ordered_2))
    edit_sim = float(rf_distance.Levenshtein.normalized_similarity(ordered_1, ordered_2))
    token_sort_sim = float(rf_fuzz.token_sort_ratio(ordered_1, ordered_2)) / 100.0

    encoder = _PHONETIC_ENCODERS[config.phonetic_algorithm]
    code_1 = _surname_phonetic_code(ordered_1, encoder)
    code_2 = _surname_phonetic_code(ordered_2, encoder)
    phonetic_match = int(code_1 is not None and code_1 == code_2)

    t1 = _strip_generational_suffixes(ordered_1.split())
    t2 = _strip_generational_suffixes(ordered_2.split())
    sorted_1 = sorted(ordered_1.split())
    sorted_2 = sorted(ordered_2.split())
    swapped = int(
        ordered_1 != ordered_2
        and (
            sorted_1 == sorted_2
            or (len(t1) >= 2 and len(t2) >= 2 and t1[0] == t2[-1] and t1[-1] == t2[0])
        )
    )

    initial_compat = int(_names_initial_compatible(ordered_1, ordered_2))

    return {
        "name_jaro_winkler": jaro_winkler,
        "name_edit_similarity": edit_sim,
        "name_token_sort_similarity": token_sort_sim,
        "name_phonetic_surname_match": phonetic_match,
        "name_first_last_swapped": swapped,
        "name_initial_compatible": initial_compat,
        "name_missing_either": 0,
        "name_missing_both": 0,
    }


def _compute_dob_features(
    raw_1: Any,
    raw_2: Any,
    config: FeatureConfig,
) -> dict[str, NumericValue]:
    """Compute date-of-birth comparison, ambiguity, and missingness features."""
    dob_1: Optional[NormalizedDOB] = normalize_dob(
        raw_1, formats=config.dob_formats, errors=config.dob_errors
    )
    dob_2: Optional[NormalizedDOB] = normalize_dob(
        raw_2, formats=config.dob_formats, errors=config.dob_errors
    )

    missing_1 = dob_1 is None
    missing_2 = dob_2 is None
    ambiguous_either = int(
        (dob_1 is not None and dob_1.is_ambiguous)
        or (dob_2 is not None and dob_2.is_ambiguous)
    )

    if missing_1 or missing_2:
        return {
            "dob_exact_match": 0,
            "dob_day_month_swapped_match": 0,
            "dob_one_day_diff": 0,
            "dob_ambiguous_either": ambiguous_either,
            "dob_missing_either": 1,
            "dob_missing_both": int(missing_1 and missing_2),
        }

    assert dob_1 is not None and dob_2 is not None
    exact_match = int(
        dob_1.canonical is not None
        and dob_2.canonical is not None
        and dob_1.canonical == dob_2.canonical
    )

    # Candidate overlap without an unambiguous exact match indicates either a
    # day/month transposition or an ambiguous-format interpretation match.
    candidate_overlap = bool(set(dob_1.candidates) & set(dob_2.candidates))
    swapped_match = int(not exact_match and candidate_overlap)

    dates_1 = (
        [date.fromisoformat(dob_1.canonical)]
        if dob_1.canonical is not None
        else [date.fromisoformat(c) for c in dob_1.candidates]
    )
    dates_2 = (
        [date.fromisoformat(dob_2.canonical)]
        if dob_2.canonical is not None
        else [date.fromisoformat(c) for c in dob_2.candidates]
    )
    one_day_diff = int(
        any(abs((d1 - d2).days) == 1 for d1 in dates_1 for d2 in dates_2)
    )

    return {
        "dob_exact_match": exact_match,
        "dob_day_month_swapped_match": swapped_match,
        "dob_one_day_diff": one_day_diff,
        "dob_ambiguous_either": ambiguous_either,
        "dob_missing_either": 0,
        "dob_missing_both": 0,
    }


def _compute_phone_features(raw_1: Any, raw_2: Any) -> dict[str, NumericValue]:
    """Compute phone exact match, trailing 7-digit match, and missingness features."""
    phone_1 = normalize_phone(raw_1)
    phone_2 = normalize_phone(raw_2)

    missing_1 = phone_1 is None
    missing_2 = phone_2 is None
    if missing_1 or missing_2:
        return {
            "phone_exact_match": 0,
            "phone_last_7_match": 0,
            "phone_missing_either": 1,
            "phone_missing_both": int(missing_1 and missing_2),
        }

    assert phone_1 is not None and phone_2 is not None
    exact_match = int(phone_1 == phone_2)
    last_7_match = int(
        len(phone_1) >= 7 and len(phone_2) >= 7 and phone_1[-7:] == phone_2[-7:]
    )

    return {
        "phone_exact_match": exact_match,
        "phone_last_7_match": last_7_match,
        "phone_missing_either": 0,
        "phone_missing_both": 0,
    }


def _compute_address_features(
    raw_1: Any,
    raw_2: Any,
    config: FeatureConfig,
) -> dict[str, NumericValue]:
    """Compute normalised address similarity, exact match, and missingness features."""
    addr_1 = normalize_address(raw_1, abbreviations=config.address_abbreviations)
    addr_2 = normalize_address(raw_2, abbreviations=config.address_abbreviations)

    missing_1 = addr_1 is None
    missing_2 = addr_2 is None
    if missing_1 or missing_2:
        return {
            "address_similarity": 0.0,
            "address_exact_match": 0,
            "address_missing_either": 1,
            "address_missing_both": int(missing_1 and missing_2),
        }

    assert addr_1 is not None and addr_2 is not None
    similarity = float(rf_fuzz.token_sort_ratio(addr_1, addr_2)) / 100.0
    exact_match = int(addr_1 == addr_2)

    return {
        "address_similarity": similarity,
        "address_exact_match": exact_match,
        "address_missing_either": 0,
        "address_missing_both": 0,
    }


def _compute_insurance_features(
    raw_1: Any,
    raw_2: Any,
    config: FeatureConfig,
) -> dict[str, NumericValue]:
    """Compute insurance member-number features without trusting masked matches as definitive."""
    mem_1: Optional[NormalizedMemberNumber] = normalize_member_number(
        raw_1, min_full_length=config.member_min_full_length
    )
    mem_2: Optional[NormalizedMemberNumber] = normalize_member_number(
        raw_2, min_full_length=config.member_min_full_length
    )

    missing_1 = mem_1 is None
    missing_2 = mem_2 is None
    partial_either = int(
        (mem_1 is not None and mem_1.is_partial)
        or (mem_2 is not None and mem_2.is_partial)
    )

    if missing_1 or missing_2:
        return {
            "insurance_visible_similarity": 0.0,
            "insurance_partial_either": partial_either,
            "insurance_exact_visible_match": 0,
            "insurance_full_exact_match": 0,
            "insurance_missing_either": 1,
            "insurance_missing_both": int(missing_1 and missing_2),
        }

    assert mem_1 is not None and mem_2 is not None
    visible_sim = float(
        rf_distance.Levenshtein.normalized_similarity(mem_1.value, mem_2.value)
    )
    exact_visible = int(mem_1.value == mem_2.value)
    # Identical masked/partial numbers must not be treated as definitive matches.
    full_exact = int(exact_visible and not mem_1.is_partial and not mem_2.is_partial)

    return {
        "insurance_visible_similarity": visible_sim,
        "insurance_partial_either": partial_either,
        "insurance_exact_visible_match": exact_visible,
        "insurance_full_exact_match": full_exact,
        "insurance_missing_either": 0,
        "insurance_missing_both": 0,
    }


def _normalize_gender(value: Any) -> Optional[str]:
    """Normalise gender strings to canonical tokens; treat unknown/blank as None."""
    if _is_missing(value):
        return None
    if not isinstance(value, str):
        raise TypeError(
            f"gender must be a string or missing value, got {type(value).__name__}."
        )
    token = value.strip().lower()
    if token in _GENDER_UNKNOWN_TOKENS:
        return None
    return _GENDER_ALIASES.get(token, token)


def _normalize_source_system(value: Any) -> Optional[str]:
    """Normalise source_system identifier strings while preserving missingness."""
    if _is_missing(value):
        return None
    if not isinstance(value, str):
        raise TypeError(
            f"source_system must be a string or missing value, got {type(value).__name__}."
        )
    return value.strip().lower()


def _compute_other_features(
    rec_1: Mapping[str, Any],
    rec_2: Mapping[str, Any],
    config: FeatureConfig,
) -> dict[str, NumericValue]:
    """Compute gender agreement/disagreement/missing and source-system features."""
    g1 = _normalize_gender(rec_1.get(config.gender_column))
    g2 = _normalize_gender(rec_2.get(config.gender_column))

    g_missing_1 = g1 is None
    g_missing_2 = g2 is None
    if g_missing_1 or g_missing_2:
        gender_agree = 0
        gender_disagree = 0
        gender_missing_either = 1
        gender_missing_both = int(g_missing_1 and g_missing_2)
    else:
        gender_agree = int(g1 == g2)
        gender_disagree = int(g1 != g2)
        gender_missing_either = 0
        gender_missing_both = 0

    src_1 = _normalize_source_system(rec_1.get(config.source_system_column))
    src_2 = _normalize_source_system(rec_2.get(config.source_system_column))
    src_missing_either = int(src_1 is None or src_2 is None)
    same_source = int(src_1 is not None and src_1 == src_2)

    return {
        "gender_agree": gender_agree,
        "gender_disagree": gender_disagree,
        "gender_missing_either": gender_missing_either,
        "gender_missing_both": gender_missing_both,
        "same_source_system": same_source,
        "source_system_missing_either": src_missing_either,
    }


def extract_pair_features(
    record_1: Mapping[str, Any] | Any,
    record_2: Mapping[str, Any] | Any,
    *,
    config: Optional[FeatureConfig] = None,
) -> dict[str, NumericValue]:
    """Compute numeric similarity features for a pair of patient records.

    Args:
        record_1: First patient record (mapping or ``pandas.Series``).
        record_2: Second patient record (mapping or ``pandas.Series``).
        config: Optional :class:`FeatureConfig` overriding column names or
            normalisation behaviour.

    Returns:
        Dictionary mapping every feature name in :data:`FEATURE_NAMES` to a
        finite ``int`` or ``float`` suitable for ML feature vectors.

    Raises:
        TypeError: If either record is not a mapping/Series or contains an
            unsupported non-string field type.
        ValueError: If ``config.dob_errors == "raise"`` and a date string is
            unparseable.
    """
    cfg = config or FeatureConfig()
    rec_1 = _coerce_record_mapping(record_1, "record_1")
    rec_2 = _coerce_record_mapping(record_2, "record_2")

    features: dict[str, NumericValue] = {}
    features.update(
        _compute_name_features(
            rec_1.get(cfg.name_column), rec_2.get(cfg.name_column), cfg
        )
    )
    features.update(
        _compute_dob_features(
            rec_1.get(cfg.dob_column), rec_2.get(cfg.dob_column), cfg
        )
    )
    features.update(
        _compute_phone_features(
            rec_1.get(cfg.phone_column), rec_2.get(cfg.phone_column)
        )
    )
    features.update(
        _compute_address_features(
            rec_1.get(cfg.address_column), rec_2.get(cfg.address_column), cfg
        )
    )
    features.update(
        _compute_insurance_features(
            rec_1.get(cfg.insurance_column), rec_2.get(cfg.insurance_column), cfg
        )
    )
    features.update(_compute_other_features(rec_1, rec_2, cfg))
    return features


def extract_candidate_pair_features(
    records: Iterable[Mapping[str, Any]] | Any,
    candidate_pairs: Union[BlockingResult, Iterable[CandidatePair]],
    *,
    config: Optional[FeatureConfig] = None,
    include_ids: bool = True,
) -> list[dict[str, Any]]:
    """Extract feature dictionaries for all candidate pairs from :mod:`blocking`.

    Args:
        records: Iterable of record mappings or ``pandas.DataFrame`` indexed by
            ``config.id_column``.
        candidate_pairs: Either a :class:`blocking.BlockingResult` or an
            iterable of :class:`blocking.CandidatePair` instances.
        config: Optional :class:`FeatureConfig`.
        include_ids: Whether to include ``"record_id_1"`` and ``"record_id_2"``
            metadata keys alongside the numeric feature keys in each returned
            dictionary. Set to ``False`` for purely numeric feature rows.

    Returns:
        List of feature dictionaries aligned with the order of *candidate_pairs*.

    Raises:
        KeyError: If any record lacks ``config.id_column`` or a candidate pair
            references an unknown ``source_record_id``.
        ValueError: If any record has a missing/duplicate ``source_record_id``.
        TypeError: If inputs have invalid types.
    """
    cfg = config or FeatureConfig()
    record_index = _coerce_records_index(records, cfg.id_column)

    pairs_iter: Iterable[CandidatePair] = (
        candidate_pairs.pairs
        if isinstance(candidate_pairs, BlockingResult)
        else candidate_pairs
    )

    rows: list[dict[str, Any]] = []
    for idx, pair in enumerate(pairs_iter):
        if not isinstance(pair, CandidatePair):
            raise TypeError(
                f"Each candidate pair must be a CandidatePair, got {type(pair).__name__} at index {idx}."
            )
        if pair.record_id_1 not in record_index:
            raise KeyError(
                f"CandidatePair at index {idx} references unknown record_id_1: {pair.record_id_1!r}."
            )
        if pair.record_id_2 not in record_index:
            raise KeyError(
                f"CandidatePair at index {idx} references unknown record_id_2: {pair.record_id_2!r}."
            )

        feat = extract_pair_features(
            record_index[pair.record_id_1],
            record_index[pair.record_id_2],
            config=cfg,
        )
        if include_ids:
            row: dict[str, Any] = {
                "record_id_1": pair.record_id_1,
                "record_id_2": pair.record_id_2,
            }
            row.update(feat)
            rows.append(row)
        else:
            rows.append(feat)
    return rows
