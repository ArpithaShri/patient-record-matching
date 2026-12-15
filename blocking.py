"""Module 2: Candidate Blocking for Patient Record Matching.

Generates candidate record pairs across multiple independent blocking passes
to avoid exhaustive all-pairs comparisons while preserving high recall and
strategy-level explainability.

Expected sample schema columns (configurable via :class:`BlockingConfig`):
``source_record_id``, ``patient_name``, ``date_of_birth``, ``gender``,
``phone_number``, ``address``, ``insurance_member_number``, ``source_system``,
``record_date``.

Blocking strategies implemented:
1. ``phonetic_surname_birth_year`` — Phonetic surname code + 4-digit birth year.
2. ``dob_first_initial`` — Normalised DOB (including day/month swaps) + first initial.
3. ``phone_last_7`` — Last 7 digits of normalised phone number.
4. ``name_trigram`` — Inverted-index character trigram similarity on normalised names.
5. ``sorted_name_tokens`` — Exact match on title-stripped, token-sorted normalised name.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import numbers
from typing import Any, Callable, Iterable, Literal, Mapping, Optional, Sequence

import jellyfish

from normalise import NormalizedDOB, normalize_dob, normalize_name, normalize_phone

__all__ = [
    "ALL_STRATEGIES",
    "BlockingConfig",
    "BlockingResult",
    "CandidatePair",
    "STRATEGY_DOB_FIRST_INITIAL",
    "STRATEGY_NAME_TRIGRAM",
    "STRATEGY_PHONE_LAST_7",
    "STRATEGY_PHONETIC_SURNAME_BIRTH_YEAR",
    "STRATEGY_SORTED_NAME_TOKENS",
    "extract_name_trigrams",
    "generate_candidate_pairs",
    "keys_dob_first_initial",
    "keys_phone_last_7",
    "keys_phonetic_surname_birth_year",
    "keys_sorted_name_tokens",
]

STRATEGY_PHONETIC_SURNAME_BIRTH_YEAR = "phonetic_surname_birth_year"
STRATEGY_DOB_FIRST_INITIAL = "dob_first_initial"
STRATEGY_PHONE_LAST_7 = "phone_last_7"
STRATEGY_NAME_TRIGRAM = "name_trigram"
STRATEGY_SORTED_NAME_TOKENS = "sorted_name_tokens"

ALL_STRATEGIES: tuple[str, ...] = (
    STRATEGY_PHONETIC_SURNAME_BIRTH_YEAR,
    STRATEGY_DOB_FIRST_INITIAL,
    STRATEGY_PHONE_LAST_7,
    STRATEGY_NAME_TRIGRAM,
    STRATEGY_SORTED_NAME_TOKENS,
)

_GENERATIONAL_SUFFIXES: frozenset[str] = frozenset({"jr", "sr", "ii", "iii", "iv", "v"})

_PHONETIC_ENCODERS: dict[str, Callable[[str], str]] = {
    "metaphone": jellyfish.metaphone,
    "soundex": jellyfish.soundex,
    "nysiis": jellyfish.nysiis,
}

DEFAULT_MAX_TRIGRAM_DF: int = 500


@dataclass(frozen=True)
class BlockingConfig:
    """Configuration for multi-pass patient record candidate blocking.

    Attributes:
        strategies: Ordered tuple of blocking strategy names to execute.
        id_column: Field name containing the unique source record identifier.
        name_column: Field name containing the patient name.
        dob_column: Field name containing the date of birth.
        phone_column: Field name containing the phone number.
        phonetic_algorithm: Phonetic encoder for surname blocking
            (``"metaphone"``, ``"soundex"``, or ``"nysiis"``).
        dob_formats: Optional ``strptime`` format sequence passed to
            :func:`normalise.normalize_dob`.
        dob_errors: Error handling passed to :func:`normalise.normalize_dob`
            (defaults to ``"coerce"`` so malformed dates skip blocking without
            aborting batch processing).
        include_swapped_dob: Whether ``dob_first_initial`` emits keys for all
            plausible/day-month-swapped DOB candidates when available.
        trigram_size: Character n-gram size for ``name_trigram`` (default ``3``).
        trigram_threshold: Minimum Jaccard similarity in ``(0, 1]`` required
            to emit a candidate pair from ``name_trigram``.
        max_block_size: Optional upper limit on bucket size; buckets exceeding
            this size are skipped to prevent degenerate quadratic blowup.
        max_trigram_df: Optional upper limit on inverted-index document
            frequency for ``name_trigram`` stop-trigram pruning. When set,
            overrides ``max_block_size`` for ``name_trigram`` only, leaving
            hash-bucket strategies unaffected.
    """

    strategies: tuple[str, ...] = ALL_STRATEGIES
    id_column: str = "source_record_id"
    name_column: str = "patient_name"
    dob_column: str = "date_of_birth"
    phone_column: str = "phone_number"
    phonetic_algorithm: Literal["metaphone", "soundex", "nysiis"] = "metaphone"
    dob_formats: Optional[Sequence[str]] = None
    dob_errors: Literal["coerce", "raise"] = "coerce"
    include_swapped_dob: bool = True
    trigram_size: int = 3
    trigram_threshold: float = 0.45
    max_block_size: Optional[int] = None
    max_trigram_df: Optional[int] = DEFAULT_MAX_TRIGRAM_DF

    def __post_init__(self) -> None:
        if not self.strategies:
            raise ValueError("strategies must contain at least one blocking strategy.")
        unknown = [s for s in self.strategies if s not in ALL_STRATEGIES]
        if unknown:
            raise ValueError(
                f"Unknown blocking strategies: {unknown!r}. "
                f"Expected subset of {ALL_STRATEGIES!r}."
            )
        if len(set(self.strategies)) != len(self.strategies):
            raise ValueError("strategies must not contain duplicate strategy names.")
        if self.phonetic_algorithm not in _PHONETIC_ENCODERS:
            raise ValueError(
                f"phonetic_algorithm must be one of {tuple(_PHONETIC_ENCODERS)}, "
                f"got {self.phonetic_algorithm!r}."
            )
        if self.dob_errors not in {"coerce", "raise"}:
            raise ValueError(
                f"dob_errors must be 'coerce' or 'raise', got {self.dob_errors!r}."
            )
        if self.trigram_size < 1:
            raise ValueError("trigram_size must be at least 1.")
        if not (0.0 < self.trigram_threshold <= 1.0):
            raise ValueError("trigram_threshold must be in (0.0, 1.0].")
        if self.max_block_size is not None and self.max_block_size < 2:
            raise ValueError("max_block_size must be at least 2 when provided.")
        if self.max_trigram_df is not None and self.max_trigram_df < 2:
            raise ValueError("max_trigram_df must be at least 2 when provided.")


@dataclass(frozen=True)
class CandidatePair:
    """A deduplicated candidate pair with blocking provenance.

    Attributes:
        record_id_1: Preserved ``source_record_id`` of the first record.
        record_id_2: Preserved ``source_record_id`` of the second record.
        strategies: Ordered tuple of blocking strategies that retrieved this pair.
        blocking_keys: Tuple of ``(strategy_name, key_or_score)`` descriptors
            explaining why the pair was generated.
    """

    record_id_1: Any
    record_id_2: Any
    strategies: tuple[str, ...]
    blocking_keys: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a serialisable dictionary representation of the candidate pair."""
        return {
            "record_id_1": self.record_id_1,
            "record_id_2": self.record_id_2,
            "strategies": list(self.strategies),
            "blocking_keys": [list(item) for item in self.blocking_keys],
        }


@dataclass(frozen=True)
class BlockingResult:
    """Aggregated candidate pairs and blocking reduction metrics.

    Attributes:
        pairs: Deduplicated tuple of :class:`CandidatePair` instances.
        total_records: Number of input records processed.
        all_pairs_count: Exhaustive pair count ``N * (N - 1) // 2``.
        unique_pairs_count: Number of unique candidate pairs produced.
        strategy_pair_counts: Mapping from strategy name to the count of unique
            pairs generated within that strategy pass.
        reduction_ratio: Fraction of all-pairs comparisons eliminated
            (``1 - unique_pairs_count / all_pairs_count``), or ``0.0`` when
            ``all_pairs_count == 0``.
    """

    pairs: tuple[CandidatePair, ...]
    total_records: int
    all_pairs_count: int
    unique_pairs_count: int
    strategy_pair_counts: dict[str, int]
    reduction_ratio: float

    def summary(self) -> str:
        """Return a human-readable summary of blocking counts and reduction."""
        lines = [
            f"Total records: {self.total_records}",
            f"All-pairs baseline: {self.all_pairs_count:,}",
            f"Unique candidate pairs: {self.unique_pairs_count:,}",
            f"Reduction ratio: {self.reduction_ratio:.4%}",
            "Per-strategy candidate pair counts:",
        ]
        for strategy, count in self.strategy_pair_counts.items():
            lines.append(f"  - {strategy}: {count:,}")
        return "\n".join(lines)


@dataclass(frozen=True)
class _PreparedRecord:
    """Internal normalised projection of one input record."""

    record_id: Any
    ordered_name: Optional[str]
    sorted_name: Optional[str]
    dob: Optional[NormalizedDOB]
    phone_digits: Optional[str]


def _is_missing_id(value: Any) -> bool:
    """Return True if a source_record_id value is missing or blank."""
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


def _coerce_records(
    records: Iterable[Mapping[str, Any]] | Any,
) -> list[Mapping[str, Any]]:
    """Convert an iterable of mappings or a pandas DataFrame into a list of mappings."""
    if hasattr(records, "to_dict") and hasattr(records, "columns"):
        # Avoid iterating over DataFrame column names; extract row dicts cleanly.
        return list(records.to_dict(orient="records"))
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError(
            "records must be an iterable of record mappings or a DataFrame, "
            f"got {type(records).__name__}."
        )
    result: list[Mapping[str, Any]] = []
    for idx, item in enumerate(records):
        if not isinstance(item, Mapping):
            raise TypeError(
                f"Each record must be a mapping, got {type(item).__name__} at index {idx}."
            )
        result.append(item)
    return result


def _prepare_records(
    records: list[Mapping[str, Any]],
    config: BlockingConfig,
) -> list[_PreparedRecord]:
    """Validate IDs and normalise blocking fields once per record."""
    prepared: list[_PreparedRecord] = []
    seen_ids: set[Any] = set()

    for idx, rec in enumerate(records):
        if config.id_column not in rec:
            raise KeyError(
                f"Record at index {idx} is missing required identifier field {config.id_column!r}."
            )
        record_id = rec[config.id_column]
        if _is_missing_id(record_id):
            raise ValueError(
                f"Record at index {idx} has a missing or blank {config.id_column!r}."
            )
        try:
            is_dup = record_id in seen_ids
        except TypeError as exc:
            raise TypeError(
                f"{config.id_column!r} values must be hashable, got {type(record_id).__name__}."
            ) from exc
        if is_dup:
            raise ValueError(f"Duplicate {config.id_column!r} encountered: {record_id!r}.")
        seen_ids.add(record_id)

        raw_name = rec.get(config.name_column)
        raw_dob = rec.get(config.dob_column)
        raw_phone = rec.get(config.phone_column)

        ordered_name = normalize_name(raw_name, sort_tokens=False)
        sorted_name = (
            " ".join(sorted(ordered_name.split())) if ordered_name is not None else None
        )
        dob_norm = normalize_dob(
            raw_dob, formats=config.dob_formats, errors=config.dob_errors
        )
        phone_digits = normalize_phone(raw_phone, min_length=7)

        prepared.append(
            _PreparedRecord(
                record_id=record_id,
                ordered_name=ordered_name,
                sorted_name=sorted_name,
                dob=dob_norm,
                phone_digits=phone_digits,
            )
        )
    return prepared


def _extract_surname(ordered_name: Optional[str]) -> Optional[str]:
    """Extract the likely surname token from an ordered, title-free name."""
    if not ordered_name:
        return None
    tokens = ordered_name.split()
    non_suffix = [t for t in tokens if t not in _GENERATIONAL_SUFFIXES]
    active = non_suffix if non_suffix else tokens
    return active[-1] if active else None


def _extract_first_initial(ordered_name: Optional[str]) -> Optional[str]:
    """Extract the leading alphanumeric character from an ordered, title-free name."""
    if not ordered_name:
        return None
    first_token = ordered_name.split()[0]
    for ch in first_token:
        if ch.isalnum():
            return ch
    return None


def _dob_candidates(dob: Optional[NormalizedDOB], include_swapped: bool) -> tuple[str, ...]:
    """Select ISO date strings to use as blocking components."""
    if dob is None:
        return ()
    if include_swapped:
        return dob.candidates
    if dob.canonical is not None:
        return (dob.canonical,)
    return dob.candidates


def _keys_phonetic_surname_birth_year_from_prepared(
    rec: _PreparedRecord,
    config: BlockingConfig,
) -> tuple[str, ...]:
    surname = _extract_surname(rec.ordered_name)
    if not surname or rec.dob is None:
        return ()
    # Phonetic algorithms expect alphabetic input; skip numeric-only placeholders.
    alpha_surname = "".join(ch for ch in surname if ch.isalpha())
    if not alpha_surname:
        return ()
    encoder = _PHONETIC_ENCODERS[config.phonetic_algorithm]
    phonetic_code = encoder(alpha_surname)
    if not phonetic_code:
        return ()
    years = sorted({cand[:4] for cand in rec.dob.candidates if len(cand) >= 4})
    return tuple(f"{phonetic_code}|{year}" for year in years)


def _keys_dob_first_initial_from_prepared(
    rec: _PreparedRecord,
    config: BlockingConfig,
) -> tuple[str, ...]:
    initial = _extract_first_initial(rec.ordered_name)
    if not initial or rec.dob is None:
        return ()
    dates = _dob_candidates(rec.dob, config.include_swapped_dob)
    return tuple(f"{d}|{initial}" for d in dates)


def _keys_phone_last_7_from_prepared(rec: _PreparedRecord) -> tuple[str, ...]:
    if not rec.phone_digits or len(rec.phone_digits) < 7:
        return ()
    return (rec.phone_digits[-7:],)


def _keys_sorted_name_tokens_from_prepared(rec: _PreparedRecord) -> tuple[str, ...]:
    if not rec.sorted_name:
        return ()
    return (rec.sorted_name,)


def keys_phonetic_surname_birth_year(
    record: Mapping[str, Any],
    *,
    config: Optional[BlockingConfig] = None,
) -> tuple[str, ...]:
    """Compute Strategy 1 blocking keys: phonetic surname + 4-digit birth year."""
    cfg = config or BlockingConfig()
    ordered_name = normalize_name(record.get(cfg.name_column), sort_tokens=False)
    dob = normalize_dob(
        record.get(cfg.dob_column), formats=cfg.dob_formats, errors=cfg.dob_errors
    )
    proj = _PreparedRecord(
        record_id=record.get(cfg.id_column),
        ordered_name=ordered_name,
        sorted_name=None,
        dob=dob,
        phone_digits=None,
    )
    return _keys_phonetic_surname_birth_year_from_prepared(proj, cfg)


def keys_dob_first_initial(
    record: Mapping[str, Any],
    *,
    config: Optional[BlockingConfig] = None,
) -> tuple[str, ...]:
    """Compute Strategy 2 blocking keys: DOB + first initial."""
    cfg = config or BlockingConfig()
    ordered_name = normalize_name(record.get(cfg.name_column), sort_tokens=False)
    dob = normalize_dob(
        record.get(cfg.dob_column), formats=cfg.dob_formats, errors=cfg.dob_errors
    )
    proj = _PreparedRecord(
        record_id=record.get(cfg.id_column),
        ordered_name=ordered_name,
        sorted_name=None,
        dob=dob,
        phone_digits=None,
    )
    return _keys_dob_first_initial_from_prepared(proj, cfg)


def keys_phone_last_7(
    record: Mapping[str, Any],
    *,
    config: Optional[BlockingConfig] = None,
) -> tuple[str, ...]:
    """Compute Strategy 3 blocking keys: last 7 digits of phone number."""
    cfg = config or BlockingConfig()
    phone_digits = normalize_phone(record.get(cfg.phone_column), min_length=7)
    proj = _PreparedRecord(
        record_id=record.get(cfg.id_column),
        ordered_name=None,
        sorted_name=None,
        dob=None,
        phone_digits=phone_digits,
    )
    return _keys_phone_last_7_from_prepared(proj)


def keys_sorted_name_tokens(
    record: Mapping[str, Any],
    *,
    config: Optional[BlockingConfig] = None,
) -> tuple[str, ...]:
    """Compute Strategy 5 blocking keys: sorted normalised name tokens."""
    cfg = config or BlockingConfig()
    sorted_name = normalize_name(record.get(cfg.name_column), sort_tokens=True)
    proj = _PreparedRecord(
        record_id=record.get(cfg.id_column),
        ordered_name=None,
        sorted_name=sorted_name,
        dob=None,
        phone_digits=None,
    )
    return _keys_sorted_name_tokens_from_prepared(proj)


def extract_name_trigrams(
    name: Optional[str],
    *,
    n: int = 3,
    already_normalised: bool = False,
) -> frozenset[str]:
    """Extract unique character n-grams per token from a patient name.

    Tokens of length ``>= 2`` are space-padded (``f" {token} "``) when
    ``n == 3`` so short names (e.g., two-letter surnames) still yield trigrams
    while single-letter initials are skipped to avoid noisy collisions.

    Args:
        name: Raw or normalised name string.
        n: N-gram size (defaults to ``3``).
        already_normalised: Set to ``True`` if *name* has already passed through
            :func:`normalise.normalize_name`.

    Returns:
        Frozenset of character n-grams, or an empty frozenset if *name* is
        missing or has no eligible tokens.

    Raises:
        ValueError: If ``n < 1``.
    """
    if n < 1:
        raise ValueError("n must be at least 1.")
    norm = name if already_normalised else normalize_name(name, sort_tokens=True)
    if not norm:
        return frozenset()

    grams: set[str] = set()
    for token in norm.split():
        if len(token) < 2:
            continue
        padded = f" {token} " if n >= 3 else token
        if len(padded) < n:
            grams.add(padded)
            continue
        for idx in range(len(padded) - n + 1):
            grams.add(padded[idx : idx + n])
    return frozenset(grams)


def _canonical_pair_indices(
    idx_a: int,
    idx_b: int,
    id_a: Any,
    id_b: Any,
) -> tuple[int, int]:
    """Order two record indices deterministically by source_record_id."""
    try:
        if id_b < id_a:
            return idx_b, idx_a
        return idx_a, idx_b
    except TypeError:
        return (idx_a, idx_b) if idx_a < idx_b else (idx_b, idx_a)


def _emit_bucket_pairs(
    buckets: Mapping[str, list[int]],
    prepared: list[_PreparedRecord],
    max_block_size: Optional[int],
) -> dict[tuple[int, int], str]:
    """Emit deduplicated ``(i, j) -> first_matching_key`` pairs from hash buckets."""
    pairs: dict[tuple[int, int], str] = {}
    for key, indices in buckets.items():
        if len(indices) < 2:
            continue
        if max_block_size is not None and len(indices) > max_block_size:
            continue
        for pos_a in range(len(indices) - 1):
            idx_a = indices[pos_a]
            id_a = prepared[idx_a].record_id
            for pos_b in range(pos_a + 1, len(indices)):
                idx_b = indices[pos_b]
                id_b = prepared[idx_b].record_id
                pair = _canonical_pair_indices(idx_a, idx_b, id_a, id_b)
                if pair not in pairs:
                    pairs[pair] = key
    return pairs


def _run_bucket_strategy(
    prepared: list[_PreparedRecord],
    key_fn: Callable[[_PreparedRecord], tuple[str, ...]],
    max_block_size: Optional[int],
) -> dict[tuple[int, int], str]:
    """Index records into hash buckets using *key_fn* and emit candidate pairs."""
    buckets: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(prepared):
        for key in dict.fromkeys(key_fn(rec)):
            buckets[key].append(idx)
    return _emit_bucket_pairs(buckets, prepared, max_block_size)


def _run_trigram_strategy(
    prepared: list[_PreparedRecord],
    config: BlockingConfig,
) -> dict[tuple[int, int], str]:
    """Retrieve candidate pairs using exact AllPairs prefix filtering + Jaccard filter.

    Orders records by ascending trigram-set size and probes only the rarest
    ``la - ceil((2 * T / (1 + T)) * la) + 1`` trigrams for each record. When
    ``max_trigram_df`` and ``max_block_size`` are ``None``, this returns the
    exact same candidate set as scanning every inverted-index bucket while
    avoiding quadratic work on ultra-frequent trigrams.
    """
    trigrams_raw = [
        extract_name_trigrams(
            rec.sorted_name, n=config.trigram_size, already_normalised=True
        )
        for rec in prepared
    ]
    order = sorted(range(len(prepared)), key=lambda idx: len(trigrams_raw[idx]))
    grams_sorted = [trigrams_raw[idx] for idx in order]
    lengths = [len(g) for g in grams_sorted]

    df: Counter[str] = Counter()
    inverted_index: dict[str, list[int]] = defaultdict(list)
    for pos, grams in enumerate(grams_sorted):
        for gram in grams:
            df[gram] += 1
            inverted_index[gram].append(pos)

    thr = config.trigram_threshold
    min_ov_factor = 2.0 * thr / (1.0 + thr)
    trigram_cap = (
        config.max_trigram_df
        if config.max_trigram_df is not None
        else config.max_block_size
    )

    pairs: dict[tuple[int, int], str] = {}
    for pos_a, (grams_a, len_a) in enumerate(zip(grams_sorted, lengths)):
        if len_a == 0:
            continue
        min_ov = math.ceil(min_ov_factor * len_a)
        pref_len = len_a - min_ov + 1
        max_len_b = math.floor(len_a / thr)
        sorted_ga = sorted(grams_a, key=lambda gram: df[gram])

        candidates_pos: set[int] = set()
        for gram in sorted_ga[:pref_len]:
            bucket = inverted_index[gram]
            bucket_len = len(bucket)
            if bucket_len < 2:
                continue
            if trigram_cap is not None and bucket_len > trigram_cap:
                continue
            start = bisect_right(bucket, pos_a)
            for bi in range(start, bucket_len):
                pos_b = bucket[bi]
                if lengths[pos_b] > max_len_b:
                    break
                candidates_pos.add(pos_b)

        if not candidates_pos:
            continue

        orig_idx_a = order[pos_a]
        id_a = prepared[orig_idx_a].record_id
        for pos_b in candidates_pos:
            grams_b = grams_sorted[pos_b]
            len_b = lengths[pos_b]
            shared = len(grams_a & grams_b)
            if shared < min_ov:
                continue
            union = len_a + len_b - shared
            jaccard = shared / union if union > 0 else 0.0
            if jaccard >= thr:
                orig_idx_b = order[pos_b]
                pair = _canonical_pair_indices(
                    orig_idx_a, orig_idx_b, id_a, prepared[orig_idx_b].record_id
                )
                pairs[pair] = f"jaccard={jaccard:.3f}"

    return pairs


def generate_candidate_pairs(
    records: Iterable[Mapping[str, Any]] | Any,
    *,
    config: Optional[BlockingConfig] = None,
) -> BlockingResult:
    """Generate deduplicated candidate record pairs across configured blocking strategies.

    Args:
        records: An iterable of record mappings (e.g. list of dicts) or a
            ``pandas.DataFrame`` conforming to the configured schema.
        config: Optional :class:`BlockingConfig`. Uses default 5-strategy
            blocking configuration when omitted.

    Returns:
        :class:`BlockingResult` containing deduplicated :class:`CandidatePair`
        objects (each retaining all generating strategies and explanatory keys),
        per-strategy candidate pair counts, and reduction statistics vs
        all-pairs matching.

    Raises:
        TypeError: If *records* is not a valid collection/DataFrame or contains
            non-mapping elements or invalid field value types.
        KeyError: If any record lacks ``config.id_column``.
        ValueError: If any record has a missing/duplicate ``source_record_id``.
    """
    cfg = config or BlockingConfig()
    record_list = _coerce_records(records)
    prepared = _prepare_records(record_list, cfg)

    total_records = len(prepared)
    all_pairs_count = total_records * (total_records - 1) // 2

    strategy_dispatch: dict[str, Callable[[], dict[tuple[int, int], str]]] = {
        STRATEGY_PHONETIC_SURNAME_BIRTH_YEAR: lambda: _run_bucket_strategy(
            prepared,
            lambda rec: _keys_phonetic_surname_birth_year_from_prepared(rec, cfg),
            cfg.max_block_size,
        ),
        STRATEGY_DOB_FIRST_INITIAL: lambda: _run_bucket_strategy(
            prepared,
            lambda rec: _keys_dob_first_initial_from_prepared(rec, cfg),
            cfg.max_block_size,
        ),
        STRATEGY_PHONE_LAST_7: lambda: _run_bucket_strategy(
            prepared,
            _keys_phone_last_7_from_prepared,
            cfg.max_block_size,
        ),
        STRATEGY_NAME_TRIGRAM: lambda: _run_trigram_strategy(prepared, cfg),
        STRATEGY_SORTED_NAME_TOKENS: lambda: _run_bucket_strategy(
            prepared,
            _keys_sorted_name_tokens_from_prepared,
            cfg.max_block_size,
        ),
    }

    pair_strategies: dict[tuple[int, int], list[str]] = defaultdict(list)
    pair_keys: dict[tuple[int, int], list[tuple[str, str]]] = defaultdict(list)
    strategy_pair_counts: dict[str, int] = {}

    for strategy in cfg.strategies:
        matched = strategy_dispatch[strategy]()
        strategy_pair_counts[strategy] = len(matched)
        for pair_idx, key_desc in matched.items():
            pair_strategies[pair_idx].append(strategy)
            pair_keys[pair_idx].append((strategy, key_desc))

    sorted_pair_indices = sorted(
        pair_strategies.keys(),
        key=lambda ij: (str(prepared[ij[0]].record_id), str(prepared[ij[1]].record_id)),
    )

    candidate_pairs = tuple(
        CandidatePair(
            record_id_1=prepared[ij[0]].record_id,
            record_id_2=prepared[ij[1]].record_id,
            strategies=tuple(pair_strategies[ij]),
            blocking_keys=tuple(pair_keys[ij]),
        )
        for ij in sorted_pair_indices
    )

    unique_pairs_count = len(candidate_pairs)
    reduction_ratio = (
        1.0 - (unique_pairs_count / all_pairs_count) if all_pairs_count > 0 else 0.0
    )

    return BlockingResult(
        pairs=candidate_pairs,
        total_records=total_records,
        all_pairs_count=all_pairs_count,
        unique_pairs_count=unique_pairs_count,
        strategy_pair_counts=strategy_pair_counts,
        reduction_ratio=reduction_ratio,
    )


def _main(argv: Optional[Sequence[str]] = None) -> int:
    """Run candidate blocking from the command line on a CSV dataset."""
    parser = argparse.ArgumentParser(
        description="Run multi-pass candidate blocking on a patient records CSV."
    )
    parser.add_argument("csv_path", help="Path to CSV file matching the patient schema.")
    parser.add_argument(
        "--trigram-threshold",
        type=float,
        default=0.45,
        help="Minimum trigram Jaccard similarity for name_trigram blocking.",
    )
    parser.add_argument(
        "--max-block-size",
        type=int,
        default=None,
        help="Optional maximum bucket size to guard against degenerate blocks.",
    )
    args = parser.parse_args(argv)

    import pandas as pd

    df = pd.read_csv(args.csv_path, dtype=str, keep_default_na=True)
    cfg = BlockingConfig(
        trigram_threshold=args.trigram_threshold,
        max_block_size=args.max_block_size,
    )
    result = generate_candidate_pairs(df, config=cfg)
    print(result.summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
