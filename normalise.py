"""Module 1: Patient Record Normalisation.

Provides independent, reusable normalisation functions for patient demographic
and identifier fields in the Track E Patient Record Matching project:

- :func:`normalize_name`
- :func:`normalize_dob`
- :func:`normalize_phone`
- :func:`normalize_address`
- :func:`normalize_member_number`
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
import math
import numbers
import re
from typing import Any, Iterable, Literal, Mapping, Optional, Sequence
import unicodedata

__all__ = [
    "DEFAULT_ADDRESS_ABBREVIATIONS",
    "DEFAULT_DOB_FORMATS",
    "DEFAULT_NAME_TITLES",
    "NormalizedDOB",
    "NormalizedMemberNumber",
    "normalize_address",
    "normalize_dob",
    "normalize_member_number",
    "normalize_name",
    "normalize_phone",
]

DEFAULT_NAME_TITLES: frozenset[str] = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "miss",
        "mx",
        "dr",
        "doctor",
        "prof",
        "professor",
        "rev",
        "reverend",
        "sir",
        "madam",
        "madame",
        "lady",
        "lord",
    }
)

DEFAULT_DOB_FORMATS: tuple[str, ...] = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%d/%m/%Y",
    "%m/%d/%Y",
    "%d-%m-%Y",
    "%m-%d-%Y",
    "%d.%m.%Y",
    "%m.%d.%Y",
    "%Y%m%d",
    "%d-%b-%Y",
    "%d-%B-%Y",
    "%d %b %Y",
    "%d %B %Y",
    "%b %d %Y",
    "%B %d %Y",
    "%b %d, %Y",
    "%B %d, %Y",
)

DEFAULT_ADDRESS_ABBREVIATIONS: dict[str, str] = {
    # Street suffixes
    "aly": "alley",
    "av": "avenue",
    "ave": "avenue",
    "blvd": "boulevard",
    "cir": "circle",
    "ct": "court",
    "ctr": "center",
    "cyn": "canyon",
    "crk": "creek",
    "dr": "drive",
    "drv": "drive",
    "expy": "expressway",
    "expwy": "expressway",
    "fwy": "freeway",
    "gdns": "gardens",
    "hts": "heights",
    "hwy": "highway",
    "jct": "junction",
    "lk": "lake",
    "ln": "lane",
    "mdw": "meadow",
    "mdws": "meadows",
    "mt": "mount",
    "ft": "fort",
    "pk": "park",
    "pkwy": "parkway",
    "pky": "parkway",
    "pl": "place",
    "plz": "plaza",
    "pt": "point",
    "rd": "road",
    "rdg": "ridge",
    "spg": "spring",
    "spgs": "springs",
    "sq": "square",
    "st": "street",
    "str": "street",
    "ter": "terrace",
    "terr": "terrace",
    "tpke": "turnpike",
    "trl": "trail",
    "vlg": "village",
    "vly": "valley",
    "vw": "view",
    "xing": "crossing",
    # Secondary unit and building designators
    "apt": "apartment",
    "bldg": "building",
    "dept": "department",
    "fl": "floor",
    "flr": "floor",
    "ofc": "office",
    "po": "post office",
    "rm": "room",
    "ste": "suite",
    # Directionals
    "n": "north",
    "s": "south",
    "e": "east",
    "w": "west",
    "ne": "northeast",
    "nw": "northwest",
    "se": "southeast",
    "sw": "southwest",
}

_PHONE_EXTENSION_RE = re.compile(
    r"(?i)(?:ext\.?|extension|x)\s*#?\s*\d+\s*$"
)
_MASK_CHAR_RE = re.compile(r"[*•?_]")
_MASK_X_RUN_RE = re.compile(r"(?i)x{2,}")
_MASK_SEPARATED_X_RE = re.compile(
    r"(?i)(?:^|[^a-z0-9])x(?:[^a-z0-9]+x)+(?=$|[^a-z0-9])"
)


@dataclass(frozen=True)
class NormalizedDOB:
    """Structured result of date-of-birth normalisation.

    Attributes:
        canonical: ISO-8601 ``YYYY-MM-DD`` date when unambiguously parsed,
            or ``None`` when the input is ambiguous across configured formats.
        swapped: Day/month-swapped ISO-8601 date when ``canonical`` is known
            and swapping day and month produces a distinct valid calendar date.
        candidates: Deduplicated tuple of plausible ISO-8601 date candidates.
        is_ambiguous: ``True`` if multiple configured formats produced
            conflicting calendar dates.
        matched_formats: Formats from the configured list that matched the input.
    """

    canonical: Optional[str]
    swapped: Optional[str]
    candidates: tuple[str, ...]
    is_ambiguous: bool
    matched_formats: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a dictionary representation of the normalised DOB."""
        return {
            "canonical": self.canonical,
            "swapped": self.swapped,
            "candidates": list(self.candidates),
            "is_ambiguous": self.is_ambiguous,
            "matched_formats": list(self.matched_formats),
        }


@dataclass(frozen=True)
class NormalizedMemberNumber:
    """Structured result of member-number normalisation.

    Attributes:
        value: Preserved visible alphanumeric characters (uppercased).
        is_partial: ``True`` when masking characters were present or fewer than
            ``min_full_length`` visible characters remain.
    """

    value: str
    is_partial: bool

    def to_dict(self) -> dict[str, Any]:
        """Return a dictionary representation of the normalised member number."""
        return {
            "value": self.value,
            "is_partial": self.is_partial,
        }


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
    # Support pandas NA / NaT without requiring pandas as a runtime dependency.
    if type(value).__name__ in {"NAType", "NaTType"}:
        return True
    return False


def _validate_string(value: Any, field_name: str) -> str:
    """Ensure a non-missing input is a ``str`` and return it stripped."""
    if not isinstance(value, str):
        raise TypeError(
            f"{field_name} must be a string or missing value, got {type(value).__name__}."
        )
    return value.strip()


def _strip_accents(text: str) -> str:
    """Fold combining diacritical marks (e.g., ``José`` -> ``Jose``)."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_name(
    name: Optional[str],
    *,
    titles: Optional[Iterable[str]] = None,
    sort_tokens: bool = True,
) -> Optional[str]:
    """Normalise a patient name for deterministic matching.

    Steps applied:
    1. Preserve missing values (``None``, blank strings, ``NaN``/``NA``) as ``None``.
    2. Convert to lowercase and handle ``LAST, First`` comma-separated ordering.
    3. Strip apostrophes and replace remaining punctuation with spaces.
    4. Remove honorific/professional titles (e.g., ``Mr``, ``Mrs``, ``Dr``).
    5. Sort tokens alphabetically (when ``sort_tokens=True``) to absorb
       swapped first/last names.

    Args:
        name: Raw name value.
        titles: Optional custom collection of lowercase titles to strip.
            Defaults to :data:`DEFAULT_NAME_TITLES`.
        sort_tokens: Whether to sort remaining name tokens alphabetically.

    Returns:
        Normalised name string, or ``None`` if missing or empty after cleaning.

    Raises:
        TypeError: If *name* is neither a string nor a missing value.
    """
    if _is_missing(name):
        return None

    text = _strip_accents(_validate_string(name, "name")).lower()

    if "," in text:
        parts = [part.strip() for part in text.split(",") if part.strip()]
        if len(parts) >= 2:
            text = " ".join([*parts[1:], parts[0]])
        elif parts:
            text = parts[0]

    # Remove apostrophes without splitting names like O'Connor, then replace other punctuation.
    text = text.replace("'", "").replace("\u2019", "")
    text = re.sub(r"[^\w\s]|_", " ", text)

    title_set = (
        DEFAULT_NAME_TITLES
        if titles is None
        else frozenset(t.strip().lower().rstrip(".") for t in titles if t and t.strip())
    )

    tokens = [token for token in text.split() if token not in title_set]
    if not tokens:
        return None

    if sort_tokens:
        tokens.sort()

    return " ".join(tokens)


def _swap_day_month(parsed: date) -> Optional[str]:
    """Return day/month-swapped ISO date string if valid and distinct."""
    if parsed.day > 12 or parsed.day == parsed.month:
        return None
    try:
        swapped = date(parsed.year, parsed.day, parsed.month)
    except ValueError:
        return None
    return swapped.isoformat()


def normalize_dob(
    dob: Optional[str | date | datetime],
    *,
    formats: Optional[Sequence[str]] = None,
    errors: Literal["raise", "coerce"] = "raise",
) -> Optional[NormalizedDOB]:
    """Normalise a date of birth without silently guessing ambiguous formats.

    Args:
        dob: Raw date string, :class:`datetime.date`, :class:`datetime.datetime`,
            or missing value.
        formats: Ordered sequence of ``strptime`` format strings to try when
            *dob* is a string. Defaults to :data:`DEFAULT_DOB_FORMATS`.
        errors: How to handle unparseable date strings: ``"raise"`` (default)
            raises :class:`ValueError`, while ``"coerce"`` returns ``None``.

    Returns:
        :class:`NormalizedDOB` containing the canonical ISO date (when
        unambiguous), an optional day/month-swapped ISO date, candidate dates,
        and an ambiguity flag; or ``None`` for missing inputs (or malformed
        inputs when ``errors="coerce"``).

    Raises:
        TypeError: If *dob* has an unsupported type or *formats* contains
            non-string entries.
        ValueError: If *formats* is empty, *errors* is invalid, or *dob* cannot
            be parsed under any configured format (when ``errors="raise"``).
    """
    if errors not in {"raise", "coerce"}:
        raise ValueError(f"errors must be 'raise' or 'coerce', got {errors!r}.")

    active_formats = DEFAULT_DOB_FORMATS if formats is None else tuple(formats)
    if not active_formats:
        raise ValueError("formats must contain at least one date format string.")
    if not all(isinstance(fmt, str) and fmt for fmt in active_formats):
        raise TypeError("All entries in formats must be non-empty strings.")

    if _is_missing(dob):
        return None

    if isinstance(dob, datetime):
        parsed_date = dob.date()
        canonical = parsed_date.isoformat()
        swapped = _swap_day_month(parsed_date)
        candidates = (canonical, swapped) if swapped else (canonical,)
        return NormalizedDOB(
            canonical=canonical,
            swapped=swapped,
            candidates=candidates,
            is_ambiguous=False,
            matched_formats=(),
        )

    if isinstance(dob, date):
        canonical = dob.isoformat()
        swapped = _swap_day_month(dob)
        candidates = (canonical, swapped) if swapped else (canonical,)
        return NormalizedDOB(
            canonical=canonical,
            swapped=swapped,
            candidates=candidates,
            is_ambiguous=False,
            matched_formats=(),
        )

    text = re.sub(r"\s+", " ", _validate_string(dob, "dob"))

    parsed_by_date: dict[date, list[str]] = {}
    matched_formats: list[str] = []

    for fmt in active_formats:
        try:
            parsed = datetime.strptime(text, fmt).date()
        except ValueError:
            continue
        matched_formats.append(fmt)
        parsed_by_date.setdefault(parsed, []).append(fmt)

    if not parsed_by_date:
        if errors == "coerce":
            return None
        raise ValueError(f"Unable to parse date of birth: {dob!r}.")

    if len(parsed_by_date) > 1:
        candidates = tuple(sorted(d.isoformat() for d in parsed_by_date))
        return NormalizedDOB(
            canonical=None,
            swapped=None,
            candidates=candidates,
            is_ambiguous=True,
            matched_formats=tuple(matched_formats),
        )

    only_date = next(iter(parsed_by_date))
    canonical = only_date.isoformat()
    swapped = _swap_day_month(only_date)
    candidates = (canonical, swapped) if swapped else (canonical,)
    return NormalizedDOB(
        canonical=canonical,
        swapped=swapped,
        candidates=candidates,
        is_ambiguous=False,
        matched_formats=tuple(matched_formats),
    )


def normalize_phone(
    phone: Optional[str],
    *,
    target_length: int = 10,
    min_length: int = 1,
) -> Optional[str]:
    """Normalise a phone number by stripping non-digits and extracting trailing digits.

    Any trailing extension suffix (such as ``ext. 123`` or ``x45``) is removed
    prior to digit extraction so extension digits do not overwrite the core
    phone number. When more than ``target_length`` digits remain (e.g., due to
    a leading country or trunk code), the last ``target_length`` digits are
    returned.

    Args:
        phone: Raw phone number string or missing value.
        target_length: Number of trailing digits to extract when the digit
            count exceeds this threshold. Defaults to ``10``.
        min_length: Minimum number of digits required to return a value; inputs
            with fewer digits return ``None``. Defaults to ``1``.

    Returns:
        Normalised digit-only phone string, or ``None`` if missing or containing
        fewer than ``min_length`` digits.

    Raises:
        TypeError: If *phone* is neither a string nor a missing value.
        ValueError: If ``target_length < 1`` or ``min_length < 1``.
    """
    if target_length < 1:
        raise ValueError("target_length must be at least 1.")
    if min_length < 1:
        raise ValueError("min_length must be at least 1.")

    if _is_missing(phone):
        return None

    text = _validate_string(phone, "phone")
    without_extension = _PHONE_EXTENSION_RE.sub("", text)
    digits = re.sub(r"\D", "", without_extension)

    if len(digits) < min_length:
        return None

    if len(digits) > target_length:
        return digits[-target_length:]

    return digits


def normalize_address(
    address: Optional[str],
    *,
    abbreviations: Optional[Mapping[str, str]] = None,
) -> Optional[str]:
    """Normalise a street/mailing address.

    Converts the address to lowercase, removes apostrophes and periods,
    replaces remaining punctuation with spaces, and expands common street,
    unit, and directional abbreviations on whole-word token boundaries.

    Args:
        address: Raw address string or missing value.
        abbreviations: Optional custom mapping of lowercase abbreviation tokens
            to their expanded forms. Defaults to
            :data:`DEFAULT_ADDRESS_ABBREVIATIONS`.

    Returns:
        Normalised address string, or ``None`` if missing or empty after cleaning.

    Raises:
        TypeError: If *address* is neither a string nor a missing value.
    """
    if _is_missing(address):
        return None

    text = _strip_accents(_validate_string(address, "address")).lower()
    text = text.replace("'", "").replace("\u2019", "").replace(".", "")
    text = re.sub(r"[^\w\s]|_", " ", text)

    abbrev_map = (
        DEFAULT_ADDRESS_ABBREVIATIONS
        if abbreviations is None
        else {k.strip().lower().rstrip("."): v.strip().lower() for k, v in abbreviations.items()}
    )

    tokens = [abbrev_map.get(token, token) for token in text.split()]
    if not tokens:
        return None

    return " ".join(tokens)


def normalize_member_number(
    member_number: Optional[str],
    *,
    min_full_length: int = 6,
) -> Optional[NormalizedMemberNumber]:
    """Normalise a patient/insurance member number while preserving visibility info.

    Visible alphanumeric characters are preserved (uppercased) with masking
    characters and formatting separators removed. A partial-number indicator is
    set when masking patterns (e.g. ``*``, ``•``, ``?``, ``_``, or repeated
    ``x``/``X`` masks) were present or when the remaining visible length is
    shorter than ``min_full_length``.

    Args:
        member_number: Raw member number string or missing value.
        min_full_length: Minimum visible character count expected for a
            complete (non-partial) member number. Defaults to ``6``.

    Returns:
        :class:`NormalizedMemberNumber` with preserved visible characters and
        ``is_partial`` indicator, or ``None`` if missing or no visible
        alphanumeric characters remain.

    Raises:
        TypeError: If *member_number* is neither a string nor a missing value.
        ValueError: If ``min_full_length < 1``.
    """
    if min_full_length < 1:
        raise ValueError("min_full_length must be at least 1.")

    if _is_missing(member_number):
        return None

    text = _validate_string(member_number, "member_number")

    has_mask = bool(
        _MASK_CHAR_RE.search(text)
        or _MASK_X_RUN_RE.search(text)
        or _MASK_SEPARATED_X_RE.search(text)
    )

    # Strip mask runs before collecting visible alphanumeric characters.
    cleaned = _MASK_CHAR_RE.sub("", text)
    cleaned = _MASK_X_RUN_RE.sub("", cleaned)
    cleaned = _MASK_SEPARATED_X_RE.sub("", cleaned)

    visible = re.sub(r"[^A-Za-z0-9]", "", cleaned).upper()
    if not visible:
        return None

    is_partial = has_mask or len(visible) < min_full_length
    return NormalizedMemberNumber(value=visible, is_partial=is_partial)
