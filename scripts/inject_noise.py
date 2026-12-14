"""Stage 2 library: Configurable per-record non-uniform noise engine and
source-system-specific field formatters.

Noise tiers (clean / moderate / heavy) are sampled PER SOURCE RECORD,
so the same patient can have a clean record in one system and a heavily
corrupted record in another.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any

import numpy as np

# QWERTY adjacency map for realistic keyboard typos
QWERTY_NEIGHBORS: dict[str, str] = {
    "a": "qwsz", "b": "vghn", "c": "xdfv", "d": "serfcx", "e": "wsdr",
    "f": "drtgvc", "g": "ftyhbv", "h": "gyujnb", "i": "ujko", "j": "huikmn",
    "k": "jiolm", "l": "kop", "m": "njk", "n": "bhjm", "o": "iklp",
    "p": "ol", "q": "wa", "r": "edft", "s": "awedxz", "t": "rfgy",
    "u": "yhji", "v": "cfgb", "w": "qase", "x": "zsdc", "y": "tghu",
    "z": "asx",
}

OCR_CONFUSIONS: dict[str, str] = {
    "0": "O", "1": "I", "2": "Z", "5": "S", "6": "G", "8": "B",
    "O": "0", "I": "1", "S": "5", "B": "8", "Z": "2", "G": "6",
}

STREET_ABBREV: dict[str, str] = {
    "Street": "St", "Avenue": "Ave", "Road": "Rd", "Boulevard": "Blvd",
    "Drive": "Dr", "Lane": "Ln", "Court": "Ct", "Way": "Wy",
    "Place": "Pl", "Parkway": "Pkwy",
}

# Extensive English nickname & abbreviation dictionary
NICKNAMES: dict[str, list[str]] = {
    "William": ["Bill", "Will", "Billy", "Wm", "Liam"],
    "Robert": ["Bob", "Rob", "Bobby", "Robt"],
    "Richard": ["Rick", "Rich", "Dick", "Richie"],
    "Michael": ["Mike", "Mikey", "Mick"],
    "James": ["Jim", "Jimmy", "Jamie", "Jas"],
    "John": ["Jack", "Johnny", "Jon"],
    "Joseph": ["Joe", "Joey", "Jos"],
    "Thomas": ["Tom", "Tommy", "Thos"],
    "Charles": ["Charlie", "Chuck", "Chas"],
    "Christopher": ["Chris", "Topher"],
    "Daniel": ["Dan", "Danny"],
    "Matthew": ["Matt", "Matty"],
    "Anthony": ["Tony", "Ant"],
    "Donald": ["Don", "Donny"],
    "Steven": ["Steve", "Stevie"],
    "Stephen": ["Steve", "Stevie"],
    "Kenneth": ["Ken", "Kenny"],
    "Andrew": ["Andy", "Drew"],
    "Joshua": ["Josh"],
    "Edward": ["Ed", "Eddie", "Ted"],
    "Ronald": ["Ron", "Ronny"],
    "Timothy": ["Tim", "Timmy"],
    "Jeffrey": ["Jeff"],
    "Nicholas": ["Nick", "Nicky"],
    "Jonathan": ["Jon", "Johnny", "Nate"],
    "Benjamin": ["Ben", "Benny", "Benji"],
    "Samuel": ["Sam", "Sammy"],
    "Gregory": ["Greg"],
    "Alexander": ["Alex", "Xander", "Al"],
    "Patrick": ["Pat", "Paddy"],
    "Raymond": ["Ray"],
    "Dennis": ["Denny"],
    "Lawrence": ["Larry", "Lars"],
    "Douglas": ["Doug"],
    "Nathan": ["Nate"],
    "Nathaniel": ["Nate", "Nathan"],
    "Zachary": ["Zach", "Zack"],
    "David": ["Dave", "Davey"],
    "Elizabeth": ["Liz", "Beth", "Lizzy", "Eliza", "Betty"],
    "Jennifer": ["Jen", "Jenny"],
    "Patricia": ["Pat", "Patty", "Trish"],
    "Linda": ["Lin", "Lindy"],
    "Barbara": ["Barb", "Barbie", "Babs"],
    "Margaret": ["Maggie", "Meg", "Peggy", "Marge"],
    "Susan": ["Sue", "Susie", "Suzy"],
    "Jessica": ["Jess", "Jessie"],
    "Sarah": ["Sadie", "Sal"],
    "Kimberly": ["Kim", "Kimmy"],
    "Deborah": ["Deb", "Debbie"],
    "Stephanie": ["Steph", "Stevie"],
    "Rebecca": ["Becca", "Becky"],
    "Katherine": ["Kate", "Katie", "Kathy", "Kat"],
    "Catherine": ["Cate", "Cathy", "Kate", "Katie"],
    "Christine": ["Chris", "Chrissy", "Tina"],
    "Christina": ["Chris", "Tina", "Chrissy"],
    "Samantha": ["Sam", "Sammy"],
    "Amanda": ["Mandy", "Amy"],
    "Melissa": ["Mel", "Missy"],
    "Michelle": ["Shelly", "Micki"],
    "Victoria": ["Vicky", "Tori", "Vic"],
    "jacqueline": ["Jackie"],
    "Jacqueline": ["Jackie"],
    "Alexandra": ["Alex", "Lexi", "Allie"],
    "Abigail": ["Abby", "Gail"],
    "Madison": ["Maddie", "Madi"],
    "Allison": ["Allie", "Ali"],
    "Natalie": ["Nat", "Nattie"],
    "Megan": ["Meg"],
    "Rachel": ["Rae"],
    "Carolyn": ["Carol", "Carrie"],
    "Virginia": ["Ginny", "Ginger"],
    "Pamela": ["Pam"],
    "Cynthia": ["Cindy"],
    "Kathleen": ["Kathy", "Kate", "Katie"],
    "Evelyn": ["Evie"],
    "Judith": ["Judy"],
    "Theresa": ["Terry", "Tess"],
    "Teresa": ["Terry", "Tess"],
    "Beverly": ["Bev"],
    "Denise": ["Deni"],
    "Valerie": ["Val"],
    "Gabrielle": ["Gabby", "Bri"],
    "Danielle": ["Dani"],
    "Madeline": ["Maddie"],
    "Eleanor": ["Ellie", "Nora"],
}

DATE_FORMATS = [
    "%Y-%m-%d",
    "%m/%d/%Y",
    "%Y%m%d",
    "%d-%b-%Y",
    "%m-%d-%Y",
    "%Y/%m/%d",
    "%d/%m/%Y",
]

SOURCE_DEFAULT_DATE_FMT: dict[str, str] = {
    "source_a": "%Y-%m-%d",
    "source_b": "%m/%d/%Y",
    "source_c": "%Y%m%d",
    "source_d": "%d-%b-%Y",
    "source_e": "%Y-%m-%d",
}


def sample_noise_tier(noise_cfg: dict[str, Any], rng: np.random.Generator) -> str:
    """Draw a noise tier independently for a single source record."""
    probs = noise_cfg["tier_probabilities"]
    tiers = ("clean", "moderate", "heavy")
    weights = [float(probs[t]) for t in tiers]
    idx = int(rng.choice(len(tiers), p=weights))
    return tiers[idx]


def apply_typo(text: str, rng: np.random.Generator) -> str:
    """Apply a realistic single-character typo (QWERTY sub, transpose, delete, or double)."""
    if not text or len(text) < 2:
        return text
    chars = list(text)
    alpha_idxs = [i for i, ch in enumerate(chars) if ch.isalpha()]
    if not alpha_idxs:
        return text

    op = int(rng.integers(0, 4))
    if op == 0:
        # Keyboard neighbor substitution
        idx = alpha_idxs[int(rng.integers(0, len(alpha_idxs)))]
        orig = chars[idx]
        low = orig.lower()
        neighbors = QWERTY_NEIGHBORS.get(low, "aeiou")
        repl = neighbors[int(rng.integers(0, len(neighbors)))]
        chars[idx] = repl.upper() if orig.isupper() else repl
        return "".join(chars)
    if op == 1 and len(alpha_idxs) >= 2:
        # Adjacent transposition
        pos = int(rng.integers(0, len(chars) - 1))
        if chars[pos].isalpha() and chars[pos + 1].isalpha():
            chars[pos], chars[pos + 1] = chars[pos + 1], chars[pos]
            return "".join(chars)
    if op == 2 and len(chars) >= 4:
        # Character deletion (never delete very first char if short)
        idx = alpha_idxs[int(rng.integers(1, len(alpha_idxs)))] if len(alpha_idxs) > 1 else alpha_idxs[0]
        del chars[idx]
        return "".join(chars)
    # Character duplication
    idx = alpha_idxs[int(rng.integers(0, len(alpha_idxs)))]
    chars.insert(idx, chars[idx].lower())
    return "".join(chars)


def _format_name_for_source(
    source_key: str,
    first: str,
    mid: str,
    last: str,
    swapped: bool,
    rng: np.random.Generator,
) -> str:
    if swapped:
        first, last = last, first

    if source_key == "source_a":
        # Hospital A: LAST, FIRST M
        suffix = f" {mid}" if mid else ""
        return f"{last.upper()}, {first.upper()}{suffix.upper()}"
    if source_key == "source_b":
        # Clinic B: First Last (occasional middle initial)
        if mid and rng.random() < 0.35:
            return f"{first} {mid}. {last}"
        return f"{first} {last}"
    if source_key == "source_c":
        # Laboratory C: FIRST LAST (ALL CAPS)
        if mid and rng.random() < 0.25:
            return f"{first.upper()} {mid.upper()} {last.upper()}"
        return f"{first.upper()} {last.upper()}"
    if source_key == "source_d":
        # Pharmacy D: Last, First
        return f"{last}, {first}"
    # Source E (Telehealth E): First M. Last or First Last
    if mid and rng.random() < 0.45:
        return f"{first} {mid}. {last}"
    return f"{first} {last}"


def _format_gender_for_source(source_key: str, gender: str, rng: np.random.Generator) -> str:
    if source_key == "source_a":
        return gender  # Male / Female / Non-Binary
    if source_key == "source_b":
        return {"Male": "M", "Female": "F", "Non-Binary": "X"}.get(gender, "U")
    if source_key == "source_c":
        return {"Male": "MALE", "Female": "FEMALE", "Non-Binary": "OTHER"}.get(gender, "UNKNOWN")
    if source_key == "source_d":
        # NCPDP / retail pharmacy numeric gender codes (1=Male, 2=Female, 9=Other/Unknown)
        return {"Male": "1", "Female": "2", "Non-Binary": "9"}.get(gender, "9")
    # Source E (Telehealth portal): lowercase full label or M/F
    if rng.random() < 0.85:
        return gender.lower()
    return {"Male": "m", "Female": "f", "Non-Binary": "nb"}.get(gender, "u")


def _format_phone(digits10: str, style: str) -> str:
    if len(digits10) != 10:
        return digits10
    a, b, c = digits10[:3], digits10[3:6], digits10[6:]
    if style == "paren":
        return f"({a}) {b}-{c}"
    if style == "dash":
        return f"{a}-{b}-{c}"
    if style == "raw":
        return digits10
    if style == "dot":
        return f"{a}.{b}.{c}"
    if style == "e164":
        return f"+1{digits10}"
    if style == "plus_dash":
        return f"+1-{a}-{b}-{c}"
    return f"{a} {b} {c}"


SOURCE_DEFAULT_PHONE_STYLE: dict[str, str] = {
    "source_a": "paren",
    "source_b": "dash",
    "source_c": "raw",
    "source_d": "dot",
    "source_e": "plus_dash",
}

ALT_PHONE_STYLES = ["paren", "dash", "raw", "dot", "e164", "plus_dash", "space"]


def _abbreviate_street(street: str) -> str:
    parts = street.split()
    if parts and parts[-1] in STREET_ABBREV:
        parts[-1] = STREET_ABBREV[parts[-1]]
    return " ".join(parts)


def _format_address_for_source(
    source_key: str,
    street: str,
    unit: str,
    city: str,
    state: str,
    zipcode: str,
) -> str:
    if source_key == "source_a":
        # Formal full address
        if unit:
            return f"{street}, {unit}, {city}, {state} {zipcode}"
        return f"{street}, {city}, {state} {zipcode}"
    if source_key == "source_b":
        # Abbreviated street + #unit
        st_abbr = _abbreviate_street(street)
        unit_fmt = ""
        if unit:
            unit_parts = unit.split()
            unit_fmt = f" #{unit_parts[-1]}"
        return f"{st_abbr}{unit_fmt}, {city} {state} {zipcode}"
    if source_key == "source_c":
        # Uppercase compact HL7 style
        st_abbr = _abbreviate_street(street).upper()
        unit_part = f" {unit.upper()}" if unit else ""
        return f"{st_abbr}{unit_part} {city.upper()} {state.upper()} {zipcode}"
    if source_key == "source_d":
        # Pharmacy PBM style (often omits unit)
        st_abbr = _abbreviate_street(street)
        return f"{st_abbr}, {city}, {state} {zipcode}"
    # Source E: structured semicolon/comma style
    if unit:
        return f"{street} ({unit}), {city}, {state} {zipcode}"
    return f"{street}, {city}, {state} {zipcode}"


def _format_partial_insurance(
    source_key: str,
    canonical_ins: str,
    inconsistent: bool,
    rng: np.random.Generator,
) -> str:
    """Format canonical 12-char insurance member ID (4-char prefix + 8 digits) into
    a source-specific partial member number, optionally applying inconsistency/OCR noise.
    """
    ins = canonical_ins
    if inconsistent:
        mode = int(rng.integers(0, 4))
        if mode == 0:
            # OCR digit/letter typo
            chars = list(ins)
            pos = int(rng.integers(0, len(chars)))
            chars[pos] = OCR_CONFUSIONS.get(chars[pos], str((int(rng.integers(0, 10)))))
            ins = "".join(chars)
        elif mode == 1:
            # Truncate / alternate masking format regardless of source convention
            alt_style = int(rng.integers(0, 4))
            if alt_style == 0:
                return f"****{ins[-4:]}"
            if alt_style == 1:
                return f"{ins[:6]}**"
            if alt_style == 2:
                return f"{ins[4:8]}-{ins[8:10]}"
            return ins[-6:]
        elif mode == 2:
            # Drop prefix or spaces/hyphens drift
            return f"{ins[:4]} {ins[4:8]}"
        else:
            # Partial last 5 masked
            return f"XXX-{ins[-5:]}"

    # Source-default partial conventions (never exposing the full raw 12-char ID uniformly)
    prefix = ins[:4]
    digits = ins[4:]
    if source_key == "source_a":
        return f"{prefix}-{digits[:4]}-****"
    if source_key == "source_b":
        return f"****{digits[-4:]}"
    if source_key == "source_c":
        return f"{prefix[:2]}-{digits[:6]}"
    if source_key == "source_d":
        return f"***{digits[2:6]}-{digits[6:]}"
    # Source E
    return f"{prefix}****{digits[-4:]}"


def _perturb_dob(dob_iso: str, rng: np.random.Generator) -> date:
    """Introduce a realistic date-entry error (month/day swap, ±1 day/month/year, or digit slip)."""
    d = date.fromisoformat(dob_iso)
    err_mode = int(rng.integers(0, 5))
    if err_mode == 0 and d.day <= 12 and d.day != d.month:
        try:
            return date(d.year, d.day, d.month)
        except ValueError:
            pass
    if err_mode == 1:
        delta = int(rng.choice([-2, -1, 1, 2]))
        return d + timedelta(days=delta)
    if err_mode == 2:
        new_year = max(1920, min(2024, d.year + int(rng.choice([-1, 1]))))
        try:
            return date(new_year, d.month, d.day)
        except ValueError:
            return date(new_year, d.month, min(d.day, 28))
    if err_mode == 3:
        new_month = ((d.month - 1 + int(rng.choice([-1, 1]))) % 12) + 1
        return date(d.year, new_month, min(d.day, 28))
    # Decade or single-digit year typo (e.g., 1984 -> 1985 or 1974)
    delta_yr = int(rng.choice([-10, -1, 1, 10]))
    new_year = max(1925, min(2024, d.year + delta_yr))
    return date(new_year, d.month, min(d.day, 28))


def _perturb_phone_digits(digits10: str, rng: np.random.Generator) -> str:
    chars = list(digits10)
    if len(chars) != 10:
        return digits10
    if rng.random() < 0.50:
        # Adjacent digit transposition
        pos = int(rng.integers(3, 9))
        chars[pos], chars[pos + 1] = chars[pos + 1], chars[pos]
    else:
        # Single digit typo
        pos = int(rng.integers(0, 10))
        old_d = int(chars[pos])
        chars[pos] = str((old_d + int(rng.integers(1, 10))) % 10)
    return "".join(chars)


def _perturb_email(email: str, rng: np.random.Generator) -> str:
    if "@" not in email:
        return email
    local, domain = email.split("@", 1)
    if rng.random() < 0.70:
        return f"{apply_typo(local, rng)}@{domain}"
    # Alternate domain slip
    return f"{local}@mail.example"


def sample_record_date(
    start_iso: str,
    end_iso: str,
    source_key: str,
    rng: np.random.Generator,
    as_timestamp: bool = False,
) -> str:
    start = date.fromisoformat(start_iso)
    end = date.fromisoformat(end_iso)
    span = (end - start).days
    rec_d = start + timedelta(days=int(rng.integers(0, span + 1)))
    if as_timestamp:
        hh = int(rng.integers(7, 22))
        mm = int(rng.integers(0, 60))
        ss = int(rng.integers(0, 60))
        return datetime(rec_d.year, rec_d.month, rec_d.day, hh, mm, ss).strftime("%Y-%m-%dT%H:%M:%SZ")
    fmt = SOURCE_DEFAULT_DATE_FMT.get(source_key, "%Y-%m-%d")
    return rec_d.strftime(fmt)


def render_source_record(
    patient: dict[str, Any],
    source_key: str,
    source_name: str,
    record_id: str,
    record_date_start: str,
    record_date_end: str,
    noise_cfg: dict[str, Any],
    rng: np.random.Generator,
    extra_address_drift_prob: float = 0.0,
    extra_phone_drift_prob: float = 0.0,
    include_email: bool = False,
    email_missing_prob_by_tier: dict[str, float] | None = None,
    email_typo_prob_by_tier: dict[str, float] | None = None,
) -> tuple[dict[str, Any], str, str]:
    """Generate a single formatted, probabilistically noisy source record from a canonical patient.

    Returns:
        (record_dict, noise_tier, applied_perturbations_csv)
    """
    tier = sample_noise_tier(noise_cfg, rng)
    tcfg = noise_cfg["tiers"][tier]
    miss_cfg = tcfg["missing_field_probs"]
    applied: list[str] = []

    # 1. Name
    first = str(patient["first_name"])
    mid = str(patient["middle_initial"]) if patient["middle_initial"] else ""
    last = str(patient["last_name"])

    if rng.random() < float(tcfg["nickname_or_abbrev_prob"]):
        if first in NICKNAMES and rng.random() < 0.72:
            opts = NICKNAMES[first]
            first = opts[int(rng.integers(0, len(opts)))]
            applied.append("nickname")
        else:
            # First-name initial or shortened prefix
            if rng.random() < 0.55:
                first = f"{first[0]}."
                applied.append("first_initial")
            elif len(first) > 4:
                first = first[:4]
                applied.append("first_abbrev")

    if rng.random() < float(tcfg["name_typo_prob"]):
        if rng.random() < 0.50:
            first = apply_typo(first, rng)
            applied.append("first_typo")
        else:
            last = apply_typo(last, rng)
            applied.append("last_typo")

    swapped = bool(rng.random() < float(tcfg["name_swap_prob"]))
    if swapped:
        applied.append("name_swap")

    patient_name = _format_name_for_source(source_key, first, mid, last, swapped, rng)

    # 2. Date of birth
    if rng.random() < float(miss_cfg["date_of_birth"]):
        dob_str = ""
        applied.append("missing_dob")
    else:
        dob_val = date.fromisoformat(str(patient["date_of_birth"]))
        if rng.random() < float(tcfg["dob_entry_error_prob"]):
            dob_val = _perturb_dob(str(patient["date_of_birth"]), rng)
            applied.append("dob_error")
        if rng.random() < float(tcfg["dob_format_drift_prob"]):
            fmt = DATE_FORMATS[int(rng.integers(0, len(DATE_FORMATS)))]
            applied.append("dob_format_drift")
        else:
            fmt = SOURCE_DEFAULT_DATE_FMT.get(source_key, "%Y-%m-%d")
        dob_str = dob_val.strftime(fmt)

    # 3. Gender
    if rng.random() < float(miss_cfg["gender"]):
        gender_str = ""
        applied.append("missing_gender")
    else:
        gender_str = _format_gender_for_source(source_key, str(patient["gender"]), rng)

    # 4. Phone number
    if rng.random() < float(miss_cfg["phone_number"]):
        phone_str = ""
        applied.append("missing_phone")
    else:
        digits = str(patient["phone_number"])
        alt_phone = str(patient.get("alt_phone_number", "") or "")
        if extra_phone_drift_prob > 0.0 and alt_phone and rng.random() < extra_phone_drift_prob:
            digits = alt_phone
            applied.append("temporal_alt_phone")
        elif rng.random() < float(tcfg["phone_typo_or_alt_prob"]):
            if alt_phone and rng.random() < 0.55:
                digits = alt_phone
                applied.append("alt_phone")
            else:
                digits = _perturb_phone_digits(digits, rng)
                applied.append("phone_typo")

        if rng.random() < float(tcfg["phone_format_drift_prob"]):
            style = ALT_PHONE_STYLES[int(rng.integers(0, len(ALT_PHONE_STYLES)))]
            applied.append("phone_format_drift")
        else:
            style = SOURCE_DEFAULT_PHONE_STYLE.get(source_key, "dash")
        phone_str = _format_phone(digits, style)

    # 5. Address
    if rng.random() < float(miss_cfg["address"]):
        address_str = ""
        applied.append("missing_address")
    else:
        st = str(patient["street_address"])
        un = str(patient.get("unit", "") or "")
        ci = str(patient["city"])
        sa = str(patient["state"])
        zp = str(patient["zip_code"])
        has_alt = bool(patient.get("alt_street_address", ""))

        if extra_address_drift_prob > 0.0 and has_alt and rng.random() < extra_address_drift_prob:
            st = str(patient["alt_street_address"])
            un = str(patient.get("alt_unit", "") or "")
            ci = str(patient["alt_city"])
            sa = str(patient["alt_state"])
            zp = str(patient["alt_zip_code"])
            applied.append("temporal_alt_address")
        elif rng.random() < float(tcfg["address_old_or_modified_prob"]):
            if has_alt and rng.random() < 0.45:
                st = str(patient["alt_street_address"])
                un = str(patient.get("alt_unit", "") or "")
                ci = str(patient["alt_city"])
                sa = str(patient["alt_state"])
                zp = str(patient["alt_zip_code"])
                applied.append("old_address")
            else:
                mod_kind = int(rng.integers(0, 3))
                if mod_kind == 0:
                    un = ""
                    st = apply_typo(st, rng)
                    applied.append("address_typo")
                elif mod_kind == 1 and len(zp) == 5 and zp.isdigit():
                    z_chars = list(zp)
                    z_pos = int(rng.integers(0, 5))
                    z_chars[z_pos] = str((int(z_chars[z_pos]) + 1) % 10)
                    zp = "".join(z_chars)
                    applied.append("zip_typo")
                else:
                    un = ""
                    applied.append("unit_dropped")

        address_str = _format_address_for_source(source_key, st, un, ci, sa, zp)

    # 6. Partial insurance member number
    if rng.random() < float(miss_cfg["insurance_member_number"]):
        ins_str = ""
        applied.append("missing_insurance")
    else:
        inconsistent = bool(rng.random() < float(tcfg["insurance_inconsistent_prob"]))
        if inconsistent:
            applied.append("insurance_inconsistent")
        ins_str = _format_partial_insurance(
            source_key, str(patient["insurance_member_number"]), inconsistent, rng
        )

    # 7. Record date
    is_source_e = source_key == "source_e"
    rec_date = sample_record_date(
        record_date_start, record_date_end, source_key, rng, as_timestamp=is_source_e
    )

    if is_source_e and include_email:
        # Distinct Source E schema + 1 additional field (email_address, potentially missing or shared)
        em_miss = float((email_missing_prob_by_tier or {}).get(tier, 0.15))
        em_typo = float((email_typo_prob_by_tier or {}).get(tier, 0.10))
        if rng.random() < em_miss:
            email_val = ""
            applied.append("missing_email")
        else:
            email_val = str(patient.get("email", "") or "")
            if email_val and rng.random() < em_typo:
                email_val = _perturb_email(email_val, rng)
                applied.append("email_typo")

        record = {
            "source_record_id": record_id,
            "full_name": patient_name,
            "dob": dob_str,
            "sex": gender_str,
            "contact_phone": phone_str,
            "residential_address": address_str,
            "insurance_partial_id": ins_str,
            "source_system": source_name,
            "visit_timestamp": rec_date,
            "email_address": email_val,
        }
    else:
        record = {
            "source_record_id": record_id,
            "patient_name": patient_name,
            "date_of_birth": dob_str,
            "gender": gender_str,
            "phone_number": phone_str,
            "address": address_str,
            "insurance_member_number": ins_str,
            "source_system": source_name,
            "record_date": rec_date,
        }

    return record, tier, "|".join(applied)
