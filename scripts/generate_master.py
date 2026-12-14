"""Stage 1: Generate master synthetic patient identities, hard-negative relationships,
and an exact balanced allocation plan across the four base source systems.

Usage:
    python -m scripts.generate_master [--config path] [--scale 1.0] [--output-root path]
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date, timedelta
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from faker import Faker

from scripts.config_loader import derive_seed, get_rng, load_config

# Common spelling/phonetic lookalike pairs for difficult non-matching identities
FIRST_NAME_LOOKALIKES: dict[str, list[str]] = {
    "John": ["Jon", "Johnathan", "Johnny"],
    "Jonathan": ["Johnathan", "Jonathon", "Jon"],
    "Michael": ["Micheal", "Mikhail", "Mikael"],
    "Catherine": ["Katherine", "Kathryn", "Catheryn"],
    "Katherine": ["Catherine", "Kathryn", "Katheryn"],
    "Stephen": ["Steven", "Stefan", "Stephan"],
    "Steven": ["Stephen", "Stevan", "Stefan"],
    "Sarah": ["Sara", "Sahra", "Sera"],
    "Sara": ["Sarah", "Zara", "Sera"],
    "Brian": ["Bryan", "Bryn", "Ryan"],
    "Bryan": ["Brian", "Byron", "Ryan"],
    "Eric": ["Erik", "Erick", "Aric"],
    "Jeffrey": ["Geoffrey", "Jeffery", "Jefrey"],
    "Christine": ["Kristine", "Christina", "Kristina"],
    "Christina": ["Kristina", "Christine", "Cristine"],
    "Sean": ["Shaun", "Shawn", "Shon"],
    "Shawn": ["Shaun", "Sean", "Shayne"],
    "Rachel": ["Rachael", "Racheal", "Raquel"],
    "Rebecca": ["Rebekah", "Rebeca", "Becky"],
    "Philip": ["Phillip", "Filip", "Phillipe"],
    "Matthew": ["Mathew", "Mathieu", "Matteo"],
    "Nicholas": ["Nicolas", "Nikolas", "Nickolas"],
    "Hannah": ["Hanna", "Hana", "Anna"],
    "Megan": ["Meghan", "Meagan", "Megen"],
    "Ashley": ["Ashlee", "Ashleigh", "Ashly"],
    "Lindsay": ["Lindsey", "Lyndsey", "Lyndsay"],
    "Teresa": ["Theresa", "Teressa", "Teresia"],
    "Ann": ["Anne", "Anna", "Annette"],
    "Anne": ["Ann", "Anna", "Annette"],
    "Allen": ["Alan", "Allan", "Allyn"],
    "Alan": ["Allen", "Allan", "Alen"],
    "Carl": ["Karl", "Carol", "Carroll"],
    "Mark": ["Marc", "Marcus", "Marek"],
    "Kelly": ["Kelley", "Kelli", "Kellie"],
    "Kristen": ["Kirsten", "Kristin", "Christen"],
}

LAST_NAME_LOOKALIKES: dict[str, list[str]] = {
    "Smith": ["Smyth", "Smithe", "Schmidt"],
    "Johnson": ["Jonson", "Johnston", "Johnsen"],
    "Brown": ["Browne", "Braun", "Browning"],
    "Miller": ["Millar", "Mueller", "Muller"],
    "Davis": ["Davies", "Davids", "Devis"],
    "Wilson": ["Willson", "Wilsen", "Wilton"],
    "Anderson": ["Andersen", "Andersson", "Henderson"],
    "Taylor": ["Tailor", "Teylor", "Tayler"],
    "Thomas": ["Tomas", "Thomson", "Thomason"],
    "Thompson": ["Thomson", "Thompsen", "Tompson"],
    "Clark": ["Clarke", "Clerk", "Clerke"],
    "Lewis": ["Louis", "Lewes", "Luiz"],
    "Allen": ["Allan", "Allyn", "Allin"],
    "Young": ["Yung", "Younge", "Jung"],
    "Wright": ["Write", "Rite", "Wrights"],
    "Green": ["Greene", "Grean", "Grene"],
    "Adams": ["Addams", "Adam", "Adems"],
    "Nelson": ["Nielsen", "Nelsen", "Neilson"],
    "Carter": ["Karter", "Cartier", "Carters"],
    "Mitchell": ["Mitchel", "Micheal", "Mitchall"],
    "Roberts": ["Robberts", "Robert", "Robertson"],
    "Phillips": ["Philips", "Phillipes", "Phelps"],
    "Campbell": ["Campbel", "Kambell", "Cambell"],
    "Stewart": ["Stuart", "Steward", "Stewert"],
    "Morris": ["Moris", "Morriss", "Maurice"],
    "Reed": ["Reid", "Read", "Reede"],
    "Cook": ["Cooke", "Koch", "Coke"],
    "Bailey": ["Bayley", "Baily", "Baillie"],
    "Peterson": ["Petersen", "Pietersen", "Pedersen"],
    "Gray": ["Grey", "Graey", "Grae"],
    "Brooks": ["Brookes", "Brucks", "Brook"],
    "Sanders": ["Saunders", "Sanderson", "Sander"],
    "Myers": ["Meyers", "Mayers", "Meier"],
    "Stephens": ["Stevens", "Stefans", "Stephenson"],
    "Stevens": ["Stephens", "Stevans", "Stevenson"],
}

INSURANCE_PREFIXES = [
    "BCBS", "AETN", "CIGN", "UNHC", "HUMN", "KAIS", "ANTH", "MOLI", "CENT", "TRIC"
]

EMAIL_DOMAINS = [
    "gmail.example", "yahoo.example", "outlook.example", "icloud.example",
    "proton.example", "fastmail.example", "mail.example", "healthmail.example"
]

STREET_SUFFIXES = [
    "Street", "Avenue", "Road", "Boulevard", "Drive", "Lane", "Court", "Way", "Place", "Parkway"
]


class SyntheticPools:
    """Faker-seeded synthetic attribute pools for fast, diverse, reproducible generation."""

    def __init__(self, master_seed: int, locale: str = "en_US") -> None:
        seed = derive_seed(master_seed, "faker_pools")
        self.fake = Faker(locale)
        self.fake.seed_instance(seed)

        self.male_first_names = sorted({self.fake.first_name_male() for _ in range(1800)})
        self.female_first_names = sorted({self.fake.first_name_female() for _ in range(1800)})
        self.nb_first_names = sorted(
            set(self.male_first_names[:400]) | set(self.female_first_names[:400])
        )
        self.last_names = sorted({self.fake.last_name() for _ in range(2500)})

        # Generate diverse synthetic street base names and (city, state, zip) locations via Faker
        street_bases: set[str] = set()
        for _ in range(3500):
            # Take Faker's street name without trailing suffix so we control suffix diversity
            raw = self.fake.street_name()
            parts = raw.split()
            base = " ".join(parts[:-1]) if len(parts) > 1 else raw
            if base:
                street_bases.add(base)
        self.street_bases = sorted(street_bases)

        locations: list[tuple[str, str, str]] = []
        seen_loc: set[tuple[str, str, str]] = set()
        for _ in range(2500):
            state = self.fake.state_abbr(include_territories=False)
            city = self.fake.city()
            zipcode = self.fake.zipcode_in_state(state)
            item = (city, state, zipcode)
            if item not in seen_loc:
                seen_loc.add(item)
                locations.append(item)
        self.locations = locations

        # Valid US-like synthetic area codes (avoid 555 real conflict not needed; synthetic NXX)
        self.area_codes = [
            f"{a:03d}" for a in range(201, 989)
            if (a % 100) != 11 and str(a)[1] != "9"
        ]

    def sample_first_name(self, gender: str, rng: np.random.Generator) -> str:
        if gender == "Male":
            pool = self.male_first_names
        elif gender == "Female":
            pool = self.female_first_names
        else:
            pool = self.nb_first_names
        return pool[int(rng.integers(0, len(pool)))]

    def sample_last_name(self, rng: np.random.Generator) -> str:
        return self.last_names[int(rng.integers(0, len(self.last_names)))]

    def sample_address(self, rng: np.random.Generator) -> tuple[str, str, str, str, str]:
        """Return (street_line, unit, city, state, zipcode)."""
        num = int(rng.integers(10, 9999))
        base = self.street_bases[int(rng.integers(0, len(self.street_bases)))]
        suffix = STREET_SUFFIXES[int(rng.integers(0, len(STREET_SUFFIXES)))]
        street = f"{num} {base} {suffix}"
        unit = ""
        if rng.random() < 0.28:
            unit_kind = ("Apt", "Suite", "Unit")[int(rng.integers(0, 3))]
            unit_num = f"{int(rng.integers(1, 45))}{chr(65 + int(rng.integers(0, 6)))}" if rng.random() < 0.45 else str(int(rng.integers(1, 900)))
            unit = f"{unit_kind} {unit_num}"
        city, state, zipcode = self.locations[int(rng.integers(0, len(self.locations)))]
        return street, unit, city, state, zipcode

    def sample_phone(self, rng: np.random.Generator) -> str:
        """Return canonical 10-digit phone string."""
        ac = self.area_codes[int(rng.integers(0, len(self.area_codes)))]
        exch = int(rng.integers(200, 999))
        line = int(rng.integers(1000, 9999))
        return f"{ac}{exch:03d}{line:04d}"

    def sample_insurance(self, rng: np.random.Generator, prefix: str | None = None) -> str:
        """Return canonical 12-character insurance member ID (4-char prefix + 8 digits)."""
        pref = prefix if prefix is not None else INSURANCE_PREFIXES[int(rng.integers(0, len(INSURANCE_PREFIXES)))]
        digits = int(rng.integers(10_000_000, 99_999_999))
        return f"{pref}{digits:08d}"

    def sample_family_insurance_member(self, family_prefix_8: str, member_idx: int, rng: np.random.Generator) -> str:
        """Return family-linked 12-char insurance ID sharing prefix + subscriber root, varying last 2 digits."""
        suffix = f"{(member_idx + 1) % 100:02d}"
        mid = f"{int(rng.integers(10, 99)):02d}"
        return f"{family_prefix_8}{mid}{suffix}"

    def sample_email(
        self,
        first_name: str,
        last_name: str,
        birth_year: int,
        rng: np.random.Generator,
    ) -> str:
        f_clean = "".join(ch for ch in first_name.lower() if ch.isalpha()) or "user"
        l_clean = "".join(ch for ch in last_name.lower() if ch.isalpha()) or "patient"
        domain = EMAIL_DOMAINS[int(rng.integers(0, len(EMAIL_DOMAINS)))]
        pattern = int(rng.integers(0, 4))
        if pattern == 0:
            local = f"{f_clean}.{l_clean}{birth_year % 100:02d}"
        elif pattern == 1:
            local = f"{f_clean[0]}{l_clean}{int(rng.integers(10, 999))}"
        elif pattern == 2:
            local = f"{f_clean}_{l_clean}"
        else:
            local = f"{l_clean}.{f_clean}{int(rng.integers(1, 99))}"
        return f"{local}@{domain}"

    def sample_family_email(self, last_name: str, household_num: int, rng: np.random.Generator) -> str:
        l_clean = "".join(ch for ch in last_name.lower() if ch.isalpha()) or "family"
        domain = EMAIL_DOMAINS[int(rng.integers(0, len(EMAIL_DOMAINS)))]
        style = int(rng.integers(0, 3))
        if style == 0:
            return f"the.{l_clean}.family{household_num % 100:02d}@{domain}"
        if style == 1:
            return f"{l_clean}home{household_num % 1000:03d}@{domain}"
        return f"{l_clean}household{int(rng.integers(10, 99))}@{domain}"


def _sample_gender(rng: np.random.Generator) -> str:
    r = rng.random()
    if r < 0.495:
        return "Male"
    if r < 0.990:
        return "Female"
    return "Non-Binary"


def _sample_dob(rng: np.random.Generator, min_year: int = 1935, max_year: int = 2022) -> date:
    start = date(min_year, 1, 1)
    end = date(max_year, 12, 31)
    span = (end - start).days
    return start + timedelta(days=int(rng.integers(0, span + 1)))


def _mutate_name_for_lookalike(name: str, lookup: dict[str, list[str]], rng: np.random.Generator) -> str:
    """Create a realistic confusable name variant (dictionary match or 1-char edit)."""
    if name in lookup:
        options = lookup[name]
        return options[int(rng.integers(0, len(options)))]
    if len(name) < 3:
        return name + "n"
    mode = int(rng.integers(0, 3))
    chars = list(name)
    if mode == 0 and len(chars) >= 4:
        # Adjacent transposition in middle
        idx = int(rng.integers(1, len(chars) - 2))
        chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
        candidate = "".join(chars)
        if candidate != name:
            return candidate
    if mode == 1:
        # Vowel substitution
        vowels = "aeiou"
        vowel_idxs = [i for i, c in enumerate(chars[1:], start=1) if c.lower() in vowels]
        if vowel_idxs:
            idx = vowel_idxs[int(rng.integers(0, len(vowel_idxs)))]
            alts = [v for v in vowels if v != chars[idx].lower()]
            chars[idx] = alts[int(rng.integers(0, len(alts)))]
            return "".join(chars)
    # Double or drop a trailing/interior consonant or append 'e'/'s'
    if chars[-1].lower() in ("n", "l", "t", "s"):
        return name + chars[-1].lower()
    return name + "e"


def _mutate_dob_for_lookalike(dob: date, rng: np.random.Generator) -> date:
    """Keep exact DOB (50%), transpose day/month if valid (25%), or shift ±1-3 days (25%)."""
    r = rng.random()
    if r < 0.50:
        return dob
    if r < 0.75 and dob.day <= 12 and dob.day != dob.month:
        try:
            return date(dob.year, dob.day, dob.month)
        except ValueError:
            pass
    delta = int(rng.choice([-3, -2, -1, 1, 2, 3]))
    return dob + timedelta(days=delta)


def build_source_allocation_plan(cfg: dict[str, Any], rng: np.random.Generator) -> list[tuple[str, tuple[str, ...]]]:
    """Build an exact, balanced allocation list of (patient_group, sources_tuple)
    matching every group count and exact per-source record targets.
    """
    base = cfg["base_dataset"]
    source_keys = list(base["sources"].keys())
    targets = {k: int(v["target_records"]) for k, v in base["sources"].items()}
    groups = base["patient_groups"]

    loads = {k: 0 for k in source_keys}
    plan: list[tuple[str, tuple[str, ...]]] = []

    # 1. Group C (4 sources)
    n_c = int(groups["group_c"]["patients"])
    all_tuple = tuple(source_keys)
    for _ in range(n_c):
        plan.append(("group_c", all_tuple))
    for k in source_keys:
        loads[k] += n_c

    # 2. Group A (2 sources) - balanced across all C(4, 2) = 6 pairs
    n_a = int(groups["group_a"]["patients"])
    pairs = list(combinations(source_keys, 2))
    base_per_pair, rem_a = divmod(n_a, len(pairs))
    for pair in pairs:
        for _ in range(base_per_pair):
            plan.append(("group_a", pair))
        for k in pair:
            loads[k] += base_per_pair
    for _ in range(rem_a):
        # Pick pair with minimal total current load (deterministic tie-break by pair order)
        best_pair = min(pairs, key=lambda p: (sum(loads[k] for k in p), max(loads[k] for k in p), p))
        plan.append(("group_a", best_pair))
        for k in best_pair:
            loads[k] += 1

    # 3. Group B (3 sources) - balanced across all C(4, 3) = 4 triples
    n_b = int(groups["group_b"]["patients"])
    triples = list(combinations(source_keys, 3))
    base_per_triple, rem_b = divmod(n_b, len(triples))
    for triple in triples:
        for _ in range(base_per_triple):
            plan.append(("group_b", triple))
        for k in triple:
            loads[k] += base_per_triple
    for _ in range(rem_b):
        # Pick triple whose 3 sources have lowest current load
        best_triple = min(triples, key=lambda t: (sum(loads[k] for k in t), max(loads[k] for k in t), t))
        plan.append(("group_b", best_triple))
        for k in best_triple:
            loads[k] += 1

    # 4. Singletons (1 source) - fill exact remaining capacity per source
    singleton_total = 0
    for k in source_keys:
        rem_cap = targets[k] - loads[k]
        if rem_cap < 0:
            raise ValueError(f"Source {k} exceeded target {targets[k]} during shared allocation (load={loads[k]})")
        for _ in range(rem_cap):
            plan.append(("singleton", (k,)))
        loads[k] += rem_cap
        singleton_total += rem_cap

    expected_singletons = int(groups["singleton"]["patients"])
    if singleton_total != expected_singletons:
        raise ValueError(f"Singleton allocation mismatch: {singleton_total} != {expected_singletons}")

    for k in source_keys:
        if loads[k] != targets[k]:
            raise ValueError(f"Source {k} load {loads[k]} != target {targets[k]}")

    # Deterministically shuffle slots so hard-negative identities mix across all groups & sources
    perm = rng.permutation(len(plan))
    return [plan[int(i)] for i in perm]


def _make_person_dict(
    master_id: str,
    first_name: str,
    middle_initial: str,
    last_name: str,
    dob: date,
    gender: str,
    phone: str,
    street: str,
    unit: str,
    city: str,
    state: str,
    zipcode: str,
    insurance_id: str,
    email: str,
    pools: SyntheticPools,
    rng: np.random.Generator,
    alt_address_prob: float,
    alt_phone_prob: float,
    household_id: str = "",
    twin_pair_id: str = "",
    lookalike_pair_id: str = "",
) -> dict[str, Any]:
    alt_street = alt_unit = alt_city = alt_state = alt_zip = ""
    if rng.random() < alt_address_prob:
        alt_street, alt_unit, alt_city, alt_state, alt_zip = pools.sample_address(rng)

    alt_phone = pools.sample_phone(rng) if rng.random() < alt_phone_prob else ""

    return {
        "master_patient_id": master_id,
        "first_name": first_name,
        "middle_initial": middle_initial,
        "last_name": last_name,
        "date_of_birth": dob.isoformat(),
        "gender": gender,
        "phone_number": phone,
        "street_address": street,
        "unit": unit,
        "city": city,
        "state": state,
        "zip_code": zipcode,
        "insurance_member_number": insurance_id,
        "email": email,
        "alt_phone_number": alt_phone,
        "alt_street_address": alt_street,
        "alt_unit": alt_unit,
        "alt_city": alt_city,
        "alt_state": alt_state,
        "alt_zip_code": alt_zip,
        "household_id": household_id,
        "twin_pair_id": twin_pair_id,
        "lookalike_pair_id": lookalike_pair_id,
    }


def _assign_cluster_ids(df: pd.DataFrame) -> pd.Series:
    """Compute connected components across household_id, twin_pair_id, and lookalike_pair_id
    so overlapping relationships (e.g., twins inside a family household) share one cluster_id.
    """
    n = len(df)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for col in ("household_id", "twin_pair_id", "lookalike_pair_id"):
        groups: dict[str, list[int]] = defaultdict(list)
        for idx, val in enumerate(df[col].tolist()):
            if val:
                groups[val].append(idx)
        for idxs in groups.values():
            first = idxs[0]
            for other in idxs[1:]:
                union(first, other)

    root_to_cluster: dict[int, str] = {}
    cluster_ids: list[str] = []
    next_cid = 1
    for i in range(n):
        r = find(i)
        if r not in root_to_cluster:
            root_to_cluster[r] = f"CLU_{next_cid:06d}"
            next_cid += 1
        cluster_ids.append(root_to_cluster[r])
    return pd.Series(cluster_ids, index=df.index, dtype="string")


def generate_new_identities(
    count: int,
    start_id_num: int,
    pools: SyntheticPools,
    rng: np.random.Generator,
    alt_address_prob: float = 0.25,
    alt_phone_prob: float = 0.20,
    id_prefix: str = "PAT",
) -> pd.DataFrame:
    """Helper used by Stage 6 extensions to synthesize brand-new independent identities."""
    rows: list[dict[str, Any]] = []
    for offset in range(count):
        pid = f"{id_prefix}_{start_id_num + offset:06d}"
        gender = _sample_gender(rng)
        first = pools.sample_first_name(gender, rng)
        mid = chr(65 + int(rng.integers(0, 26))) if rng.random() < 0.78 else ""
        last = pools.sample_last_name(rng)
        dob = _sample_dob(rng)
        phone = pools.sample_phone(rng)
        street, unit, city, state, zipcode = pools.sample_address(rng)
        ins = pools.sample_insurance(rng)
        email = pools.sample_email(first, last, dob.year, rng)
        rows.append(
            _make_person_dict(
                master_id=pid,
                first_name=first,
                middle_initial=mid,
                last_name=last,
                dob=dob,
                gender=gender,
                phone=phone,
                street=street,
                unit=unit,
                city=city,
                state=state,
                zipcode=zipcode,
                insurance_id=ins,
                email=email,
                pools=pools,
                rng=rng,
                alt_address_prob=alt_address_prob,
                alt_phone_prob=alt_phone_prob,
            )
        )
    df = pd.DataFrame(rows)
    df["cluster_id"] = [f"CLU_EXT_{start_id_num + i:06d}" for i in range(len(df))]
    df["is_twin"] = False
    df["is_family_member"] = False
    df["is_lookalike"] = False
    return df


def generate_master_dataset(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate master_patients.csv (exact master pool) and source_allocation.csv."""
    master_seed = int(cfg["master_seed"])
    rng = get_rng(master_seed, "stage1_master")
    pools = SyntheticPools(master_seed, locale=cfg.get("locale", "en_US"))

    groups = cfg["base_dataset"]["patient_groups"]
    total_identities = sum(int(g["patients"]) for g in groups.values())
    hn = cfg["hard_negatives"]

    alt_addr_p = float(hn["alt_address_prob"])
    alt_phone_p = float(hn["alt_phone_prob"])
    shared_phone_p = float(hn["shared_family_phone_prob"])
    shared_email_p = float(hn["shared_family_email_prob"])
    shared_ins_p = float(hn["shared_family_insurance_prefix_prob"])

    rows: list[dict[str, Any]] = []
    next_pat_num = 1
    next_hh_num = 1
    next_twin_num = 1
    next_look_num = 1

    def next_pid() -> str:
        nonlocal next_pat_num
        pid = f"PAT_{next_pat_num:06d}"
        next_pat_num += 1
        return pid

    # ------------------------------------------------------------------
    # Block 1: Family households that INCLUDE a twin pair
    # Twins carry BOTH household_id AND twin_pair_id without inflating count.
    # ------------------------------------------------------------------
    for _ in range(int(hn["households_with_twins"])):
        n_parents = int(rng.choice([1, 2], p=[0.25, 0.75]))
        n_extra_sibs = int(rng.choice([0, 1], p=[0.65, 0.35]))
        needed = n_parents + 2 + n_extra_sibs
        if len(rows) + needed > total_identities:
            break

        hh_id = f"HH_{next_hh_num:06d}"
        twin_id = f"TWIN_{next_twin_num:06d}"
        hh_num = next_hh_num
        next_hh_num += 1
        next_twin_num += 1

        last_name = pools.sample_last_name(rng)
        street, unit, city, state, zipcode = pools.sample_address(rng)
        home_phone = pools.sample_phone(rng)
        family_email = pools.sample_family_email(last_name, hh_num, rng)
        fam_ins_root = pools.sample_insurance(rng)[:8]

        twin_dob = _sample_dob(rng, min_year=1985, max_year=2021)
        member_idx = 0

        # Parents
        for p_idx in range(n_parents):
            p_gender = "Female" if (p_idx == 0 and n_parents == 2) else ("Male" if n_parents == 2 else _sample_gender(rng))
            p_first = pools.sample_first_name(p_gender, rng)
            p_mid = chr(65 + int(rng.integers(0, 26))) if rng.random() < 0.75 else ""
            age_gap_days = int(rng.integers(22 * 365, 40 * 365))
            p_dob = max(date(1935, 1, 1), twin_dob - timedelta(days=age_gap_days))
            p_phone = home_phone if rng.random() < shared_phone_p else pools.sample_phone(rng)
            p_email = family_email if rng.random() < shared_email_p else pools.sample_email(p_first, last_name, p_dob.year, rng)
            p_ins = (
                pools.sample_family_insurance_member(fam_ins_root, member_idx, rng)
                if rng.random() < shared_ins_p
                else pools.sample_insurance(rng)
            )
            member_idx += 1
            rows.append(
                _make_person_dict(
                    master_id=next_pid(),
                    first_name=p_first,
                    middle_initial=p_mid,
                    last_name=last_name,
                    dob=p_dob,
                    gender=p_gender,
                    phone=p_phone,
                    street=street,
                    unit=unit,
                    city=city,
                    state=state,
                    zipcode=zipcode,
                    insurance_id=p_ins,
                    email=p_email,
                    pools=pools,
                    rng=rng,
                    alt_address_prob=alt_addr_p,
                    alt_phone_prob=alt_phone_p,
                    household_id=hh_id,
                )
            )

        # Twin pair (identical DOB, surname, address; distinct first name & master_patient_id)
        same_sex_twins = rng.random() < 0.65
        t1_gender = _sample_gender(rng)
        t2_gender = t1_gender if same_sex_twins else ("Female" if t1_gender == "Male" else "Male")
        t1_first = pools.sample_first_name(t1_gender, rng)
        t2_first = pools.sample_first_name(t2_gender, rng)
        while t2_first == t1_first:
            t2_first = pools.sample_first_name(t2_gender, rng)

        for t_first, t_gender in ((t1_first, t1_gender), (t2_first, t2_gender)):
            t_mid = chr(65 + int(rng.integers(0, 26))) if rng.random() < 0.75 else ""
            t_phone = home_phone if rng.random() < max(shared_phone_p, 0.85) else pools.sample_phone(rng)
            t_email = family_email if rng.random() < max(shared_email_p, 0.55) else pools.sample_email(t_first, last_name, twin_dob.year, rng)
            t_ins = (
                pools.sample_family_insurance_member(fam_ins_root, member_idx, rng)
                if rng.random() < max(shared_ins_p, 0.80)
                else pools.sample_insurance(rng)
            )
            member_idx += 1
            rows.append(
                _make_person_dict(
                    master_id=next_pid(),
                    first_name=t_first,
                    middle_initial=t_mid,
                    last_name=last_name,
                    dob=twin_dob,
                    gender=t_gender,
                    phone=t_phone,
                    street=street,
                    unit=unit,
                    city=city,
                    state=state,
                    zipcode=zipcode,
                    insurance_id=t_ins,
                    email=t_email,
                    pools=pools,
                    rng=rng,
                    alt_address_prob=alt_addr_p,
                    alt_phone_prob=alt_phone_p,
                    household_id=hh_id,
                    twin_pair_id=twin_id,
                )
            )

        # Optional non-twin sibling in same household
        for _ in range(n_extra_sibs):
            s_gender = _sample_gender(rng)
            s_first = pools.sample_first_name(s_gender, rng)
            while s_first in (t1_first, t2_first):
                s_first = pools.sample_first_name(s_gender, rng)
            s_mid = chr(65 + int(rng.integers(0, 26))) if rng.random() < 0.75 else ""
            offset_days = int(rng.choice([-1, 1])) * int(rng.integers(2 * 365, 6 * 365))
            s_dob = min(date(2022, 12, 31), max(date(1975, 1, 1), twin_dob + timedelta(days=offset_days)))
            s_phone = home_phone if rng.random() < shared_phone_p else pools.sample_phone(rng)
            s_email = family_email if rng.random() < shared_email_p else pools.sample_email(s_first, last_name, s_dob.year, rng)
            s_ins = (
                pools.sample_family_insurance_member(fam_ins_root, member_idx, rng)
                if rng.random() < shared_ins_p
                else pools.sample_insurance(rng)
            )
            member_idx += 1
            rows.append(
                _make_person_dict(
                    master_id=next_pid(),
                    first_name=s_first,
                    middle_initial=s_mid,
                    last_name=last_name,
                    dob=s_dob,
                    gender=s_gender,
                    phone=s_phone,
                    street=street,
                    unit=unit,
                    city=city,
                    state=state,
                    zipcode=zipcode,
                    insurance_id=s_ins,
                    email=s_email,
                    pools=pools,
                    rng=rng,
                    alt_address_prob=alt_addr_p,
                    alt_phone_prob=alt_phone_p,
                    household_id=hh_id,
                )
            )

    # ------------------------------------------------------------------
    # Block 2: Standalone twin pairs (some co-residing, some adult twins living apart)
    # ------------------------------------------------------------------
    for _ in range(int(hn["standalone_twin_pairs"])):
        if len(rows) + 2 > total_identities:
            break
        twin_id = f"TWIN_{next_twin_num:06d}"
        next_twin_num += 1

        co_reside = rng.random() < 0.70
        hh_id = ""
        if co_reside:
            hh_id = f"HH_{next_hh_num:06d}"
            hh_num = next_hh_num
            next_hh_num += 1
        else:
            hh_num = next_twin_num

        last_name = pools.sample_last_name(rng)
        twin_dob = _sample_dob(rng, min_year=1955, max_year=2018)
        street1, unit1, city1, state1, zip1 = pools.sample_address(rng)
        phone1 = pools.sample_phone(rng)
        fam_email = pools.sample_family_email(last_name, hh_num, rng)
        fam_ins_root = pools.sample_insurance(rng)[:8]

        same_sex = rng.random() < 0.65
        g1 = _sample_gender(rng)
        g2 = g1 if same_sex else ("Female" if g1 == "Male" else "Male")
        f1 = pools.sample_first_name(g1, rng)
        f2 = pools.sample_first_name(g2, rng)
        while f2 == f1:
            f2 = pools.sample_first_name(g2, rng)

        for idx_t, (fn, gn) in enumerate(((f1, g1), (f2, g2))):
            if idx_t == 0 or co_reside:
                st, un, ci, sa, zp = street1, unit1, city1, state1, zip1
                ph = phone1 if (idx_t == 0 or rng.random() < shared_phone_p) else pools.sample_phone(rng)
                em = fam_email if rng.random() < shared_email_p else pools.sample_email(fn, last_name, twin_dob.year, rng)
            else:
                st, un, ci, sa, zp = pools.sample_address(rng)
                ph = pools.sample_phone(rng)
                em = pools.sample_email(fn, last_name, twin_dob.year, rng)
            ins = (
                pools.sample_family_insurance_member(fam_ins_root, idx_t, rng)
                if (co_reside and rng.random() < shared_ins_p)
                else pools.sample_insurance(rng)
            )
            mid = chr(65 + int(rng.integers(0, 26))) if rng.random() < 0.75 else ""
            rows.append(
                _make_person_dict(
                    master_id=next_pid(),
                    first_name=fn,
                    middle_initial=mid,
                    last_name=last_name,
                    dob=twin_dob,
                    gender=gn,
                    phone=ph,
                    street=st,
                    unit=un,
                    city=ci,
                    state=sa,
                    zipcode=zp,
                    insurance_id=ins,
                    email=em,
                    pools=pools,
                    rng=rng,
                    alt_address_prob=alt_addr_p,
                    alt_phone_prob=alt_phone_p,
                    household_id=hh_id,
                    twin_pair_id=twin_id,
                )
            )

    # ------------------------------------------------------------------
    # Block 3: Family households WITHOUT twins (2-4 members sharing address/surname)
    # ------------------------------------------------------------------
    for _ in range(int(hn["family_households_no_twins"])):
        n_members = int(rng.choice([2, 3, 4], p=[0.45, 0.35, 0.20]))
        if len(rows) + n_members > total_identities:
            break
        hh_id = f"HH_{next_hh_num:06d}"
        hh_num = next_hh_num
        next_hh_num += 1

        last_name = pools.sample_last_name(rng)
        street, unit, city, state, zipcode = pools.sample_address(rng)
        home_phone = pools.sample_phone(rng)
        family_email = pools.sample_family_email(last_name, hh_num, rng)
        fam_ins_root = pools.sample_insurance(rng)[:8]

        anchor_dob = _sample_dob(rng, min_year=1950, max_year=1998)
        used_firsts: set[str] = set()

        for m_idx in range(n_members):
            gender = _sample_gender(rng)
            fn = pools.sample_first_name(gender, rng)
            while fn in used_firsts:
                fn = pools.sample_first_name(gender, rng)
            used_firsts.add(fn)

            if m_idx == 0:
                dob = anchor_dob
            elif m_idx == 1:
                # Spouse or adult partner within ±7 years
                delta = int(rng.integers(-7 * 365, 7 * 365))
                if delta == 0:
                    delta = 180
                dob = min(date(2004, 12, 31), max(date(1935, 1, 1), anchor_dob + timedelta(days=delta)))
            else:
                # Child born 20-38 years after anchor
                delta = int(rng.integers(20 * 365, 38 * 365))
                dob = min(date(2022, 12, 31), anchor_dob + timedelta(days=delta))

            mid = chr(65 + int(rng.integers(0, 26))) if rng.random() < 0.75 else ""
            phone = home_phone if rng.random() < shared_phone_p else pools.sample_phone(rng)
            email = family_email if rng.random() < shared_email_p else pools.sample_email(fn, last_name, dob.year, rng)
            ins = (
                pools.sample_family_insurance_member(fam_ins_root, m_idx, rng)
                if rng.random() < shared_ins_p
                else pools.sample_insurance(rng)
            )
            rows.append(
                _make_person_dict(
                    master_id=next_pid(),
                    first_name=fn,
                    middle_initial=mid,
                    last_name=last_name,
                    dob=dob,
                    gender=gender,
                    phone=phone,
                    street=street,
                    unit=unit,
                    city=city,
                    state=state,
                    zipcode=zipcode,
                    insurance_id=ins,
                    email=email,
                    pools=pools,
                    rng=rng,
                    alt_address_prob=alt_addr_p,
                    alt_phone_prob=alt_phone_p,
                    household_id=hh_id,
                )
            )

    # ------------------------------------------------------------------
    # Block 4: Lookalike pairs (unrelated patients with similar name & same/near DOB)
    # ------------------------------------------------------------------
    fn_keys = list(FIRST_NAME_LOOKALIKES.keys())
    ln_keys = list(LAST_NAME_LOOKALIKES.keys())

    for _ in range(int(hn["lookalike_pairs"])):
        if len(rows) + 2 > total_identities:
            break
        look_id = f"LOOK_{next_look_num:06d}"
        next_look_num += 1

        gender = _sample_gender(rng)
        # Use dictionary lookalike anchors 50% of the time, random Faker names 50%
        if rng.random() < 0.50:
            f1 = fn_keys[int(rng.integers(0, len(fn_keys)))]
        else:
            f1 = pools.sample_first_name(gender, rng)

        if rng.random() < 0.50:
            l1 = ln_keys[int(rng.integers(0, len(ln_keys)))]
        else:
            l1 = pools.sample_last_name(rng)

        # Mutate first name, last name, or both (or keep exact same name with near DOB)
        variant_mode = int(rng.integers(0, 4))
        if variant_mode == 0:
            f2 = _mutate_name_for_lookalike(f1, FIRST_NAME_LOOKALIKES, rng)
            l2 = l1
        elif variant_mode == 1:
            f2 = f1
            l2 = _mutate_name_for_lookalike(l1, LAST_NAME_LOOKALIKES, rng)
        elif variant_mode == 2:
            f2 = _mutate_name_for_lookalike(f1, FIRST_NAME_LOOKALIKES, rng)
            l2 = _mutate_name_for_lookalike(l1, LAST_NAME_LOOKALIKES, rng)
        else:
            # Exact name collision with identical or ±1-3 day DOB (different people!)
            f2, l2 = f1, l1

        dob1 = _sample_dob(rng, min_year=1940, max_year=2015)
        dob2 = _mutate_dob_for_lookalike(dob1, rng)

        for fn, ln, dob in ((f1, l1, dob1), (f2, l2, dob2)):
            mid = chr(65 + int(rng.integers(0, 26))) if rng.random() < 0.75 else ""
            phone = pools.sample_phone(rng)
            st, un, ci, sa, zp = pools.sample_address(rng)
            ins = pools.sample_insurance(rng)
            em = pools.sample_email(fn, ln, dob.year, rng)
            rows.append(
                _make_person_dict(
                    master_id=next_pid(),
                    first_name=fn,
                    middle_initial=mid,
                    last_name=ln,
                    dob=dob,
                    gender=gender,
                    phone=phone,
                    street=st,
                    unit=un,
                    city=ci,
                    state=sa,
                    zipcode=zp,
                    insurance_id=ins,
                    email=em,
                    pools=pools,
                    rng=rng,
                    alt_address_prob=alt_addr_p,
                    alt_phone_prob=alt_phone_p,
                    lookalike_pair_id=look_id,
                )
            )

    # ------------------------------------------------------------------
    # Block 5: Fill remaining independent identities up to exact total_identities
    # ------------------------------------------------------------------
    remaining = total_identities - len(rows)
    if remaining < 0:
        raise RuntimeError(f"Hard negatives overflowed master pool: {len(rows)} > {total_identities}")

    for _ in range(remaining):
        gender = _sample_gender(rng)
        fn = pools.sample_first_name(gender, rng)
        mid = chr(65 + int(rng.integers(0, 26))) if rng.random() < 0.75 else ""
        ln = pools.sample_last_name(rng)
        dob = _sample_dob(rng)
        phone = pools.sample_phone(rng)
        st, un, ci, sa, zp = pools.sample_address(rng)
        ins = pools.sample_insurance(rng)
        em = pools.sample_email(fn, ln, dob.year, rng)
        rows.append(
            _make_person_dict(
                master_id=next_pid(),
                first_name=fn,
                middle_initial=mid,
                last_name=ln,
                dob=dob,
                gender=gender,
                phone=phone,
                street=st,
                unit=un,
                city=ci,
                state=sa,
                zipcode=zp,
                insurance_id=ins,
                email=em,
                pools=pools,
                rng=rng,
                alt_address_prob=alt_addr_p,
                alt_phone_prob=alt_phone_p,
            )
        )

    assert len(rows) == total_identities, f"Expected {total_identities}, got {len(rows)}"

    master_df = pd.DataFrame(rows)
    master_df["cluster_id"] = _assign_cluster_ids(master_df)
    master_df["is_twin"] = master_df["twin_pair_id"].astype(bool)
    master_df["is_family_member"] = master_df["household_id"].astype(bool)
    master_df["is_lookalike"] = master_df["lookalike_pair_id"].astype(bool)

    # Attach exact balanced source allocation plan
    alloc_plan = build_source_allocation_plan(cfg, rng)
    master_df["patient_group"] = [grp for grp, _ in alloc_plan]
    master_df["num_sources"] = [len(srcs) for _, srcs in alloc_plan]
    master_df["assigned_sources"] = ["|".join(srcs) for _, srcs in alloc_plan]

    # Build expanded allocation table (one row per source record to be generated)
    alloc_rows: list[dict[str, Any]] = []
    for pid, grp, srcs in zip(
        master_df["master_patient_id"].tolist(),
        master_df["patient_group"].tolist(),
        [srcs for _, srcs in alloc_plan],
    ):
        for src_key in srcs:
            alloc_rows.append(
                {
                    "master_patient_id": pid,
                    "patient_group": grp,
                    "source_key": src_key,
                }
            )
    alloc_df = pd.DataFrame(alloc_rows)
    return master_df, alloc_df


def run_stage1(
    config_path: Path | str | None = None,
    scale: float = 1.0,
    output_root: Path | str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute Stage 1 and write master_patients.csv and _internal/source_allocation.csv."""
    cfg = load_config(config_path=config_path, scale=scale, output_root=output_root)
    dataset_dir = Path(cfg["resolved_paths"]["dataset_dir"])
    internal_dir = Path(cfg["resolved_paths"]["internal_dir"])
    dataset_dir.mkdir(parents=True, exist_ok=True)
    internal_dir.mkdir(parents=True, exist_ok=True)

    master_df, alloc_df = generate_master_dataset(cfg)

    master_path = dataset_dir / "master_patients.csv"
    alloc_path = internal_dir / "source_allocation.csv"
    master_df.to_csv(master_path, index=False)
    alloc_df.to_csv(alloc_path, index=False)

    # Stage 1 self-validation summary
    expected_records = int(cfg["base_dataset"]["total_records"])
    assert len(alloc_df) == expected_records, f"Allocation rows {len(alloc_df)} != {expected_records}"
    assert master_df["master_patient_id"].is_unique, "Duplicate master_patient_id detected!"

    src_counts = alloc_df["source_key"].value_counts().to_dict()
    for src_key, src_cfg in cfg["base_dataset"]["sources"].items():
        got = src_counts.get(src_key, 0)
        exp = int(src_cfg["target_records"])
        assert got == exp, f"{src_key}: got {got}, expected {exp}"

    twin_in_family = int((master_df["is_twin"] & master_df["is_family_member"]).sum())
    print(f"[Stage 1] Master identities written : {len(master_df):,} -> {master_path}")
    print(f"[Stage 1] Source allocation written : {len(alloc_df):,} -> {alloc_path}")
    print(f"[Stage 1] Per-source counts         : {src_counts}")
    print(
        f"[Stage 1] Hard negatives            : "
        f"twins={int(master_df['is_twin'].sum()):,} "
        f"(in households={twin_in_family:,}), "
        f"family_members={int(master_df['is_family_member'].sum()):,}, "
        f"lookalikes={int(master_df['is_lookalike'].sum()):,}, "
        f"unique_clusters={master_df['cluster_id'].nunique():,}"
    )
    return master_df, alloc_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Generate master patient pool & allocation plan.")
    parser.add_argument("--config", type=str, default=None, help="Path to generation_config.yaml")
    parser.add_argument("--scale", type=float, default=1.0, help="Dataset scale factor in (0, 1]")
    parser.add_argument("--output-root", type=str, default=None, help="Optional alternate root directory")
    args = parser.parse_args()
    run_stage1(config_path=args.config, scale=args.scale, output_root=args.output_root)


if __name__ == "__main__":
    main()
