# DATA.md – Track E Patient Record Matching Dataset

## 1. Data Source, Licence & Generation Method

- **Data Type:** 100% synthetic patient records. **No real patient data or Protected Health Information (PHI)** is used anywhere in this repository.
- **Generation Method:** Programmatically generated in Python using [`Faker`](https://faker.readthedocs.io/) (`en_US` locale, MIT License), `NumPy` (PCG64 PRNG), and `pandas` via a deterministic, modular six-stage pipeline configured in [config/generation_config.yaml](config/generation_config.yaml):
  1. **Master Identity & Allocation (`scripts/generate_master.py`):** Synthesizes `131,750` canonical fictional identities, embeds overlapping hard-negative relationships (twins inside family households, standalone twins, non-twin family households, and lookalike pairs) without inflating counts, and builds an exact source-balanced allocation plan.
  2. **Source Rendering & Noise Injection (`scripts/generate_sources.py`, `scripts/inject_noise.py`):** Renders four independent healthcare feeds with distinct formatting conventions and assigns non-uniform noise tiers (**clean / moderate / heavy**) independently **per source record** (not per patient), then shuffles rows per source before issuing sequential `source_record_id`s.
  3. **Ground Truth (`scripts/generate_ground_truth.py`):** Emits the separated mapping `source_record_id -> master_patient_id` (`dataset/ground_truth.csv`).
  4. **Validation (`scripts/validate_dataset.py`):** Verifies record counts, ID uniqueness, exact overlap counts, noise distributions, hard-negative integrity, and zero ground-truth leakage.
  5. **Evaluation Split (`scripts/split_dataset.py`):** Performs an entity- and relationship-cluster-aware stratified split prior to any modeling.
  6. **Kickoff Extensions (`scripts/generate_kickoff_extensions.py`):** Generates a fifth source system (`source_e.csv`) and a later incremental drop (`late_batch.csv`) separately without modifying the baseline four-source dataset.
- **Reproducibility:** Fixed seeds are committed in [config/generation_config.yaml](config/generation_config.yaml) (`master_seed: 20260401`, `evaluation_split.seed: 20260499`). Byte-for-byte determinism across independent runs is verified by `tests/test_pipeline.py`.
- **Licence:** Synthetic dataset created for the ValueHealth AI Hackathon – Track E. Contains zero real-world personal data and may be freely used, regenerated, and shared under the repository's open/MIT-compatible terms.

---

## 2. Dataset Size & Composition

### Baseline Four-Source Dataset (`200,000` records, `131,750` unique master identities)

| Patient Group | Master Identities | Source Systems / Patient | Records |
|---|---:|---:|---:|
| Group A | 10,500 | 2 | 21,000 |
| Group B | 15,750 | 3 | 47,250 |
| Group C | 8,750 | 4 | 35,000 |
| **Shared Pool Subtotal** | **35,000** | **2–4** | **103,250** |
| Singletons | 96,750 | 1 | 96,750 |
| **Baseline Total** | **131,750** | **1–4** | **200,000** |

### Separate Kickoff Extensions (`+30,000` records → `230,000` combined, `140,250` unique identities)

| File | Description | Records | Approx. Size | Ground Truth File |
|---|---|---:|---:|---|
| `dataset/source_a.csv` | Hospital A (baseline, `2022–2025`) | 50,000 | 7.0 MB | `dataset/ground_truth.csv` |
| `dataset/source_b.csv` | Clinic B (baseline, `2022–2025`) | 50,000 | 6.0 MB | `dataset/ground_truth.csv` |
| `dataset/source_c.csv` | Laboratory C (baseline, `2022–2025`) | 50,000 | 6.0 MB | `dataset/ground_truth.csv` |
| `dataset/source_d.csv` | Pharmacy D (baseline, `2022–2025`) | 50,000 | 6.3 MB | `dataset/ground_truth.csv` |
| `dataset/source_e.csv` | Telehealth E (5th system, distinct schema + `email_address`, `2023–2025`; 70% existing / 30% new) | 20,000 | 3.4 MB | `dataset/extensions/ground_truth_source_e.csv` |
| `dataset/late_batch.csv` | Incremental late drop (`2026-01-01`..`2026-06-30`, Sources A–E; 75% existing with temporal drift / 25% new) | 10,000 | 1.4 MB | `dataset/extensions/ground_truth_late_batch.csv` |
| **Combined Total** | **Baseline (200K) + Extensions (30K)** | **230,000** | **~30.1 MB** | Separated per stage |

Internal registry files (`dataset/master_patients.csv`, `dataset/extensions/extension_master_patients.csv`, `dataset/_internal/*`) are strictly for dataset generation and audit and must never be fed into matching models.

---

## 3. Fields & Source Formatting Conventions

### Baseline Sources (`source_a.csv` – `source_d.csv`)

Every baseline source record shares the same **9 column names** across Sources A–D (while each source applies distinct value formats and conventions) and never includes `master_patient_id`, `cluster_id`, relationship IDs, or `noise_tier`:

| Column | Description | Hospital A (`source_a`) | Clinic B (`source_b`) | Laboratory C (`source_c`) | Pharmacy D (`source_d`) |
|---|---|---|---|---|---|
| `source_record_id` | Globally unique record identifier | `HOSP_A_000001` | `CLIN_B_000001` | `LAB_C_000001` | `PHRM_D_000001` |
| `patient_name` | Patient full name | `LAST, FIRST M` | `First [M.] Last` | `FIRST [M] LAST` (ALL CAPS) | `Last, First` |
| `date_of_birth` | Date of birth | `YYYY-MM-DD` | `MM/DD/YYYY` | `YYYYMMDD` | `DD-MMM-YYYY` |
| `gender` | Recorded gender / sex code | `Male` / `Female` / `Non-Binary` | `M` / `F` / `X` | `MALE` / `FEMALE` / `OTHER` | `1` = Male, `2` = Female, `9` = Non-Binary / Other (NCPDP numeric) |
| `phone_number` | Contact telephone number | `(XXX) XXX-XXXX` | `XXX-XXX-XXXX` | `XXXXXXXXXX` | `XXX.XXX.XXXX` |
| `address` | Street, optional unit, city, state, ZIP | Full street + unit + City, ST ZIP | Abbreviated street (`St`, `Ave`) + `#unit` | UPPERCASE compact HL7 style | Abbreviated street (unit omitted) |
| `insurance_member_number` | Partial/masked insurance member ID | `PREFIX-XXXX-****` | `****XXXX` | `PR-XXXXXX` | `***XXXX-XX` |
| `source_system` | Originating source system name | `Hospital A` | `Clinic B` | `Laboratory C` | `Pharmacy D` |
| `record_date` | Encounter / record capture date | `YYYY-MM-DD` | `MM/DD/YYYY` | `YYYYMMDD` | `DD-MMM-YYYY` |

**Gender Code Mapping Reference:**
- **Hospital A (`source_a.csv`):** `Male`, `Female`, `Non-Binary`
- **Clinic B (`source_b.csv`):** `M` (Male), `F` (Female), `X` (Non-Binary)
- **Laboratory C (`source_c.csv`):** `MALE`, `FEMALE`, `OTHER` (Non-Binary)
- **Pharmacy D (`source_d.csv`):** NCPDP numeric codes — **`1` = Male**, **`2` = Female**, **`9` = Non-Binary / Other / Unknown**
- **Telehealth E (`source_e.csv`):** lowercase labels (`male`, `female`, `non-binary`) or shorthand (`m`, `f`, `nb`)

*(Note: Under moderate and heavy noise tiers, any source may also contain empty strings `""` for missing gender, as well as cross-system format drift on `date_of_birth` and `phone_number`.)*

### Fifth Source System (`source_e.csv` – Telehealth E)

Uses a distinct **10-column** schema with renamed fields, ISO-8601 UTC timestamps, and one additional field (`email_address`):

`source_record_id`, `full_name`, `dob`, `sex`, `contact_phone`, `residential_address`, `insurance_partial_id`, `source_system`, `visit_timestamp`, `email_address`

- `email_address` is **not a unique identifier**: it is missing in **16.2%** of Source E records and shared across family household members (**414** shared-email rows in `source_e.csv`), with occasional typos under moderate/heavy noise.

### Incremental Late Batch (`late_batch.csv`)

Contains **10 columns** (`source_record_id`, `patient_name`, `date_of_birth`, `gender`, `phone_number`, `address`, `insurance_member_number`, `source_system`, `record_date`, `email_address`) spanning Sources A–E (`LATE_<PREFIX>_XXXXXX`), preserving each source's field formatting while populating `email_address` for Telehealth E rows.

### Ground Truth Files (`dataset/ground_truth.csv`, `dataset/extensions/ground_truth_*.csv`)

Strictly **2 columns** kept separate from all model inputs:
- `source_record_id`
- `master_patient_id` (`PAT_000001`–`PAT_131750` for baseline; `PAT_EXT_000001`–`PAT_EXT_008500` for new patients introduced in extensions)

---

## 4. Known Gaps, Noise & Limitations

### Intentional Data Quality Challenges (Simulated Real-World Gaps)

1. **Per-Record Tiered Noise Mixture:** Assigned independently per record (`44.86%` clean, `38.05%` moderate, `17.09%` heavy), so `80.37%` of multi-source patients have mixed corruption levels across systems. Includes QWERTY typos, adjacent transpositions, swapped first/last names, nicknames/abbreviations, DOB format drift & intentional DOB date-entry errors (`scripts/inject_noise.py:_perturb_dob`: month/day swaps when day ≤ 12, ±1–2 days, ±1 month, ±1 year, and **±10-year decade-digit typos** such as `1940-12-23` → `19301223`, logged as `dob_error` in `dataset/_internal/base_record_links.csv`), phone format/digit typos, historical addresses & phones, dropped unit numbers, ZIP typos, and inconsistent/OCR-corrupted partial insurance numbers. (Full probability table in [docs/ASSUMPTIONS_AND_NOISE.md](docs/ASSUMPTIONS_AND_NOISE.md).)
2. **Observed Field Missingness (Baseline 200K):**
   - `date_of_birth`: ~`1.2%`
   - `gender`: ~`3.9%`
   - `address`: ~`5.3%`
   - `phone_number`: ~`6.8%`
   - `insurance_member_number`: ~`8.1%`
   - `email_address` (`source_e.csv` only): `16.2%`
3. **Difficult Non-Matching Cases (Hard Negatives):**
   - **Twins (`3,000` identities / `1,500` pairs):** Identical surname and DOB, distinct first names and `master_patient_id`s; `2,700` twins reside inside family households alongside parents/siblings.
   - **Family households (`9,697` identities):** Shared surname, address, and frequently shared home phone, family email, and insurance subscriber prefix.
   - **Lookalikes (`4,000` identities / `2,000` pairs):** Unrelated individuals with 1–2 edit-distance or phonetic spelling-variant names and identical or near-identical (±1–3 days / transposed) DOBs.
4. **Temporal Drift in `late_batch.csv`:** Existing patients returning in 2026 experience additional address (`+25%`) and phone (`+20%`) drift relative to earlier 2022–2025 snapshots.

### Structural & Domain Limitations of the Synthetic Generator

- **US / English-only demographics (`en_US`):** Names, phone numbers (10-digit NANP), and street/state/ZIP formats reflect US conventions only; non-Latin scripts, diacritics, and multi-surname conventions (e.g., hyphenated or Hispanic double surnames) are not modeled.
- **No within-source duplicates in baseline A–D:** Each baseline patient appears at most once per base source system (`source_a..d.csv`). Repeat visits within the same source system occur only via `late_batch.csv`.
- **No explicit legal surname changes:** Maiden-to-married surname changes are not separately modeled beyond general name variation/noise.
- **No clinical or encounter payload:** Clinical attributes (diagnoses, labs, medications, provider NPIs, facility locations) are out of scope; matching relies strictly on demographic and partial insurance identifiers (plus optional email in Source E).
- **Synthetic insurance IDs:** Member numbers use synthetic 4-character payer prefixes + 8 digits without real payer check digits or Luhn rules.

---

## 5. How the Sealed Test Set Was Split

The evaluation split was generated **before any modeling or tuning** using [scripts/split_dataset.py](scripts/split_dataset.py) with committed seed **`20260499`** strictly on the original **`200,000`-record baseline four-source dataset** (`batch_id = 'baseline_4source'`).

> **Baseline vs. Extension Split Boundary:** Only the original `200,000` baseline records receive `train`, `dev`, or `test` split assignments (both in `dataset/splits/` and in PostgreSQL `matching.split_records` / `eval.ground_truth_mappings`). **Source E (`20,000`)** and **`late_batch` (`10,000`)** intentionally remain outside those baseline splits (`split_name IS NULL`) unless a separate extension evaluation split is deliberately introduced later.

### Leakage-Prevention Method

1. **Relationship-Cluster Grouping (Union-Find):** Every `master_patient_id` is grouped into a connected component `cluster_id` across `household_id`, `twin_pair_id`, and `lookalike_pair_id`.
2. **All-or-Nothing Cluster Assignment:** Splitting operates strictly at the `cluster_id` level so:
   - All records belonging to the same `master_patient_id` remain in **one** split (**`0` entity leakage**).
   - All related twins, family household members, and lookalike pairs remain together in **one** split (**`0` cluster leakage**).
3. **Stratified Allocation:** Clusters are stratified across hard-negative categories (`hn_twin_household`, `hn_twin_standalone`, `hn_family`, `hn_lookalike`) and independent appearance groups (`group_a`, `group_b`, `group_c`, `singleton`), targeting `10%` Dev (`~20,000` records), `20%` Sealed Test (`~40,000` records), and `70%` Train (`~140,000` records).

### Split Sizes & Artifacts

| Split | Records | Master Identities | Clusters | Model Input Path | Ground Truth Path |
|---|---:|---:|---:|---|---|
| **Train** | 139,978 | 92,203 | 86,124 | `dataset/splits/train/records.csv` | `dataset/splits/train/ground_truth.csv` |
| **Dev** | 20,011 | 13,201 | 12,324 | `dataset/splits/dev/records.csv` | `dataset/splits/dev/ground_truth.csv` + `dev_pairs.csv` |
| **Sealed Test** | 40,011 | 26,346 | 24,605 | `dataset/splits/test/records.csv` | `dataset/splits/test_sealed/ground_truth.csv` *(isolated)* |
| **Total** | **200,000** | **131,750** | **123,053** | — | — |

- **Development Evaluation Pairs (`dataset/splits/dev/dev_pairs.csv`, `29,108` pairs):**
  - Positive matches (`label=1`): `10,976` (`match`)
  - Difficult non-matches (`label=0`): `335` (`hard_negative_twin`), `460` (`hard_negative_lookalike`), `2,337` (`hard_negative_family`)
  - Random non-matches (`label=0`): `15,000` (`random_negative`)
- **Test Sealing & Integrity Verification:**
  - `dataset/splits/test/` contains **only** `records.csv` (9 model-facing columns, zero IDs or labels).
  - Test ground truth is stored separately in `dataset/splits/test_sealed/ground_truth.csv` alongside `README_SEALED_EVALUATION_ONLY.txt` and must remain inaccessible to the matching pipeline until final evaluation.
  - Committed SHA-256 checksums and exact split metadata are recorded in [dataset/splits/split_manifest.json](dataset/splits/split_manifest.json):
    - `test_records` (`dataset/splits/test/records.csv`): `2df5c019b101ed162ecd3d8d14d1b0bd775949dd7b9fc850eb71f22d765cab9e`
    - `test_ground_truth` (`dataset/splits/test_sealed/ground_truth.csv`): `d70aa0285851e1acd6cbb85f305837274c2ad33cb3dfb0e3efa46e2b74730e6b`
  - Zero entity/cluster leakage and sealed-directory isolation are continuously enforced by `python -m scripts.validate_dataset --check-splits` and `pytest`.
