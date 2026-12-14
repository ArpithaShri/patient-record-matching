# Track E – Synthetic Patient Dataset: Assumptions, Schemas & Noise Probabilities

> **Data Policy:** 100% synthetic data generated with Python + Faker using deterministic seeds. Zero real patient data is used anywhere.

---

## 1. Dataset Composition & Exact Source Balance

### Baseline Four-Source Dataset (`200,000` records, `131,750` unique master identities)

| Patient Group | Master Patients | Sources / Patient | Total Records |
|---|---:|---:|---:|
| Group A | 10,500 | 2 | 21,000 |
| Group B | 15,750 | 3 | 47,250 |
| Group C | 8,750 | 4 | 35,000 |
| **Shared Pool Subtotal** | **35,000** | **2–4** | **103,250** |
| Singletons | 96,750 | 1 | 96,750 |
| **Baseline Total** | **131,750** | **1–4** | **200,000** |

Exact per-source balancing algorithm (`scripts/generate_master.py`):
- **Group C** (`8,750` × 4): `8,750` records per source.
- **Group A** (`10,500` × 2): Divided evenly across all $\binom{4}{2} = 6$ source pairs (`1,750` patients/pair → `5,250` records per source).
- **Group B** (`15,750` × 3): Divided across all $\binom{4}{3} = 4$ source triples with deterministic remainder balancing (`3,938 / 3,938 / 3,937 / 3,937` → `A: 11,813`, `B: 11,813`, `C: 11,812`, `D: 11,812`).
- **Singletons** (`96,750` × 1): Assigned exact remaining capacity to reach `50,000` per source (`A: 24,187`, `B: 24,187`, `C: 24,188`, `D: 24,188`).
- **Result:** Hospital A = `50,000`, Clinic B = `50,000`, Laboratory C = `50,000`, Pharmacy D = `50,000`.
- Each patient appears at most once per base source system, and row order is deterministically shuffled before assigning sequential `source_record_id`s so IDs never leak entity or family ordering.

### Separate Kickoff Extensions (`+30,000` records → `230,000` combined)

The baseline four-source files (`source_a..d.csv`, `ground_truth.csv`, `master_patients.csv`) are preserved unchanged. Extensions live separately:
- **`source_e.csv` (Telehealth E, `20,000` records):** `70%` (`14,000`) existing master patients (preserving some full family households so shared family emails appear naturally) + `30%` (`6,000`) new synthetic patients (`PAT_EXT_000001`..`PAT_EXT_006000`). Uses a distinct column schema and adds `email_address`.
- **`late_batch.csv` (`10,000` records, dates `2026-01-01` to `2026-06-30`):** `75%` (`7,500`) existing patients across Sources A–E (with temporal address/phone drift) + `25%` (`2,500`) brand-new synthetic patients (`PAT_EXT_006001`..`PAT_EXT_008500`). Designed for incremental ingestion without rebuilding the baseline dataset.

---

## 2. Source System Format Conventions

| Field | Hospital A (`source_a.csv`) | Clinic B (`source_b.csv`) | Laboratory C (`source_c.csv`) | Pharmacy D (`source_d.csv`) | Telehealth E (`source_e.csv`) |
|---|---|---|---|---|---|
| Record ID | `HOSP_A_000001` | `CLIN_B_000001` | `LAB_C_000001` | `PHRM_D_000001` | `TELE_E_000001` |
| Name | `LAST, FIRST M` | `First [M.] Last` | `FIRST [M] LAST` | `Last, First` | `full_name`: `First [M.] Last` |
| DOB | `YYYY-MM-DD` | `MM/DD/YYYY` | `YYYYMMDD` | `DD-MMM-YYYY` | `dob`: `YYYY-MM-DD` |
| Gender | `Male` / `Female` / `Non-Binary` | `M` / `F` / `X` | `MALE` / `FEMALE` / `OTHER` | `1` = Male, `2` = Female, `9` = Non-Binary / Other (NCPDP) | `sex`: lowercase (`male`/`female`/`non-binary` or `m`/`f`/`nb`) |
| Phone | `(XXX) XXX-XXXX` | `XXX-XXX-XXXX` | `XXXXXXXXXX` | `XXX.XXX.XXXX` | `contact_phone`: `+1-XXX-XXX-XXXX` |
| Address | Full street + unit + City, ST ZIP | Abbreviated street + `#unit` | UPPERCASE compact HL7 | Abbreviated street (drops unit) | `residential_address`: `Street (Unit), City, ST ZIP` |
| Partial Insurance | `PREFIX-XXXX-****` | `****XXXX` | `PR-XXXXXX` | `***XXXX-XX` | `insurance_partial_id`: `PREFIX****XXXX` |
| Record Date | `YYYY-MM-DD` (`2022–2025`) | `MM/DD/YYYY` (`2022–2025`) | `YYYYMMDD` (`2022–2025`) | `DD-MMM-YYYY` (`2022–2025`) | `visit_timestamp`: ISO-8601 UTC (`2023–2025`) |
| Extra Field | — | — | — | — | `email_address` (missing ~16%, shared across families) |

---

## 3. Non-Uniform Per-Record Noise Probabilities

Noise tiers are drawn **independently per source record** (NOT per patient), allowing the same patient to have a clean record in one system and a heavily corrupted record in another (~80.4% of multi-source patients have mixed noise tiers across systems).

| Noise Tier | Target Share | Observed (200K Base) |
|---|---:|---:|
| **Clean** | 45.0% | 44.86% |
| **Moderate** | 38.0% | 38.05% |
| **Heavy** | 17.0% | 17.09% |

### Per-Tier Field Perturbation Probabilities (`config/generation_config.yaml`)

| Perturbation Type | Clean | Moderate | Heavy | Notes |
|---|---:|---:|---:|---|
| Name typo (QWERTY sub / transpose / del / dup) | 0.00 | 0.18 | 0.45 | Applied to first or last name |
| Swapped first & last name | 0.00 | 0.05 | 0.24 | Swaps canonical first/last before formatting |
| Nickname or first-name abbreviation | 0.00 | 0.24 | 0.38 | Curated 80+ nickname dictionary or initial/prefix |
| DOB format drift | 0.00 | 0.16 | 0.35 | Overrides source default with alternate date format |
| DOB date-entry error | 0.00 | 0.06 | 0.28 | `_perturb_dob`: month/day swap (if day ≤ 12), ±1–2d, ±1m, ±1y, or **±10y decade-digit typo** (e.g., `1940` → `1930`) |
| Phone format drift | 0.00 | 0.20 | 0.35 | Overrides source default phone delimiter/E.164 |
| Phone typo or alternate/old phone | 0.00 | 0.18 | 0.38 | Uses historical `alt_phone` or digit typo/transpose |
| Old or modified address | 0.00 | 0.28 | 0.55 | Historical `alt_address`, street/ZIP typo, or dropped unit |
| Partial insurance inconsistency / OCR typo | 0.00 | 0.24 | 0.50 | Alternate mask, extra truncation, or OCR (`0↔O`, `1↔I`, `5↔S`, `8↔B`) |
| Missing `phone_number` | 0.00 | 0.08 | 0.22 | Effective base missing rate: ~6.8% |
| Missing `address` | 0.00 | 0.06 | 0.18 | Effective base missing rate: ~5.3% |
| Missing `insurance_member_number` | 0.00 | 0.10 | 0.25 | Effective base missing rate: ~8.1% |
| Missing `gender` | 0.00 | 0.04 | 0.14 | Effective base missing rate: ~3.9% |
| Missing `date_of_birth` | 0.00 | 0.01 | 0.05 | Effective base missing rate: ~1.2% |
| Source E missing `email_address` | 0.08 | 0.18 | 0.35 | Effective Source E missing rate: ~16.2% |
| Source E `email_address` typo | 0.00 | 0.12 | 0.30 | Local-part typo or domain slip |
| Late-batch temporal drift (existing patients) | — | — | — | Additional `+25%` address drift, `+20%` phone drift |

---

## 4. Difficult Non-Matching Cases (Hard Negatives)

Embedded directly inside the `131,750` master pool so counts never inflate:
- **Twins (`3,000` identities / `1,500` pairs):**
  - `1,000` pairs (`2,000` twins) belong to multi-member family households (`household_id` **and** `twin_pair_id` both populated alongside parents and optional non-twin siblings).
  - `500` standalone twin pairs (`70%` co-residing with `household_id`, `30%` adult twins living apart).
  - Twins share exact DOB, surname, and (when co-residing) address, phone (`85%`), insurance family prefix (`80%`), and household email (`55%`), while remaining strictly distinct `master_patient_id`s with distinct first names.
- **Family members (`9,697` total identities across households):** Share surname, address, home phone (`72%`), family email (`42%`), and insurance family prefix (`65%`) with realistic parent/spouse/child DOB gaps.
- **Lookalikes (`4,000` identities / `2,000` pairs):** Unrelated patients with confusable names (phonetic/spelling dictionary variants or 1-edit-distance names) and identical (`50%`), month/day-transposed (`25%`), or ±1–3 day (`25%`) DOBs, but independent addresses, phones, emails, insurance IDs, and `master_patient_id`s.

---

## 5. Ground-Truth Separation & Evaluation Split Policy

- **Zero leakage in model inputs:** `master_patient_id`, `cluster_id`, `household_id`, `twin_pair_id`, `lookalike_pair_id`, and `noise_tier` are strictly excluded from all source CSVs (`source_a..e.csv`, `late_batch.csv`) and all split `records.csv` files.
- **Cluster- & entity-aware splitting (`scripts/split_dataset.py`, seed `20260499`):** Connected components across `household_id`, `twin_pair_id`, and `lookalike_pair_id` are assigned to `cluster_id` via Union-Find. All records for a `master_patient_id` *and* its related hard-negative cluster stay together in one split:
  - **Train:** `139,978` records (`dataset/splits/train/`)
  - **Dev:** `20,011` records (`dataset/splits/dev/`) + `dev_pairs.csv` (`29,108` labeled pairs: `10,976` matches, `335` twin hard negatives, `460` lookalike hard negatives, `2,337` family hard negatives, `15,000` random negatives)
  - **Sealed Test:** `40,011` model-facing records in `dataset/splits/test/records.csv`; sealed ground truth isolated in `dataset/splits/test_sealed/ground_truth.csv` (never accessible to the matching model until final evaluation).
- **Determinism & Integrity:** Master seed `20260401`, split seed `20260499`, and SHA-256 checksums are committed in `config/generation_config.yaml` and `dataset/splits/split_manifest.json`.
