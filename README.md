# Track E – Patient Record Matching: Synthetic Dataset & PostgreSQL Data Layer

Reproducible, modular Python pipeline for the ValueHealth AI Hackathon – Track E:
- **Synthetic Dataset Generator:** `200,000`-record baseline across four independent healthcare source systems plus separate kickoff extensions (**Source E** `20,000` + **Late Batch** `10,000` = `230,000` combined records), with entity- & cluster-isolated `train`/`dev`/`sealed test` splits.
- **Portable Local PostgreSQL Database Layer:** Three-schema architecture (`raw`, `matching`, `eval`), strict role-based access control (RBAC) isolating evaluation ground truth from matching pipelines, atomic staging-table CSV loading with consistency checks, and automated validation.

- **Standalone Pairwise F1 Evaluator (`evaluation/`):** Exact $O(N)$ pairwise precision, recall, F1, TP/FP/FN reporting with separate development and sealed-test entrypoints strictly enforcing PostgreSQL `EVAL_DB_USER` isolation.

---

## Pairwise F1 Evaluation (`evaluation/`)

See [docs/EVALUATION.md](docs/EVALUATION.md) for full usage, Python API, and input format contracts.

```powershell
# Development split evaluation (from PostgreSQL matching run or CSV)
python -m evaluation.cli --split dev --run-id <run_id> --dev-pair-diagnostics
python -m evaluation.cli --split dev --predictions-csv path/to/preds.csv --gt-source csv

# Sealed test evaluation (PostgreSQL EVAL_DB_USER only; aggregate metrics only)
python -m evaluation.cli --split sealed_test --run-id <run_id> --confirm-sealed-eval
```

---

## PostgreSQL Setup (Fresh Windows Machine — No Docker)

### 1. Prerequisites
- **Windows** with a local **PostgreSQL 13+** installation (tested on PostgreSQL 18.3; no custom PostgreSQL extensions or `psql` on `PATH` required).
- **Python 3.10+** installed.
- **PostgreSQL Windows service running** (e.g., `postgresql-x64-18` in `services.msc`, or from an elevated PowerShell: `Start-Service postgresql-x64-18`).
- **Required PostgreSQL privileges for your setup user (`PGUSER` in `.env`):**
  - `LOGIN`, `CREATEDB`, and `CREATEROLE`.
  - The default Windows installer `postgres` user already has these permissions.
  - Alternatively, any least-privilege local admin role created with `CREATE ROLE dev_admin LOGIN CREATEDB CREATEROLE PASSWORD '...';` works (**superuser is not required**).
  - Bulk loading uses client-side `COPY ... FROM STDIN`, so the PostgreSQL server does **not** need OS permissions to read your local repository directory.

### 2. Clone, Install Dependencies & Configure `.env`

```powershell
# Install Python dependencies (includes psycopg2-binary and python-dotenv)
python -m pip install -r requirements.txt

# Create your local .env from the committed template (NEVER commit .env)
Copy-Item .env.example .env
```

Edit `.env` with your local PostgreSQL host/port/database, your setup user password (`PGPASSWORD`), and local passwords for the two restricted roles (`MATCHING_DB_PASSWORD` and `EVAL_DB_PASSWORD`).

### 3. One-Command Database Setup, Loading & Validation

```powershell
python -m db.setup_all
```

This single command automatically:
1. Creates the database specified in `PGDATABASE` if it does not exist.
2. Applies ordered SQL migrations in `db/migrations/` (tracked in `public.schema_migrations`).
3. Provisions strict non-superuser RBAC roles (`MATCHING_DB_USER` and `EVAL_DB_USER`, both with `NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS` and zero admin group memberships).
4. Loads all `230,000` source records, `200,000` baseline split assignments (`train`/`dev`/`test`), and `29,108` labeled `dev_pairs` atomically via temporary staging tables + `COPY FROM STDIN` + existing-row consistency verification:
   - **Team / Unsealed Mode (default when cloning from Git without `dataset/ground_truth.csv`, `dataset/master_patients.csv`, or `dataset/extensions/`):** Loads only non-sealed train (`139,978`) + dev (`20,011`) = `159,989` ground-truth rows and skips extension ground truth (`0` sealed test labels and `0` indirect sealed-test patient IDs in the database).
   - **Full Evaluation Mode (when `dataset/master_patients.csv`, `dataset/ground_truth.csv`, and `dataset/extensions/` exist locally):** Also loads canonical baseline + extension master identities (`140,250`), extension ground truth (`30,000`), and the `40,011` sealed test rows (`is_sealed = TRUE`).
5. Runs `db.validate_db` to verify counts, foreign keys, zero entity/cluster leakage, canonical pair ordering, chronology, and live RBAC denial of `eval.*` for the matching role.

### Optional: Modular Stage-by-Stage Commands

```powershell
# Initialize database, migrations, and RBAC only
python -m db.init_db

# Load individual stages idempotently (safe to rerun; verifies existing rows match incoming CSVs)
python -m db.load_data --stage baseline
python -m db.load_data --stage source_e
python -m db.load_data --stage late_batch

# Validate database integrity and live RBAC isolation
python -m db.validate_db
```

### Database Schema & RBAC Overview

| Schema | Purpose | `MATCHING_DB_USER` (`track_e_matcher`) | `EVAL_DB_USER` (`track_e_evaluator`) |
|---|---|---|---|
| `raw` | Source records (`230,000`), source catalog, batch metadata, convenience views (`v_baseline_records`, `v_source_e_records`, `v_late_batch_records`). Zero ground-truth columns. | `SELECT` only | `SELECT` only |
| `matching` | Baseline `split_records` (`200,000` rows — baseline only), plus downstream prediction target tables (`predicted_entities`, `record_entity_assignments`). | `SELECT` on `split_records`; `SELECT/INSERT/UPDATE/DELETE` on prediction tables | `SELECT` only |
| `review` | Durable review queue (`review.review_queue`) and immutable audit log (`review.review_decision_audit`) created by migration `006`. | `SELECT, INSERT, UPDATE` on `review_queue`; `SELECT, INSERT` on `review_decision_audit` | `SELECT` only |
| `eval` | Master identities (`140,250`), ground-truth mappings (`230,000`), `dev_pairs` (`29,108`), and views (`v_train_ground_truth`, `v_dev_ground_truth`, `v_sealed_test_ground_truth`). | **DENIED (`permission denied`)** | `SELECT` only (read-only) |

> **Baseline vs. Extension Splits:** Only the original `200,000` baseline records (`batch_id = 'baseline_4source'`) receive `train`/`dev`/`test` split assignments in `matching.split_records` and `eval.ground_truth_mappings`. Source E (`20,000`) and `late_batch` (`10,000`) intentionally remain outside baseline splits (`split_name IS NULL`) unless a separate extension split is deliberately introduced.

---

## Reproducing the Synthetic CSV Dataset (Optional — CSVs Already Generated)

Existing CSVs under `dataset/` are ready to load directly into PostgreSQL. If you ever need to regenerate the synthetic dataset from scratch:

```powershell
python -m scripts.generate_master
python -m scripts.generate_sources
python -m scripts.generate_ground_truth
python -m scripts.validate_dataset
python -m scripts.split_dataset
python -m scripts.validate_dataset --check-splits
python -m scripts.generate_kickoff_extensions
python -m scripts.validate_dataset --check-splits --check-extensions
python -m scripts.verify_incremental_batch
pytest -v
```

Use `--scale 0.05 --output-root <temp_dir>` on any generator script for a fast 10,000-record smoke test.

## Key Files

- [DATA.md](DATA.md) — Data source, licence, size, fields, known gaps, and sealed test split documentation.
- [docs/ASSUMPTIONS_AND_NOISE.md](docs/ASSUMPTIONS_AND_NOISE.md) — Full assumptions, formatting rules, and noise probability tables.
- [config/generation_config.yaml](config/generation_config.yaml) — Deterministic seeds, counts, noise tiers, splits, and extensions.
- [.env.example](.env.example) — Portable PostgreSQL credential template.
- `db/migrations/` — Ordered standard PostgreSQL SQL schema, constraint, index, and view migrations.
- `db/` — Python modules for connection (`connection.py`), initialization & RBAC (`init_db.py`), idempotent staging-table loader (`load_data.py`), validator (`validate_db.py`), and single-command runner (`setup_all.py`).

---

## PatientGraph AI API and matching integration

This checkout adds a modular FastAPI service named **PatientGraph AI** with interactive Swagger UI at `/docs`. Its API provides health, build metadata, read-only matching, and an authenticated development human-review queue. See [docs/api.md](docs/api.md), [docs/architecture.md](docs/architecture.md), and [docs/runbook.md](docs/runbook.md).

### Problem and solution

Healthcare source systems can contain multiple records for one person, with spelling, formatting, missing-field, and source-system variation. This repository provides deterministic synthetic data, normalization (`normalise.py`), five-strategy blocking (`blocking.py`), 34 pairwise similarity features (`features.py`), trained ML classifiers (`classifier.py`, `scripts/train_matcher.py`), safety-aware incremental entity linking (`entity_index.py`, `incremental_linker.py`), error analysis & threshold calibration (`evaluation/`), PostgreSQL ingestion/review/entity schemas (`db/migrations/`), and an integrated FastAPI service (`api/`). The API defaults to `MATCHER_MODE=stub` for quick development demos and runs real ML + PostgreSQL + incremental linking when `MATCHER_MODE=ml` and `REVIEW_REPOSITORY_MODE=postgres` are configured.

### Technology and supported runtime

Python 3.14.8 is verified with the pinned runtime/data/database/test dependencies in `requirements.txt`. FastAPI/Pydantic provide the API and settings, Uvicorn serves it, pandas/NumPy support data and evaluation, RapidFuzz/Jellyfish support teammate features, and psycopg supports PostgreSQL. Python 3.11/3.12 and other operating systems are not yet verified against this exact lock set.

### Quick start

```powershell
python --version  # verify this reports Python 3.14.8
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m uvicorn api.main:app --reload
```

Browse `http://127.0.0.1:8000/docs`. With no `DATABASE_URL`, `/health` reports development mode and does not claim a database connection. If `DATABASE_URL` is configured, health checks actual connectivity; `DATABASE_REQUIRED=true` makes database failure return `503`.

### API and review queue

Endpoints: `GET /health`, `GET /version`, `POST /match`, `POST /link-batch`, `GET /review-queue`, `GET /review-queue/{review_id}`, `POST /review-queue/{review_id}/decision`, `POST /reviews/reconcile`, `GET /entities`, `GET /entities/{entity_id}`, and `GET /evaluation/summary`. Review and reconciliation routes require `X-Review-API-Key`. `REVIEW_REPOSITORY_MODE` supports `memory`/`inmemory` (development only) and `postgres` (`PostgresReviewRepository` backed by `review.review_queue` and `review.review_decision_audit` from migration `006`). Approving or rejecting a review reconciles `IncrementalLinker` and `EntityIndex` state idempotently without overriding hard safety checks. Full examples and error codes are in [docs/api.md](docs/api.md).

### Pipeline architecture & technology stack

1. **Normalization (`normalise.py`)**: Cleans names, parses configurable/ambiguous DOBs cleanly without guessing, extracts phone digits, normalizes addresses, and detects partial/masked insurance identifiers.
2. **Blocking (`blocking.py`)**: Multi-pass candidate generation across 5 strategies (`phonetic_surname_birth_year`, `dob_first_initial`, `phone_last_7`, `name_trigram` with `max_trigram_df=500`, and `sorted_name_tokens`).
3. **Feature Engineering (`features.py`)**: Extracts the canonical 34 numeric pairwise similarity and missingness/conflict indicators without ever using `source_record_id` or ground-truth entity IDs.
4. **ML Classifier & Matcher (`classifier.py`, `scripts/train_matcher.py`, `matcher.py`)**: Trains and validates `person2-random_forest-v1` on the unsealed `train` split and tunes on `dev`, persisted via `joblib` under `artifacts/models/`.
5. **Incremental Entity Linking & Safety Gates (`entity_index.py`, `incremental_linker.py`)**: Resolves incoming batches into `AUTO_LINK`, `MANUAL_REVIEW`, or `NEW_ENTITY`, enforces hard conflict safeguards (insurance conflict, DOB conflict, twin/family risk), checkpoints idempotently, and persists/restores `EntityIndex` via PostgreSQL (`persist_to_postgres` / `from_postgres`).
6. **Human Review Queue & API (`api/`)**: FastAPI (`api.main:app`) + Pydantic v2 + SQLAlchemy + `psycopg2` + Uvicorn (`PostgresReviewRepository` + `InMemoryReviewRepository`) reconciling approve/reject decisions back into `EntityIndex`.

### Training & running the end-to-end demonstration

Train the baseline ML matcher and run offline error analysis/calibration on unsealed `train`/`dev` splits only (never `test` or `test_sealed`):

```powershell
.\venv\Scripts\python.exe -m scripts.train_matcher
.\venv\Scripts\python.exe -m scripts.run_error_analysis
```

Run the complete live PostgreSQL + ML + FastAPI + EntityIndex restoration demonstration (uses only unsealed synthetic dev records from PostgreSQL `raw.source_records`):

```powershell
.\venv\Scripts\python.exe -m scripts.demo_e2e
```

### Measured development evaluation results

Metrics below are measured solely on unsealed synthetic `dev` data (`20,011` records, `29,108` pairs) for `person2-random_forest-v1` (the sealed test split was not evaluated):

- **Pairwise classification (`dev_pairs.csv` @ threshold `0.6042`):** Precision `0.9719`, Recall `0.9707`, F1 `0.9713`, PR-AUC `0.9967`, ROC-AUC `0.9979`.
- **Safety-gated auto-match false positives (`auto_match_threshold=0.95`):** `0` unsafe auto-merges across all hard-negative slices (`hard_negative_twin`, `hard_negative_family`, `hard_negative_lookalike`).
- **5-strategy blocking recall (`combined_all5_capped`, `max_trigram_df=500`):** `0.9829` (`80,910` candidates vs `200,210,055` naive pairs, reduction ratio `0.999596`).
- **End-to-end incremental dev holdout (`seed=16,009`, `batch=4,002`):** Precision `1.0000`, Recall `0.9867`, F1 `0.9933` (resolved entities) / F1 `0.8634` when pending manual-review items are held as singletons.

To evaluate predictions (`source_record_id,predicted_entity_id`) against unsealed dev labels:

```powershell
python -m evaluation.cli --split dev --predictions-csv .\predictions.csv --gt-source csv --dev-pair-diagnostics
python -m scripts.error_slices --predictions .\predictions.csv --output-dir .\artifacts\error_slices
```

The error-slice tool uses only unsealed dev pairs, records and ground truth. It writes JSON, CSV and readable text, and reports confidence/incremental slices unavailable when their input artifacts are not supplied. Never tune from sealed test labels.

### PostgreSQL and Docker

Follow the existing PostgreSQL setup above and [docs/runbook.md](docs/runbook.md). `python -m db.setup_all --mode team` initializes unsealed team data. After configuring ignored `.env`, `docker compose -p patientgraph-local up --build -d` starts the API at host port `8001` and PostgreSQL at host port `5436` by default, avoiding common local conflicts; the named DB volume persists until explicitly removed. Compose API database URLs use hostname `db:5432`; host tools use `127.0.0.1:5436`. The app uses an actual database health check when `DATABASE_URL` is configured. Docker images exclude datasets, sealed labels, `.env`, and local virtual environments.

### Testing, lint and reproducibility

```powershell
python -m scripts.run_tests_in_isolated_copy
python -m ruff check api scripts/error_slices.py scripts/run_tests_in_isolated_copy.py tests/test_api.py tests/test_review_api.py tests/test_review_repository.py tests/test_review_service.py tests/test_feature_evidence_adapter.py tests/test_error_slices.py
```

The isolated test command generates required workspace data in a temporary source copy, runs all pytest tests, then removes the copy. `python -m pytest -q` runs directly against the current checkout and requires a full generated workspace. `make setup`, `make test`, `make lint`, `make run`, `make generate`, `make load`, and `make evaluate PREDICTIONS_CSV=...` are available where GNU Make is installed. CI has separate lint, unit, generated-data, PostgreSQL integration and Docker smoke jobs. CI generates ephemeral credentials at runtime and does not require repository secrets for these jobs.

### Verification status and limitations

- Live PostgreSQL (`127.0.0.1:5432/patient_matching`, Team Unsealed Mode with `230,000` source rows, migrations `001`–`006`), RBAC isolation, `PostgresReviewRepository`, `EntityIndex.from_postgres()`, and `scripts/demo_e2e.py` pass locally using the least-privilege `track_e_matcher` role via `DBConfig.matcher_sqlalchemy_url()`.
- Live Uvicorn HTTP server startup (`api.main:app`) passes `/health`, `/version`, `/openapi.json`, and `/evaluation/summary`; full isolated 230K-record dataset generation and unit tests pass via `scripts.run_tests_in_isolated_copy` (sealed test DB checks remain skipped in Team Unsealed Mode).
- See [docs/limitations.md](docs/limitations.md) for Windows/driver notes (`postgresql+psycopg2://` recommended on Windows host Python 3.14), gitignored model/data artifacts, and UI/Docker notes.

### Team contributions

Repository-level responsibilities visible in code: normalization (`normalise.py`), blocking (`blocking.py`), feature extraction (`features.py`), data/PostgreSQL/evaluation (`db/`, `evaluation/`, `scripts/`), and API/review integration (`api/`). Individual names and exact contributions require confirmation from the team; this README does not infer personal attribution.
