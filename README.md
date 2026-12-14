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
