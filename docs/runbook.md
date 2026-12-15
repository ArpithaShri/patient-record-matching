# Local runbook

## Windows PowerShell

Use the already installed CPython 3.14.8; no system interpreter changes are needed.

```powershell
python --version  # verify Python 3.14.8
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m uvicorn api.main:app --reload
```

Open `http://127.0.0.1:8000/docs`. With no `DATABASE_URL`, `/health` identifies development mode. With a configured database URL, health performs a real connection check; configure `DATABASE_REQUIRED=true` to make database availability mandatory.

## Unix-like shell

```sh
python3.14 --version  # verify Python 3.14.8
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
uvicorn api.main:app --reload
```

## Checks and data

```powershell
.\.venv\Scripts\python.exe -m scripts.run_tests_in_isolated_copy
.\.venv\Scripts\python.exe -m pytest -q # after a full generated workspace exists in this checkout
.\.venv\Scripts\ruff.exe check api scripts/error_slices.py scripts/run_tests_in_isolated_copy.py tests/test_api.py tests/test_review_api.py tests/test_review_repository.py tests/test_review_service.py tests/test_feature_evidence_adapter.py tests/test_error_slices.py
# Full synthetic workspace in a separate generated-data root; committed sources stay untouched:
New-Item -ItemType Directory -Force D:\Hackathon\patientgraph-generated | Out-Null
.\.venv\Scripts\python.exe -m scripts.generate_master --output-root D:\Hackathon\patientgraph-generated
.\.venv\Scripts\python.exe -m scripts.generate_sources --output-root D:\Hackathon\patientgraph-generated
.\.venv\Scripts\python.exe -m scripts.generate_ground_truth --output-root D:\Hackathon\patientgraph-generated
.\.venv\Scripts\python.exe -m scripts.validate_dataset --output-root D:\Hackathon\patientgraph-generated
.\.venv\Scripts\python.exe -m scripts.split_dataset --output-root D:\Hackathon\patientgraph-generated
.\.venv\Scripts\python.exe -m scripts.validate_dataset --check-splits --output-root D:\Hackathon\patientgraph-generated
.\.venv\Scripts\python.exe -m scripts.generate_kickoff_extensions --output-root D:\Hackathon\patientgraph-generated
.\.venv\Scripts\python.exe -m scripts.validate_dataset --check-splits --check-extensions --output-root D:\Hackathon\patientgraph-generated
.\.venv\Scripts\python.exe -m scripts.verify_incremental_batch --output-root D:\Hackathon\patientgraph-generated
```

Install/run PostgreSQL and create a local `.env` with unique local passwords before `python -m db.setup_all --mode team`. For database tests, this command must succeed first. Never load sealed labels into the matching role.

`scripts.run_tests_in_isolated_copy` copies the current source to a disposable temporary directory, runs the complete documented generation workflow there, runs the full pytest suite, and removes the temporary copy even on failure. It excludes `.env` and virtual environments. Without a configured database, the six live PostgreSQL tests are explicitly skipped by their existing guards. The documented Ruff command checks the API/Person 3 files; `ruff check .` also reports pre-existing style issues in teammate-owned files. For DB tests after setup, run `.\.venv\Scripts\python.exe -m pytest -q tests/test_database.py tests/test_evaluation.py`.

Evaluation requires actual predictions with `source_record_id,predicted_entity_id` columns:

```powershell
python -m evaluation.cli --split dev --predictions-csv .\predictions.csv --gt-source csv --dev-pair-diagnostics
python -m scripts.error_slices --predictions .\predictions.csv --output-dir .\artifacts\error_slices
```

There is no team trainer or real scoring pipeline in this repository, so a prediction file must come from an independently supplied scorer. `make train` and `make predict` fail explicitly for this reason.

## Docker Compose

For a new checkout, copy `.env.example` to `.env`, replace the placeholders with unique local passwords, and keep `POSTGRES_PASSWORD` equal to `PGPASSWORD`. Set `MATCHING_DB_PASSWORD`, `EVAL_DB_PASSWORD`, and `REVIEW_API_KEY` to separate random values. The ignored `.env` in this workspace is already configured. Start the project with:

```powershell
$env:GIT_COMMIT_SHA = (git rev-parse HEAD)
docker compose -p patientgraph-local up --build -d
```

Then use `/docs`, `/health`, and `/version` at `http://127.0.0.1:8001`. Compose starts PostgreSQL and the API, but schema loading and least-privilege roles remain an explicit `db.setup_all --mode team` action. `docker compose -p patientgraph-local down` stops this project only; `down -v` also deletes its local database volume.

The committed `.env.example` uses host PostgreSQL port `5436` and API port `8001` to avoid common local conflicts. The API container reaches PostgreSQL using Compose DNS (`db:5432`); host-side database tools use `127.0.0.1:5436`. Configure `DATABASE_URL` with `db:5432` in `.env` for Compose. If running Uvicorn directly on Windows, change it to `127.0.0.1:5436`. Never stop unrelated containers to free ports.

## Troubleshooting

- `503` on required DB health: confirm `DATABASE_URL`, host reachability, and that PostgreSQL accepts connections.
- `503` for `MATCHER_MODE=ml`: verify `MODEL_ARTIFACT_PATH` (`python -m scripts.train_matcher` if missing), optional `MODEL_VERSION`, and corpus source (`MATCHER_CORPUS_PATH`, `ENTITY_INDEX_STATE_PATH`, `ENTITY_INDEX_RUN_ID`, or PostgreSQL `raw.source_records`).
- `503` for `REVIEW_REPOSITORY_MODE=postgres`: confirm `DATABASE_URL` is configured, PostgreSQL is running, and migration `db/migrations/006_create_review_schema.sql` (`python -m db.init_db`) has been applied.
- API version may return a null SHA when neither valid `GIT_COMMIT_SHA` build metadata nor Git metadata is available.
