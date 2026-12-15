# Known limitations and dependencies

- The API defaults to `MATCHER_MODE=stub` (`REVIEW_REPOSITORY_MODE=memory`) unless configured for ML mode (`MATCHER_MODE=ml`, `MODEL_ARTIFACT_PATH`, and corpus/`EntityIndex` state or PostgreSQL) and PostgreSQL review storage (`REVIEW_REPOSITORY_MODE=postgres`, `DATABASE_URL`). Missing ML/DB configuration returns explicit `503` without silent fallback.
- Trained `.joblib` artifacts under `artifacts/models/` and evaluation outputs under `artifacts/` are gitignored; a fresh clone or container must train via `python -m scripts.train_matcher` or mount `./artifacts:/app/artifacts`.
- Review authentication uses a shared API key (`REVIEW_API_KEY`) and one configured `REVIEWER_ID`, not a full multi-user RBAC/OIDC identity provider.
- Live PostgreSQL (`review.*` and `matching.*`) and Docker Compose end-to-end tests require PostgreSQL/Docker running locally with `.env` configured; in environments without a running PostgreSQL server or Docker daemon, live DB checks remain skipped/unverified.
- No Streamlit or web frontend exists in this repository; all workflows are currently exercised through FastAPI endpoints (`/docs`) and CLI scripts.
- Team member names/individual contribution statements require confirmation. Repository components are described from code.
