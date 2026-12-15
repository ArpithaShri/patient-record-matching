"""Pytest fixtures ensuring unit Settings tests stay isolated from local .env files."""

from __future__ import annotations

import pytest

from api.config import Settings, get_settings
from api.dependencies import clear_runtime_caches

_API_ENV_KEYS = (
    "APP_ENVIRONMENT",
    "APP_VERSION",
    "DATABASE_URL",
    "DATABASE_REQUIRED",
    "MODEL_VERSION",
    "MATCHER_MODE",
    "MODEL_ARTIFACT_PATH",
    "MATCHER_CORPUS_PATH",
    "ENTITY_INDEX_RUN_ID",
    "ENTITY_INDEX_STATE_PATH",
    "EVALUATION_SUMMARY_PATH",
    "LOG_LEVEL",
    "AUTO_MATCH_THRESHOLD",
    "REVIEW_THRESHOLD",
    "REVIEW_REPOSITORY_MODE",
    "REVIEW_API_KEY",
    "REVIEWER_ID",
    "REVIEW_LOAD_DEMO_FIXTURES",
    "PGHOST",
    "PGPORT",
    "PGDATABASE",
    "MATCHING_DB_USER",
    "MATCHING_DB_PASSWORD",
)


@pytest.fixture(autouse=True)
def _isolate_api_settings_from_local_dotenv(monkeypatch: pytest.MonkeyPatch):
    """Prevent local developer .env runtime settings from leaking into unit tests.

    Live PostgreSQL integration tests read `.env` explicitly via `db.connection.get_db_config()`.
    """
    for key in _API_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    get_settings.cache_clear()
    clear_runtime_caches()
    yield
    get_settings.cache_clear()
    clear_runtime_caches()
