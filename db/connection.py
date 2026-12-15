"""Portable .env-driven PostgreSQL connection utilities.

Reads credentials from `.env` at the repository root (or process environment)
without hardcoding machine-specific usernames, passwords, ports, or paths.
Supports three distinct roles:
  - admin     (PGUSER / PGPASSWORD)              : DB setup, migrations, RBAC, loading
  - matcher   (MATCHING_DB_USER / _PASSWORD)     : matching pipeline (NO access to eval.*)
  - evaluator (EVAL_DB_USER / _PASSWORD)         : read-only evaluation access
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import psycopg2
from dotenv import load_dotenv
from sqlalchemy.engine import URL

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"


@dataclass(frozen=True)
class DBConfig:
    host: str
    port: int
    database: str
    admin_user: str
    admin_password: str = field(repr=False)
    matching_user: str
    matching_password: str = field(repr=False)
    eval_user: str
    eval_password: str = field(repr=False)

    def _build_sqlalchemy_url(
        self,
        username: str,
        password: str,
        *,
        drivername: str = "postgresql+psycopg2",
        database: str | None = None,
    ) -> URL:
        return URL.create(
            drivername=drivername,
            username=username,
            password=password,
            host=self.host,
            port=self.port,
            database=database or self.database,
        )

    def matcher_sqlalchemy_url(
        self, *, drivername: str = "postgresql+psycopg2"
    ) -> URL:
        """Build a SQLAlchemy URL using least-privilege matcher credentials."""
        return self._build_sqlalchemy_url(
            self.matching_user,
            self.matching_password,
            drivername=drivername,
        )

    def evaluator_sqlalchemy_url(
        self, *, drivername: str = "postgresql+psycopg2"
    ) -> URL:
        """Build a SQLAlchemy URL using read-only evaluator credentials."""
        return self._build_sqlalchemy_url(
            self.eval_user,
            self.eval_password,
            drivername=drivername,
        )

    def admin_sqlalchemy_url(
        self,
        *,
        drivername: str = "postgresql+psycopg2",
        database: str | None = None,
    ) -> URL:
        """Build a SQLAlchemy URL using admin/setup credentials."""
        return self._build_sqlalchemy_url(
            self.admin_user,
            self.admin_password,
            drivername=drivername,
            database=database,
        )


def _require_env(name: str) -> str:
    val = os.getenv(name, "").strip()
    if not val:
        raise RuntimeError(
            f"Missing required environment variable '{name}'. "
            f"Copy '.env.example' to '.env' in {PROJECT_ROOT} and fill in your local PostgreSQL settings."
        )
    return val


def get_db_config(env_file: Path | str | None = None) -> DBConfig:
    """Load and validate database configuration from .env / environment variables."""
    target_env = Path(env_file) if env_file else ENV_PATH
    if target_env.exists():
        load_dotenv(dotenv_path=target_env, override=False)

    host = _require_env("PGHOST")
    port_str = _require_env("PGPORT")
    try:
        port = int(port_str)
    except ValueError as exc:
        raise RuntimeError(f"Invalid PGPORT value: {port_str!r}") from exc

    database = _require_env("PGDATABASE")
    admin_user = _require_env("PGUSER")
    admin_password = _require_env("PGPASSWORD")
    matching_user = _require_env("MATCHING_DB_USER")
    matching_password = _require_env("MATCHING_DB_PASSWORD")
    eval_user = _require_env("EVAL_DB_USER")
    eval_password = _require_env("EVAL_DB_PASSWORD")

    # Enforce distinct roles so privilege isolation cannot be accidentally bypassed
    if len({admin_user.lower(), matching_user.lower(), eval_user.lower()}) != 3:
        raise RuntimeError(
            "PGUSER, MATCHING_DB_USER, and EVAL_DB_USER must be three distinct PostgreSQL roles "
            f"(got PGUSER={admin_user!r}, MATCHING_DB_USER={matching_user!r}, EVAL_DB_USER={eval_user!r})."
        )

    return DBConfig(
        host=host,
        port=port,
        database=database,
        admin_user=admin_user,
        admin_password=admin_password,
        matching_user=matching_user,
        matching_password=matching_password,
        eval_user=eval_user,
        eval_password=eval_password,
    )


def _connect(host: str, port: int, dbname: str, user: str, password: str) -> psycopg2.extensions.connection:
    try:
        return psycopg2.connect(
            host=host,
            port=port,
            dbname=dbname,
            user=user,
            password=password,
            connect_timeout=10,
        )
    except psycopg2.OperationalError as exc:
        raise RuntimeError(
            f"Could not connect to PostgreSQL at {host}:{port}/{dbname} as '{user}'. "
            "Verify that the local PostgreSQL Windows service is running and '.env' credentials are correct.\n"
            f"Original error: {exc}"
        ) from exc


def connect_admin(
    cfg: DBConfig | None = None,
    database: str | None = None,
) -> psycopg2.extensions.connection:
    """Connect using the admin/setup role (PGUSER)."""
    c = cfg or get_db_config()
    return _connect(c.host, c.port, database or c.database, c.admin_user, c.admin_password)


def connect_matcher(cfg: DBConfig | None = None) -> psycopg2.extensions.connection:
    """Connect using the least-privilege matching pipeline role (MATCHING_DB_USER)."""
    c = cfg or get_db_config()
    return _connect(c.host, c.port, c.database, c.matching_user, c.matching_password)


def connect_evaluator(cfg: DBConfig | None = None) -> psycopg2.extensions.connection:
    """Connect using the least-privilege read-only evaluation role (EVAL_DB_USER)."""
    c = cfg or get_db_config()
    return _connect(c.host, c.port, c.database, c.eval_user, c.eval_password)
