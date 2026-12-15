"""Database connectivity adapter used by readiness checks."""

import logging
from typing import Protocol

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import ArgumentError, SQLAlchemyError

from api.config import Settings, get_settings

logger = logging.getLogger(__name__)


class DatabaseHealthChecker(Protocol):
    """Small interface that can be replaced with a test or team adapter."""

    @property
    def configured(self) -> bool: ...

    def check(self) -> bool: ...


class SqlAlchemyHealthChecker:
    """Check PostgreSQL availability with a lightweight ``SELECT 1`` query."""

    def __init__(self, settings: Settings) -> None:
        database_url = (
            settings.database_url.get_secret_value() if settings.database_url else None
        )
        self._configured = bool(database_url)
        self._engine: Engine | None = None
        if database_url:
            try:
                self._engine = create_engine(database_url, pool_pre_ping=True)
            except (ArgumentError, SQLAlchemyError, ImportError, OSError) as exc:
                logger.error(
                    "database_configuration_invalid",
                    extra={"error_type": type(exc).__name__},
                )

    @property
    def configured(self) -> bool:
        return self._configured

    def check(self) -> bool:
        if self._engine is None:
            return False
        try:
            with self._engine.connect() as connection:
                connection.execute(text("SELECT 1"))
            return True
        except SQLAlchemyError as exc:  # Do not expose driver details or DSNs.
            logger.error(
                "database_health_check_failed",
                extra={"error_type": type(exc).__name__},
            )
            return False


_checker: DatabaseHealthChecker | None = None
_checker_settings: Settings | None = None


def get_database_health_checker(
    settings: Settings | None = None,
) -> DatabaseHealthChecker:
    """Return the process-wide health adapter, rebuilding it if settings change."""
    global _checker, _checker_settings
    active = settings if settings is not None else get_settings()
    if _checker is None or _checker_settings is not active:
        _checker = SqlAlchemyHealthChecker(active)
        _checker_settings = active
    return _checker
