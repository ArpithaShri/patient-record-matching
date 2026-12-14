"""FastAPI dependency providers."""

from api.config import Settings, get_settings
from api.database import DatabaseHealthChecker, get_database_health_checker


def get_settings_dependency() -> Settings:
    """Expose configuration through an overridable FastAPI dependency."""
    return get_settings()


def get_database_dependency() -> DatabaseHealthChecker:
    """Expose database health through an overridable FastAPI dependency."""
    return get_database_health_checker()
