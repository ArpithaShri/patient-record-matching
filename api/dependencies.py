"""FastAPI dependency providers."""

from typing import Annotated

from fastapi import Depends

from api.config import Settings, get_settings
from api.database import DatabaseHealthChecker, get_database_health_checker
from api.services.matcher import Matcher, MatchingEngine, RealMatcher, StubMatcher


def get_settings_dependency() -> Settings:
    """Expose configuration through an overridable FastAPI dependency."""
    return get_settings()


def get_database_dependency() -> DatabaseHealthChecker:
    """Expose database health through an overridable FastAPI dependency."""
    return get_database_health_checker()


def get_matching_engine_dependency() -> MatchingEngine | None:
    """Return the real engine adapter when Person 2's integration is available."""
    # No engine is present in this checkout. Production wiring can replace this
    # dependency without changing the API route or enabling stub fallback.
    return None


def get_matcher_dependency(
    settings: Annotated[Settings, Depends(get_settings_dependency)],
    engine: Annotated[MatchingEngine | None, Depends(get_matching_engine_dependency)],
) -> Matcher:
    """Select the explicitly configured matcher implementation."""
    if settings.matcher_mode == "stub":
        return StubMatcher()
    return RealMatcher(engine=engine, model_version=settings.model_version)
