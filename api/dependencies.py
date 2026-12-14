"""FastAPI dependency providers."""

import secrets
from threading import Lock
from typing import Annotated

from fastapi import Depends, Header, HTTPException, status

from api.config import Settings, get_settings
from api.database import DatabaseHealthChecker, get_database_health_checker
from api.repositories.review_repository import (
    InMemoryReviewRepository,
    ReviewRepository,
)
from api.services.matcher import Matcher, MatchingEngine, RealMatcher, StubMatcher
from api.services.review_service import ReviewService

_memory_review_repository = InMemoryReviewRepository()
_demo_fixture_lock = Lock()
_demo_fixtures_loaded = False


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


def get_review_repository_dependency(
    settings: Annotated[Settings, Depends(get_settings_dependency)],
) -> ReviewRepository:
    """Resolve the selected repository without falling back across modes."""
    if settings.review_repository_mode == "postgres":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="PostgreSQL review persistence is unavailable until its schema is confirmed.",
        )
    if settings.app_environment == "production":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="In-memory review persistence is disabled in production.",
        )
    return _memory_review_repository


def get_review_service_dependency(
    repository: Annotated[ReviewRepository, Depends(get_review_repository_dependency)],
    settings: Annotated[Settings, Depends(get_settings_dependency)],
) -> ReviewService:
    """Create the service and optionally load explicitly enabled dev fixtures."""
    global _demo_fixtures_loaded
    service = ReviewService(
        repository, production=settings.app_environment == "production"
    )
    if settings.review_load_demo_fixtures and not _demo_fixtures_loaded:
        with _demo_fixture_lock:
            if not _demo_fixtures_loaded:
                service.load_demo_fixtures()
                _demo_fixtures_loaded = True
    return service


def get_reviewer_identity(
    settings: Annotated[Settings, Depends(get_settings_dependency)],
    api_key: Annotated[str | None, Header(alias="X-Review-API-Key")] = None,
) -> str:
    """Authenticate the configured API key and return configured reviewer ID."""
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Review authentication is required.",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    if settings.review_api_key is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid review credentials.",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    expected_key = settings.review_api_key.get_secret_value()
    if not secrets.compare_digest(api_key, expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid review credentials.",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    return settings.reviewer_id
