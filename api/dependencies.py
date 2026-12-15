"""FastAPI dependency providers."""

import logging
import secrets
from pathlib import Path
from threading import Lock
from typing import Annotated, Any

import pandas as pd
from fastapi import Depends, Header, HTTPException, status
from sqlalchemy import create_engine, text

from api.config import Settings, get_settings
from api.database import DatabaseHealthChecker, get_database_health_checker
from api.repositories.postgres_review_repository import PostgresReviewRepository
from api.repositories.review_repository import (
    InMemoryReviewRepository,
    ReviewRepository,
    ReviewRepositoryUnavailable,
)
from api.services.matcher import (
    Matcher,
    MatchingEngine,
    MatchingEngineUnavailable,
    RealMatcher,
    StubMatcher,
)
from api.services.review_service import ReviewService

logger = logging.getLogger(__name__)

_memory_review_repository = InMemoryReviewRepository()
_pg_review_lock = Lock()
_pg_review_repositories: dict[str, PostgresReviewRepository] = {}

_ml_engine_lock = Lock()
_ml_engine_cache: dict[tuple[str, str | None, str], Any] = {}
_linking_runtime_lock = Lock()
_linking_runtime_cache: dict[tuple[Any, ...], Any] = {}

_demo_fixture_lock = Lock()
_demo_fixtures_loaded = False


def clear_runtime_caches() -> None:
    """Reset cached database repositories, ML engines, and demo flags (primarily for tests)."""
    global _demo_fixtures_loaded
    with _pg_review_lock:
        _pg_review_repositories.clear()
    with _ml_engine_lock:
        _ml_engine_cache.clear()
    with _linking_runtime_lock:
        _linking_runtime_cache.clear()
    with _demo_fixture_lock:
        _demo_fixtures_loaded = False


def get_settings_dependency() -> Settings:
    """Expose configuration through an overridable FastAPI dependency."""
    return get_settings()


def get_database_dependency(
    settings: Annotated[Settings, Depends(get_settings_dependency)],
) -> DatabaseHealthChecker:
    """Expose database health through an overridable FastAPI dependency."""
    return get_database_health_checker(settings)


def _load_corpus_records_for_engine(settings: Settings) -> tuple[str, pd.DataFrame]:
    """Resolve reference corpus records from EntityIndex state, Postgres, or CSV."""
    has_other_source = any(
        (
            settings.entity_index_run_id is not None,
            settings.matcher_corpus_path is not None,
            settings.database_url is not None,
        )
    )
    if settings.entity_index_state_path:
        state_path = Path(settings.entity_index_state_path)
        if state_path.exists():
            from entity_index import EntityIndex

            index = EntityIndex.load_state(state_path)
            df = index.records_dataframe()
            if not df.empty or not has_other_source:
                return f"state:{state_path.resolve()}", df
        elif not has_other_source:
            raise MatchingEngineUnavailable(
                f"Configured entity index state file does not exist: {state_path}"
            )

    if settings.entity_index_run_id:
        if settings.database_url is None:
            raise MatchingEngineUnavailable(
                "ENTITY_INDEX_RUN_ID requires DATABASE_URL to load reference records."
            )
        from sqlalchemy import create_engine as sa_create_engine

        from entity_index import EntityIndex, PostgresRestorationError

        has_fallback_corpus = (
            settings.matcher_corpus_path is not None
            or settings.database_url is not None
        )
        engine = sa_create_engine(settings.database_url.get_secret_value(), pool_pre_ping=True)
        try:
            with engine.connect() as conn:
                raw_conn = conn.connection.driver_connection or conn.connection
                index = EntityIndex.from_postgres(
                    settings.entity_index_run_id,
                    connection=raw_conn,
                    allow_empty=False,
                )
            return f"pg_run:{settings.entity_index_run_id}", index.records_dataframe()
        except PostgresRestorationError as exc:
            if (
                "Unknown or missing run_id" in str(exc) or "empty entity index" in str(exc)
            ) and settings.matcher_corpus_path is not None:
                pass
            elif not has_fallback_corpus:
                raise MatchingEngineUnavailable(str(exc)) from None
            else:
                raise MatchingEngineUnavailable(str(exc)) from None

    if settings.matcher_corpus_path:
        corpus_path = Path(settings.matcher_corpus_path)
        if not corpus_path.exists():
            raise MatchingEngineUnavailable(
                f"Configured matcher corpus CSV does not exist: {corpus_path}"
            )
        return f"csv:{corpus_path.resolve()}", pd.read_csv(corpus_path, dtype=str).fillna("")

    if settings.database_url is not None:
        db_url = settings.database_url.get_secret_value()
        sa_engine = create_engine(db_url, pool_pre_ping=True)
        try:
            with sa_engine.connect() as conn:
                df = pd.read_sql(
                    text(
                        """
                        SELECT source_record_id,
                               patient_name,
                               date_of_birth_raw AS date_of_birth,
                               gender_raw AS gender,
                               phone_number_raw AS phone_number,
                               address_raw AS address,
                               insurance_member_number_raw AS insurance_member_number,
                               source_system,
                               record_date_raw AS record_date
                        FROM raw.source_records
                        """
                    ),
                    conn,
                )
            if not df.empty:
                return "pg:raw.source_records", df.fillna("")
        except Exception as exc:
            raise MatchingEngineUnavailable(
                f"Unable to load ML reference corpus from PostgreSQL: {type(exc).__name__}"
            ) from exc

    raise MatchingEngineUnavailable(
        "ML matcher requires MATCHER_CORPUS_PATH, ENTITY_INDEX_STATE_PATH, "
        "ENTITY_INDEX_RUN_ID, or a populated DATABASE_URL."
    )


def get_matching_engine_dependency(
    settings: Annotated[Settings, Depends(get_settings_dependency)],
) -> MatchingEngine | None:
    """Initialize and reuse the real ML matching engine when ``matcher_mode=ml``."""
    if settings.matcher_mode == "stub":
        return None

    has_ml_source = any(
        (
            settings.model_artifact_path is not None,
            settings.model_version is not None,
            settings.matcher_corpus_path is not None,
            settings.entity_index_run_id is not None,
            settings.entity_index_state_path is not None,
            settings.database_url is not None,
        )
    )
    if not has_ml_source:
        # Unconfigured ML mode stays explicit and fails with 503 inside RealMatcher
        # without ever silently falling back to StubMatcher.
        return None

    from classifier import DEFAULT_ARTIFACT_PATH, load_model_artifact
    from matcher import MLMatchingEngine, PatientMatcher

    artifact_path = Path(settings.model_artifact_path or DEFAULT_ARTIFACT_PATH)
    if not artifact_path.exists():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"ML model artifact not found: {artifact_path}",
        )

    try:
        artifact = load_model_artifact(artifact_path)
    except Exception as exc:  # noqa: BLE001
        logger.error("ml_artifact_load_failed", extra={"error_type": type(exc).__name__})
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Configured ML model artifact could not be loaded.",
        ) from None

    if settings.model_version and artifact.model_version != settings.model_version:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                f"Configured MODEL_VERSION={settings.model_version!r} does not match "
                f"artifact version {artifact.model_version!r}."
            ),
        )

    corpus_key = (
        f"state:{settings.entity_index_state_path}"
        if settings.entity_index_state_path
        and Path(settings.entity_index_state_path).exists()
        else f"pg_run:{settings.entity_index_run_id}"
        if settings.entity_index_run_id
        else f"csv:{settings.matcher_corpus_path}"
        if settings.matcher_corpus_path
        else "pg:raw.source_records"
    )
    cache_key = (str(artifact_path.resolve()), artifact.model_version, corpus_key)

    with _ml_engine_lock:
        base_engine = _ml_engine_cache.get(cache_key)
        if base_engine is None:
            try:
                _, corpus_df = _load_corpus_records_for_engine(settings)
                base_engine = MLMatchingEngine(
                    artifact=artifact,
                    corpus_records=corpus_df,
                    settings=settings,
                )
            except MatchingEngineUnavailable as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=str(exc),
                ) from None
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "ml_engine_init_failed", extra={"error_type": type(exc).__name__}
                )
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="The configured ML matching engine failed to initialize.",
                ) from None
            _ml_engine_cache[cache_key] = base_engine

    return PatientMatcher(
        base_engine,
        model_version=artifact.model_version,
        settings=settings,
    )


def get_matcher_dependency(
    settings: Annotated[Settings, Depends(get_settings_dependency)],
    engine: Annotated[MatchingEngine | None, Depends(get_matching_engine_dependency)],
) -> Matcher:
    """Select the explicitly configured matcher implementation."""
    if settings.matcher_mode == "stub":
        return StubMatcher()
    resolved_version = (
        getattr(engine, "model_version", None)
        or getattr(getattr(engine, "artifact", None), "model_version", None)
        or settings.model_version
    )
    return RealMatcher(engine=engine, model_version=resolved_version)


def _has_explicit_ml_source(settings: Settings) -> bool:
    return any(
        (
            settings.model_artifact_path is not None,
            settings.model_version is not None,
            settings.matcher_corpus_path is not None,
            settings.entity_index_run_id is not None,
            settings.entity_index_state_path is not None,
            settings.database_url is not None,
        )
    )


def get_linking_runtime_dependency(
    settings: Annotated[Settings, Depends(get_settings_dependency)],
) -> Any:
    """Initialize and cache ``LinkingRuntimeService`` for incremental entity linking."""
    if settings.matcher_mode != "ml":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Incremental linking requires MATCHER_MODE=ml.",
        )

    from api.services.linking_service import LinkingRuntimeService
    from classifier import DEFAULT_ARTIFACT_PATH, load_model_artifact
    from entity_index import EntityIndex, PostgresRestorationError

    artifact_path = Path(settings.model_artifact_path or DEFAULT_ARTIFACT_PATH)
    if not artifact_path.exists():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"ML model artifact not found: {artifact_path}",
        )
    try:
        artifact = load_model_artifact(artifact_path)
    except Exception as exc:  # noqa: BLE001
        logger.error("ml_artifact_load_failed", extra={"error_type": type(exc).__name__})
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Configured ML model artifact could not be loaded.",
        ) from None

    if settings.model_version and artifact.model_version != settings.model_version:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                f"Configured MODEL_VERSION={settings.model_version!r} does not match "
                f"artifact version {artifact.model_version!r}."
            ),
        )

    db_url = (
        settings.database_url.get_secret_value()
        if settings.database_url is not None
        else None
    )
    cache_key = (
        str(artifact_path.resolve()),
        artifact.model_version,
        settings.entity_index_run_id,
        settings.entity_index_state_path,
        settings.matcher_corpus_path,
        db_url or "",
    )
    with _linking_runtime_lock:
        runtime = _linking_runtime_cache.get(cache_key)
        if runtime is None:
            sa_engine = (
                create_engine(db_url, pool_pre_ping=True)
                if db_url and db_url.strip()
                else None
            )
            state_path = (
                Path(settings.entity_index_state_path)
                if settings.entity_index_state_path
                else None
            )
            index: EntityIndex | None = None
            if state_path is not None and state_path.exists():
                index = EntityIndex.load_state(state_path)
            elif settings.entity_index_run_id and sa_engine is not None:
                with sa_engine.connect() as conn:
                    raw_conn = (
                        getattr(conn.connection, "driver_connection", None)
                        or conn.connection
                    )
                    try:
                        index = EntityIndex.from_postgres(
                            settings.entity_index_run_id,
                            connection=raw_conn,
                            allow_empty=True,
                        )
                    except PostgresRestorationError as exc:
                        if "Unknown or missing run_id" in str(exc):
                            index = EntityIndex()
                        else:
                            raise HTTPException(
                                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                                detail=f"PostgreSQL EntityIndex restoration failed: {exc}",
                            ) from None
            if index is None:
                index = EntityIndex()

            if (
                settings.matcher_corpus_path
                and index.record_count == 0
                and settings.entity_index_run_id is None
            ):
                corpus_path = Path(settings.matcher_corpus_path)
                if not corpus_path.exists():
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail=f"Configured matcher corpus CSV does not exist: {corpus_path}",
                    )
                corpus_df = pd.read_csv(corpus_path, dtype=str).fillna("")
                for rec in corpus_df.to_dict(orient="records"):
                    eid = index.allocate_new_entity_id()
                    index.add_record(rec, eid, metadata={"source": "initial_corpus"})

            runtime = LinkingRuntimeService(
                entity_index=index,
                artifact=artifact,
                settings=settings,
                state_path=state_path,
                run_id=settings.entity_index_run_id,
                db_engine=sa_engine,
            )
            _linking_runtime_cache[cache_key] = runtime
        runtime.settings = settings
        return runtime


def get_optional_linking_runtime_dependency(
    settings: Annotated[Settings, Depends(get_settings_dependency)],
) -> Any | None:
    """Return ``LinkingRuntimeService`` for automatic review reconciliation when ML linking is active."""
    if settings.matcher_mode != "ml" or not _has_explicit_ml_source(settings):
        return None
    return get_linking_runtime_dependency(settings)


def get_review_repository_dependency(
    settings: Annotated[Settings, Depends(get_settings_dependency)],
) -> ReviewRepository:
    """Resolve the selected repository without falling back across modes."""
    if settings.review_repository_mode == "postgres":
        if settings.database_url is None or not settings.database_url.get_secret_value().strip():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="PostgreSQL review persistence is unavailable: DATABASE_URL is not configured.",
            )
        db_url = settings.database_url.get_secret_value()
        with _pg_review_lock:
            repo = _pg_review_repositories.get(db_url)
            if repo is None:
                try:
                    repo = PostgresReviewRepository(database_url=db_url)
                except ReviewRepositoryUnavailable as exc:
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail=str(exc),
                    ) from None
                _pg_review_repositories[db_url] = repo
            else:
                try:
                    repo.verify_connection()
                except ReviewRepositoryUnavailable as exc:
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail=str(exc),
                    ) from None
            return repo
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
