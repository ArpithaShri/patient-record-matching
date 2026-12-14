"""Liveness and readiness route."""

from typing import Annotated

from fastapi import APIRouter, Depends, Response, status

from api.config import Settings
from api.database import DatabaseHealthChecker
from api.dependencies import get_database_dependency, get_settings_dependency
from api.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Check service readiness")
def health(
    response: Response,
    settings: Annotated[Settings, Depends(get_settings_dependency)],
    database: Annotated[DatabaseHealthChecker, Depends(get_database_dependency)],
) -> HealthResponse:
    """Report development readiness or actual configured database connectivity."""
    if not database.configured:
        required = (
            settings.database_required
            if settings.database_required is not None
            else settings.app_environment in {"staging", "production"}
        )
        result = HealthResponse(
            status="not_ready" if required else "ready",
            mode="development",
            database="not_configured",
        )
    elif database.check():
        result = HealthResponse(
            status="ready", mode="database_connected", database="connected"
        )
    else:
        required = settings.database_required is not False
        result = HealthResponse(
            status="not_ready" if required else "ready",
            mode="database_unavailable",
            database="unavailable",
        )

    if result.status == "not_ready":
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return result
