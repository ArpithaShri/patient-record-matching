"""Response schemas for the Phase 1 API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict


class HealthResponse(BaseModel):
    """Service readiness state, including whether a database was checked."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ready", "not_ready"]
    mode: Literal["development", "database_connected", "database_unavailable"]
    database: Literal["connected", "unavailable", "not_configured"]


class VersionResponse(BaseModel):
    """Build and matching-engine version metadata."""

    model_config = ConfigDict(extra="forbid")

    application_version: str
    git_commit_sha: str | None
    model_version: str | None
    matcher_mode: Literal["stub", "ml"]
