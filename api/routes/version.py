"""Application and matcher version route."""

import os
import re
import subprocess
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends

from api.config import Settings
from api.dependencies import get_settings_dependency
from api.schemas import VersionResponse

router = APIRouter(tags=["version"])
_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _verified_git_sha() -> str | None:
    """Return a full SHA from build metadata or this checkout, if verified."""
    configured_sha = os.getenv("GIT_COMMIT_SHA", "").strip()
    if _SHA_RE.fullmatch(configured_sha):
        return configured_sha.lower()
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=_REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    sha = result.stdout.strip()
    return sha.lower() if _SHA_RE.fullmatch(sha) else None


@router.get("/version", response_model=VersionResponse, summary="Show build metadata")
def version(
    settings: Annotated[Settings, Depends(get_settings_dependency)],
) -> VersionResponse:
    """Return configured versions and a verified commit SHA when available."""
    return VersionResponse(
        application_version=settings.app_version,
        git_commit_sha=_verified_git_sha(),
        model_version=settings.model_version,
        matcher_mode=settings.matcher_mode,
    )
