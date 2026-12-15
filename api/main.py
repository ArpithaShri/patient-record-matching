"""FastAPI application entry point for PatientGraph AI."""

import json
import logging
from datetime import UTC, datetime
from typing import Any

from fastapi import FastAPI

from api.config import get_settings
from api.routes import health, linking, match, review, version


class JsonLogFormatter(logging.Formatter):
    """Render concise structured JSON logs without exception or secret text."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        if hasattr(record, "error_type"):
            payload["error_type"] = record.error_type
        for field in ("request_id", "matcher_mode", "requested_k", "returned_count"):
            if hasattr(record, field):
                payload[field] = getattr(record, field)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str) -> None:
    """Set a JSON formatter on the root logger without changing handlers."""
    root_logger = logging.getLogger()
    root_logger.setLevel(level.upper())
    if not root_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        root_logger.addHandler(handler)
    else:
        for handler in root_logger.handlers:
            handler.setFormatter(JsonLogFormatter())


def create_app() -> FastAPI:
    """Build the application and register the available API routes."""
    settings = get_settings()
    configure_logging(settings.log_level)
    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Explainable patient identity resolution service.",
        docs_url="/docs",
        redoc_url="/redoc",
    )
    application.include_router(health.router)
    application.include_router(match.router)
    application.include_router(linking.router)
    application.include_router(review.router)
    application.include_router(version.router)
    return application


app = create_app()
