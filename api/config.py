"""Environment-based application configuration."""

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or a local .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "PatientGraph AI"
    app_version: str = "0.1.0"
    app_environment: Literal["development", "test", "staging", "production"] = (
        "development"
    )
    database_url: SecretStr | None = None
    database_required: bool | None = None
    model_version: str | None = None
    matcher_mode: Literal["stub", "ml"] = "stub"
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    """Return cached runtime settings."""
    return Settings()
