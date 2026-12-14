"""Environment-based application configuration."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, FiniteFloat, SecretStr, field_validator, model_validator
from pydantic_core import PydanticCustomError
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
    auto_match_threshold: FiniteFloat = Field(
        default=0.95,
        ge=0,
        le=1,
        description="Provisional development threshold; replace with calibrated model policy.",
    )
    review_threshold: FiniteFloat = Field(
        default=0.65,
        ge=0,
        le=1,
        description="Provisional development threshold; replace with calibrated model policy.",
    )

    @field_validator("auto_match_threshold", "review_threshold", mode="before")
    @classmethod
    def reject_boolean_thresholds(cls, value: object) -> object:
        if isinstance(value, bool):
            raise PydanticCustomError(
                "boolean_threshold", "thresholds must be numeric, not booleans"
            )
        return value

    @model_validator(mode="after")
    def validate_threshold_order(self) -> "Settings":
        if self.review_threshold >= self.auto_match_threshold:
            raise ValueError("REVIEW_THRESHOLD must be less than AUTO_MATCH_THRESHOLD")
        return self


@lru_cache
def get_settings() -> Settings:
    """Return cached runtime settings."""
    return Settings()
