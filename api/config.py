"""Environment-based application configuration."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, FiniteFloat, SecretStr, field_validator, model_validator
from pydantic_core import PydanticCustomError
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL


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
    model_artifact_path: str | None = None
    matcher_corpus_path: str | None = None
    entity_index_run_id: str | None = None
    entity_index_state_path: str | None = None
    evaluation_summary_path: str | None = None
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
    review_repository_mode: Literal["memory", "postgres"] = "memory"
    review_api_key: SecretStr | None = None
    reviewer_id: str = Field(default="demo-reviewer", min_length=1, max_length=128)
    review_load_demo_fixtures: bool = False
    pghost: str | None = None
    pgport: int | None = None
    pgdatabase: str | None = None
    matching_db_user: str | None = None
    matching_db_password: SecretStr | None = None

    @field_validator("review_repository_mode", mode="before")
    @classmethod
    def normalize_review_repository_mode(cls, value: object) -> object:
        if isinstance(value, str) and value.strip().lower() == "inmemory":
            return "memory"
        if isinstance(value, str):
            return value.strip().lower()
        return value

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
        if (
            self.database_url is None
            and self.pghost
            and self.pgport is not None
            and self.pgdatabase
            and self.matching_db_user
            and self.matching_db_password is not None
            and self.matching_db_password.get_secret_value().strip()
        ):
            derived = URL.create(
                drivername="postgresql+psycopg2",
                username=self.matching_db_user.strip(),
                password=self.matching_db_password.get_secret_value(),
                host=self.pghost.strip(),
                port=self.pgport,
                database=self.pgdatabase.strip(),
            )
            self.database_url = SecretStr(
                derived.render_as_string(hide_password=False)
            )
        if self.review_threshold >= self.auto_match_threshold:
            raise ValueError("REVIEW_THRESHOLD must be less than AUTO_MATCH_THRESHOLD")
        if not self.reviewer_id.strip():
            raise ValueError("REVIEWER_ID must not be blank")
        if self.app_environment == "production":
            if self.review_repository_mode != "postgres":
                raise ValueError("production requires REVIEW_REPOSITORY_MODE=postgres")
            if (
                self.review_api_key is None
                or not self.review_api_key.get_secret_value()
            ):
                raise ValueError("production requires REVIEW_API_KEY")
            if self.reviewer_id == "demo-reviewer":
                raise ValueError("production requires an explicit REVIEWER_ID")
            if self.review_load_demo_fixtures:
                raise ValueError("synthetic review fixtures are disabled in production")
        return self


@lru_cache
def get_settings() -> Settings:
    """Return cached runtime settings."""
    return Settings()
