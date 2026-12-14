"""Request and response schemas for the API."""

from datetime import UTC, date, datetime
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StrictInt,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from api.services.reason_codes import Reason, ReasonCode, RecommendedAction
from api.services.score_bands import DecisionBand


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


class MatchRequest(BaseModel):
    """Provisional patient record fields accepted by POST /match."""

    model_config = ConfigDict(extra="forbid")

    record_id: str | None = Field(default=None, max_length=128)
    first_name: str | None = Field(default=None, max_length=128)
    middle_name: str | None = Field(default=None, max_length=128)
    last_name: str | None = Field(default=None, max_length=128)
    full_name: str | None = Field(default=None, max_length=256)
    date_of_birth: date | None = None
    gender: str | None = Field(default=None, max_length=64)
    phone_number: str | None = Field(default=None, max_length=64)
    address: str | None = Field(default=None, max_length=512)
    postal_code: str | None = Field(default=None, max_length=32)
    insurance_member_partial: str | None = Field(default=None, max_length=128)
    source_system: str | None = Field(default=None, max_length=128)
    k: Annotated[StrictInt, Field(ge=1, le=50)] = 5

    @field_validator(
        "record_id",
        "first_name",
        "middle_name",
        "last_name",
        "full_name",
        "gender",
        "phone_number",
        "address",
        "postal_code",
        "insurance_member_partial",
        "source_system",
    )
    @classmethod
    def reject_blank_strings(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("must not be blank")
        return value

    @field_validator("date_of_birth")
    @classmethod
    def reject_future_date_of_birth(cls, value: date | None) -> date | None:
        if value is not None and value > datetime.now(UTC).date():
            raise ValueError("date_of_birth must not be in the future")
        return value

    @model_validator(mode="after")
    def require_identifying_value(self) -> "MatchRequest":
        identifying_fields = (
            self.record_id,
            self.first_name,
            self.middle_name,
            self.last_name,
            self.full_name,
            self.date_of_birth,
            self.phone_number,
            self.address,
            self.postal_code,
            self.insurance_member_partial,
        )
        if all(value is None for value in identifying_fields):
            raise ValueError("at least one identifying field is required")
        return self


class MatchCandidate(BaseModel):
    """Enriched candidate with raw score band and safety-adjusted recommendation."""

    model_config = ConfigDict(extra="forbid")

    record_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
    score: Annotated[FiniteFloat, Field(ge=0, le=1)]
    band: DecisionBand
    features: dict[str, bool | FiniteFloat | str | list[str] | None] = Field(
        default_factory=dict
    )
    reasons: list[Reason]
    requires_review: bool
    safety_flags: list[ReasonCode]
    recommended_action: RecommendedAction

    @field_validator("score", mode="before")
    @classmethod
    def reject_boolean_scores(cls, value: object) -> object:
        if isinstance(value, bool):
            raise PydanticCustomError(
                "boolean_score", "score must be numeric, not a boolean"
            )
        return value


class CandidateEvidence(BaseModel):
    """Untrusted matcher output before threshold and safety enrichment."""

    model_config = ConfigDict(extra="forbid")

    record_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
    score: Annotated[FiniteFloat, Field(ge=0, le=1)]
    band: DecisionBand | None = None
    features: dict[str, bool | FiniteFloat | str | list[str] | None] = Field(
        default_factory=dict
    )

    @field_validator("score", mode="before")
    @classmethod
    def reject_boolean_scores(cls, value: object) -> object:
        if isinstance(value, bool):
            raise PydanticCustomError(
                "boolean_score", "score must be numeric, not a boolean"
            )
        return value


class MatchResponse(BaseModel):
    """Matcher output returned to the API caller."""

    model_config = ConfigDict(extra="forbid")

    matcher_mode: Literal["stub", "ml"]
    model_version: str | None
    total_matches: int = Field(ge=0)
    matches: list[MatchCandidate]

    @model_validator(mode="after")
    def validate_match_list(self) -> "MatchResponse":
        if self.total_matches != len(self.matches):
            raise ValueError("total_matches must equal the number of matches")
        scores = [candidate.score for candidate in self.matches]
        if scores != sorted(scores, reverse=True):
            raise ValueError("matches must be sorted by descending score")
        ids = [candidate.record_id for candidate in self.matches]
        if len(ids) != len(set(ids)):
            raise ValueError("candidate record_id values must be unique")
        for candidate in self.matches:
            if candidate.requires_review != (
                candidate.recommended_action is RecommendedAction.MANUAL_REVIEW
            ):
                raise ValueError("requires_review must match recommended_action")
            if candidate.safety_flags and not candidate.requires_review:
                raise ValueError("safety flags require manual review")
            if candidate.band is DecisionBand.REVIEW and not candidate.requires_review:
                raise ValueError("review band requires manual review")
        return self
