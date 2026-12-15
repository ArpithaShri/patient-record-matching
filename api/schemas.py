"""Request and response schemas for the API."""

from datetime import UTC, date, datetime
from enum import StrEnum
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

FeatureValue = bool | FiniteFloat | list[str] | None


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
    """Patient fields accepted in API and teammate dataset vocabularies."""

    model_config = ConfigDict(extra="forbid")

    record_id: str | None = Field(default=None, max_length=128)
    source_record_id: str | None = Field(default=None, max_length=128, exclude=True)
    first_name: str | None = Field(default=None, max_length=128)
    middle_name: str | None = Field(default=None, max_length=128)
    last_name: str | None = Field(default=None, max_length=128)
    full_name: str | None = Field(default=None, max_length=256)
    patient_name: str | None = Field(default=None, max_length=256, exclude=True)
    date_of_birth: date | str | None = None
    dob: str | None = Field(default=None, max_length=32, exclude=True)
    date_of_birth_raw: str | None = Field(default=None, max_length=32, exclude=True)
    gender: str | None = Field(default=None, max_length=64)
    sex: str | None = Field(default=None, max_length=64, exclude=True)
    gender_raw: str | None = Field(default=None, max_length=64, exclude=True)
    phone_number: str | None = Field(default=None, max_length=64)
    contact_phone: str | None = Field(default=None, max_length=64, exclude=True)
    phone_number_raw: str | None = Field(default=None, max_length=64, exclude=True)
    address: str | None = Field(default=None, max_length=512)
    residential_address: str | None = Field(default=None, max_length=512, exclude=True)
    address_raw: str | None = Field(default=None, max_length=512, exclude=True)
    postal_code: str | None = Field(default=None, max_length=32)
    # These are intentionally separate: an unclassified raw value may be full,
    # masked, or partial; the partial field is explicitly identified as partial.
    insurance_member_number: str | None = Field(default=None, max_length=128)
    insurance_member_number_raw: str | None = Field(
        default=None, max_length=128, exclude=True
    )
    insurance_member_partial: str | None = Field(default=None, max_length=128)
    insurance_partial_id: str | None = Field(
        default=None, max_length=128, exclude=True
    )
    source_system: str | None = Field(default=None, max_length=128)
    record_date: str | None = Field(default=None, max_length=32)
    visit_timestamp: str | None = Field(default=None, max_length=64)
    email_address: str | None = Field(default=None, max_length=320)
    k: Annotated[StrictInt, Field(ge=1, le=50)] = 5

    @field_validator(
        "record_id",
        "source_record_id",
        "first_name",
        "middle_name",
        "last_name",
        "full_name",
        "patient_name",
        "dob",
        "date_of_birth_raw",
        "gender",
        "sex",
        "gender_raw",
        "phone_number",
        "contact_phone",
        "phone_number_raw",
        "address",
        "residential_address",
        "address_raw",
        "postal_code",
        "insurance_member_number",
        "insurance_member_number_raw",
        "insurance_member_partial",
        "insurance_partial_id",
        "source_system",
        "record_date",
        "visit_timestamp",
        "email_address",
    )
    @classmethod
    def reject_blank_strings(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("must not be blank")
        return value

    @field_validator("date_of_birth", "dob", "date_of_birth_raw")
    @classmethod
    def reject_future_date_of_birth(
        cls, value: date | str | None
    ) -> date | str | None:
        parsed = value
        if isinstance(value, str):
            try:
                parsed = date.fromisoformat(value)
            except ValueError:
                if (
                    len(value) == 10
                    and value[4] == "-"
                    and value[7] == "-"
                ):
                    raise ValueError("date_of_birth must be a valid ISO date") from None
                return value
        if isinstance(parsed, date) and parsed > datetime.now(UTC).date():
            raise ValueError("date_of_birth must not be in the future")
        return value

    @model_validator(mode="after")
    def aliases_must_agree(self) -> "MatchRequest":
        self._require_same_values("record_id", self.record_id, self.source_record_id)
        self._require_same_values("full_name", self.full_name, self.patient_name)
        self._require_same_values(
            "date_of_birth",
            self.date_of_birth,
            self.dob,
            self.date_of_birth_raw,
        )
        self._require_same_values("gender", self.gender, self.sex, self.gender_raw)
        self._require_same_values(
            "phone_number",
            self.phone_number,
            self.contact_phone,
            self.phone_number_raw,
        )
        self._require_same_values(
            "address",
            self.address,
            self.residential_address,
            self.address_raw,
        )
        self._require_same_values(
            "insurance_member_number",
            self.insurance_member_number,
            self.insurance_member_number_raw,
        )
        self._require_same_values(
            "insurance_member_partial",
            self.insurance_member_partial,
            self.insurance_partial_id,
        )
        return self

    @staticmethod
    def _require_same_values(*named_values: object) -> None:
        label, *values = named_values
        present = [value for value in values if value is not None]
        if len(present) > 1:
            first = present[0]
            for value in present[1:]:
                if isinstance(first, date) and isinstance(value, str):
                    try:
                        equal = first == date.fromisoformat(value)
                    except ValueError:
                        equal = False
                elif isinstance(value, date) and isinstance(first, str):
                    try:
                        equal = value == date.fromisoformat(first)
                    except ValueError:
                        equal = False
                else:
                    equal = value == first
                if not equal:
                    raise ValueError(f"conflicting values supplied for {label} aliases")

    def to_matcher_record(self) -> dict[str, object]:
        """Translate teammate column names while retaining legacy API fields."""
        record = self.model_dump(
            mode="json",
            exclude={
                "k",
                "source_record_id",
                "patient_name",
                "dob",
                "date_of_birth_raw",
                "sex",
                "gender_raw",
                "contact_phone",
                "phone_number_raw",
                "residential_address",
                "address_raw",
                "insurance_member_number_raw",
                "insurance_partial_id",
            },
            exclude_none=True,
        )
        mappings = (
            ("record_id", self.source_record_id),
            ("full_name", self.patient_name),
            ("date_of_birth", self.dob),
            ("date_of_birth", self.date_of_birth_raw),
            ("gender", self.sex),
            ("gender", self.gender_raw),
            ("phone_number", self.contact_phone),
            ("phone_number", self.phone_number_raw),
            ("address", self.residential_address),
            ("address", self.address_raw),
            ("insurance_member_number", self.insurance_member_number_raw),
            ("insurance_member_partial", self.insurance_partial_id),
        )
        for field, value in mappings:
            if value is not None:
                record.setdefault(field, value)

        # The matching feature contract uses patient_name and source_record_id.
        if self.source_record_id is not None:
            record["source_record_id"] = self.source_record_id
        if self.patient_name is not None:
            record["patient_name"] = self.patient_name
        elif self.full_name is not None:
            record["patient_name"] = self.full_name
        return record

    @model_validator(mode="after")
    def require_identifying_value(self) -> "MatchRequest":
        identifying_fields = (
            self.record_id,
            self.source_record_id,
            self.first_name,
            self.middle_name,
            self.last_name,
            self.full_name,
            self.patient_name,
            self.date_of_birth,
            self.dob,
            self.date_of_birth_raw,
            self.phone_number,
            self.address,
            self.postal_code,
            self.insurance_member_partial,
            self.insurance_partial_id,
            self.insurance_member_number,
            self.insurance_member_number_raw,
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
    features: dict[str, FeatureValue] = Field(default_factory=dict)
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
    features: dict[str, FeatureValue] = Field(default_factory=dict)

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


class ReviewStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class MergeStatus(StrEnum):
    NOT_STARTED = "not_started"
    LINK_PENDING = "link_pending"
    NOT_APPLICABLE = "not_applicable"


class ReviewDecisionRequest(BaseModel):
    """Reviewer decision payload; reviewer identity comes from authentication."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal["approve", "reject"]
    decision_reason: str = Field(min_length=1, max_length=2000)
    target_entity_id: str | None = Field(default=None, max_length=64)

    @field_validator("decision_reason")
    @classmethod
    def require_nonblank_justification(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("decision_reason must not be blank")
        return value.strip()

    @field_validator("target_entity_id")
    @classmethod
    def validate_target_entity_id(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("target_entity_id must not be blank")
        return value.strip() if value is not None else None


class ReviewEnqueueRequest(BaseModel):
    """Service input that preserves matching evidence for human assessment."""

    model_config = ConfigDict(extra="forbid")

    record_a: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
    record_b: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
    target_entity_id: str | None = Field(default=None, max_length=64)
    run_id: str | None = Field(default=None, max_length=128)
    score: Annotated[FiniteFloat, Field(ge=0, le=1)]
    raw_band: DecisionBand
    recommended_action: RecommendedAction
    reasons: list[Reason] = Field(default_factory=list)
    safety_flags: list[ReasonCode] = Field(default_factory=list)
    features: dict[str, FeatureValue] = Field(default_factory=dict)
    model_version: str | None = None
    matcher_mode: Literal["stub", "ml"]
    is_synthetic: bool = False

    @field_validator("score", mode="before")
    @classmethod
    def reject_boolean_score(cls, value: object) -> object:
        if isinstance(value, bool):
            raise PydanticCustomError("boolean_score", "score must not be a boolean")
        return value

    @model_validator(mode="after")
    def validate_review_pair_and_action(self) -> "ReviewEnqueueRequest":
        if self.record_a == self.record_b:
            raise ValueError("record_a and record_b must be different")
        if self.recommended_action is not RecommendedAction.MANUAL_REVIEW:
            raise ValueError(
                "only candidates recommended for manual review can be queued"
            )
        return self


class ReviewAuditEvent(BaseModel):
    """Immutable audit event for one successful review decision."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    event_id: str = Field(pattern=r"^[0-9a-fA-F-]{36}$")
    review_id: str = Field(pattern=r"^[0-9a-fA-F-]{36}$")
    previous_status: ReviewStatus
    new_status: Literal[ReviewStatus.APPROVED, ReviewStatus.REJECTED]
    reviewer_id: str = Field(min_length=1, max_length=128)
    decision_reason: str = Field(min_length=1, max_length=2000)
    timestamp: datetime
    model_version: str | None = None

    @field_validator("timestamp")
    @classmethod
    def require_aware_event_timestamp(cls, value: datetime) -> datetime:
        if (
            value.tzinfo is None
            or value.utcoffset() is None
            or value.utcoffset().total_seconds() != 0
        ):
            raise ValueError("timestamp must be timezone-aware UTC")
        return value


class ReviewRecord(BaseModel):
    """Review request and its current decision plus preserved match evidence."""

    model_config = ConfigDict(extra="forbid")

    review_id: str = Field(pattern=r"^[0-9a-fA-F-]{36}$")
    record_a: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
    record_b: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
    target_entity_id: str | None = None
    assigned_entity_id: str | None = None
    run_id: str | None = None
    score: Annotated[FiniteFloat, Field(ge=0, le=1)]
    raw_band: DecisionBand
    recommended_action: RecommendedAction
    reason_codes: list[ReasonCode]
    reasons: list[Reason]
    safety_flags: list[ReasonCode]
    features: dict[str, FeatureValue]
    model_version: str | None
    matcher_mode: Literal["stub", "ml"]
    is_synthetic: bool
    status: ReviewStatus
    created_at: datetime
    reviewed_at: datetime | None = None
    reviewer_id: str | None = None
    decision_reason: str | None = None
    merge_status: MergeStatus = MergeStatus.NOT_STARTED
    reconciliation_status: Literal[
        "not_started", "pending", "completed", "failed", "not_applicable"
    ] = "not_started"
    reconciled_at: datetime | None = None
    reconciliation_error: str | None = None
    audit_history: list[ReviewAuditEvent] = Field(default_factory=list)

    @field_validator("created_at", "reviewed_at", "reconciled_at")
    @classmethod
    def require_aware_review_timestamps(cls, value: datetime | None) -> datetime | None:
        if value is not None and (
            value.tzinfo is None
            or value.utcoffset() is None
            or value.utcoffset().total_seconds() != 0
        ):
            raise ValueError("timestamps must be timezone-aware UTC")
        return value

    @model_validator(mode="after")
    def validate_pair_and_decision_fields(self) -> "ReviewRecord":
        if self.record_a == self.record_b:
            raise ValueError("record_a and record_b must be different")
        if self.status is ReviewStatus.PENDING and any(
            value is not None
            for value in (self.reviewed_at, self.reviewer_id, self.decision_reason)
        ):
            raise ValueError("pending reviews cannot contain decision fields")
        if self.status is ReviewStatus.APPROVED and (
            self.reviewed_at is None
            or self.reviewer_id is None
            or self.decision_reason is None
            or self.merge_status is not MergeStatus.LINK_PENDING
        ):
            raise ValueError(
                "approved reviews require a recorded decision and pending link"
            )
        if self.status is ReviewStatus.REJECTED and (
            self.reviewed_at is None
            or self.reviewer_id is None
            or self.decision_reason is None
            or self.merge_status is not MergeStatus.NOT_APPLICABLE
        ):
            raise ValueError("rejected reviews require a recorded decision")
        return self


class ReviewListResponse(BaseModel):
    """Paginated queue page with its total matching count and persistence mode."""

    model_config = ConfigDict(extra="forbid")

    items: list[ReviewRecord]
    total: int = Field(ge=0)
    limit: int = Field(ge=1, le=100)
    offset: int = Field(ge=0)
    repository_mode: Literal["memory", "postgres"]


class BatchLinkRequest(BaseModel):
    """Batch of incoming patient records to resolve incrementally."""

    model_config = ConfigDict(extra="forbid")

    batch_id: str | None = Field(default=None, min_length=1, max_length=128)
    run_id: str | None = Field(default=None, min_length=1, max_length=128)
    records: list[MatchRequest] = Field(min_length=1, max_length=5000)
    enqueue_reviews: bool = True
    persist: bool = True


class BatchLinkDecisionItem(BaseModel):
    """Incremental entity-linking decision for one incoming record."""

    model_config = ConfigDict(extra="forbid")

    source_record_id: str
    outcome: Literal["AUTO_LINK", "MANUAL_REVIEW", "NEW_ENTITY"]
    assigned_entity_id: str | None = None
    matched_record_id: str | None = None
    score: float | None = None
    raw_band: DecisionBand | None = None
    review_id: str | None = None
    safety_flags: list[ReasonCode] = Field(default_factory=list)
    reason_codes: list[ReasonCode] = Field(default_factory=list)
    decision_reason: str
    candidate_count: int = Field(ge=0)
    reused_from_checkpoint: bool = False


class BatchLinkResponse(BaseModel):
    """Summary and per-record decisions returned by ``POST /link-batch``."""

    model_config = ConfigDict(extra="forbid")

    batch_id: str
    run_id: str | None = None
    status: str
    model_version: str | None
    total_records: int = Field(ge=0)
    auto_linked: int = Field(ge=0)
    manual_review: int = Field(ge=0)
    new_entities: int = Field(ge=0)
    enqueued_reviews: int = Field(ge=0)
    persisted_to_postgres: bool = False
    decisions: list[BatchLinkDecisionItem]


class ReconciliationRunRequest(BaseModel):
    """Optional filter for reconciling decided review items into EntityIndex."""

    model_config = ConfigDict(extra="forbid")

    review_ids: list[str] | None = None
    run_id: str | None = Field(default=None, min_length=1, max_length=128)
    persist: bool = True


class ReconciliationItemStatus(BaseModel):
    """Outcome of reconciling a single approved or rejected review decision."""

    model_config = ConfigDict(extra="forbid")

    review_id: str
    record_id: str
    decision: Literal["approved", "rejected"]
    action: str
    assigned_entity_id: str | None = None
    reconciliation_status: Literal["completed", "failed"]
    error: str | None = None


class ReconciliationRunResponse(BaseModel):
    """Aggregate reconciliation summary returned by ``POST /reviews/reconcile``."""

    model_config = ConfigDict(extra="forbid")

    processed: int = Field(ge=0)
    approved_linked: int = Field(ge=0)
    rejected_kept_separate: int = Field(ge=0)
    idempotent_replays: int = Field(ge=0)
    failed: int = Field(ge=0)
    persisted_to_postgres: bool = False
    items: list[ReconciliationItemStatus] = Field(default_factory=list)


class EntitySummary(BaseModel):
    """Compact summary of one resolved patient entity."""

    model_config = ConfigDict(extra="forbid")

    entity_id: str
    record_ids: list[str]
    record_count: int = Field(ge=1)


class EntityListResponse(BaseModel):
    """Paginated list of resolved patient entities."""

    model_config = ConfigDict(extra="forbid")

    items: list[EntitySummary]
    total: int = Field(ge=0)
    limit: int = Field(ge=1, le=200)
    offset: int = Field(ge=0)
    run_id: str | None = None


class EntityDetailResponse(BaseModel):
    """Detailed view of one patient entity and its assigned records."""

    model_config = ConfigDict(extra="forbid")

    entity_id: str
    run_id: str | None = None
    record_count: int = Field(ge=1)
    record_ids: list[str]
    records: list[dict[str, object]]
    metadata: dict[str, dict[str, object]] = Field(default_factory=dict)
