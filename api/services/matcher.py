"""Replaceable matcher interface and deterministic synthetic adapter."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar, Literal, Protocol

from api.schemas import CandidateEvidence

MatcherMode = Literal["stub", "ml"]
PatientInput = Mapping[str, object]
CandidateOutput = CandidateEvidence | Mapping[str, object]


class MatchingEngineUnavailable(RuntimeError):
    """Raised when the explicitly selected real matcher cannot run."""


class Matcher(Protocol):
    """Stable API-facing contract independent of Person 2's implementation."""

    @property
    def mode(self) -> MatcherMode: ...

    @property
    def model_version(self) -> str | None: ...

    def find_matches(
        self, record: PatientInput, k: int
    ) -> Sequence[CandidateOutput]: ...


class MatchingEngine(Protocol):
    """Expected minimal contract for a future real matching engine."""

    def find_matches(
        self, record: PatientInput, k: int
    ) -> Sequence[CandidateOutput]: ...


class StubMatcher:
    """Fixture-backed deterministic matcher for demonstrations and tests only."""

    mode: MatcherMode = "stub"
    model_version = None

    _fixtures: ClassVar[dict[str, tuple[dict[str, object], ...]]] = {
        "SYN_QUERY_HIGH": (
            {
                "record_id": "SYN_REC_001",
                "score": 0.97,
                "features": {
                    "name_similarity": 0.98,
                    "dob_match": True,
                    "phone_match": True,
                },
            },
        ),
        "SYN_QUERY_AMBIGUOUS": (
            {
                "record_id": "SYN_REC_010",
                "score": 0.84,
                "features": {"name_similarity": 0.91, "dob_match": True},
            },
            {
                "record_id": "SYN_REC_011",
                "score": 0.82,
                "features": {"name_similarity": 0.90, "dob_match": True},
            },
        ),
        "SYN_QUERY_LOW": (
            {
                "record_id": "SYN_REC_020",
                "score": 0.36,
                "features": {"name_similarity": 0.52},
            },
        ),
        "SYN_QUERY_CONFLICT": (
            {
                "record_id": "SYN_REC_050",
                "score": 0.98,
                "features": {
                    "name_exact_match": True,
                    "dob_match": True,
                    "identifier_conflict": True,
                },
            },
        ),
        # Synthetic lookalikes such as "Mira Patel" and "Mira Patil" belong
        # to separate fixture identities; only candidate IDs/features are emitted.
        "SYN_QUERY_LOOKALIKE": (
            {
                "record_id": "SYN_REC_030",
                "score": 0.78,
                "features": {"name_similarity": 0.96, "dob_match": False},
            },
            {
                "record_id": "SYN_REC_031",
                "score": 0.72,
                "features": {"name_similarity": 0.94, "dob_match": False},
            },
        ),
        # A query containing only its synthetic record ID represents the
        # missing-optional-fields demonstration scenario.
        "SYN_QUERY_MINIMAL": (
            {
                "record_id": "SYN_REC_040",
                "score": 0.63,
                "features": {"name_similarity": 0.66},
            },
        ),
        "SYN_QUERY_NONE": (),
    }

    def find_matches(self, record: PatientInput, k: int) -> Sequence[CandidateOutput]:
        """Return fixture candidates selected by an explicit synthetic query ID."""
        selector = record.get("record_id")
        if not isinstance(selector, str):
            return ()
        return tuple(dict(candidate) for candidate in self._fixtures.get(selector, ()))[
            :k
        ]


@dataclass(frozen=True)
class RealMatcher:
    """Adapter for the future matching engine; never substitutes the stub."""

    engine: MatchingEngine | None
    model_version: str | None = None
    mode: MatcherMode = "ml"

    def find_matches(self, record: PatientInput, k: int) -> Sequence[CandidateOutput]:
        if self.engine is None:
            raise MatchingEngineUnavailable(
                "the configured matching engine is unavailable"
            )
        return self.engine.find_matches(record, k)
