
from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.entities import (
    EventRelationshipType,
    EventTemporalState,
    EventType,
)


class InferenceMethod(StrEnum):
    DETERMINISTIC = "DETERMINISTIC"
    LLM_ASSISTED = "LLM_ASSISTED"


class InferenceDisposition(StrEnum):
    PROPOSED = "PROPOSED"
    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"
    ABSTAINED = "ABSTAINED"


class TemporalEventSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    event_id: str
    meeting_id: str
    event_type: EventType
    temporal_state: EventTemporalState

    title: str | None = None
    subject: str | None = None
    predicate: str | None = None
    value: str | None = None

    original_text: str
    translated_text: str | None = None
    language: str | None = None

    start_time: float = Field(ge=0)
    end_time: float = Field(ge=0)

    observed_at: datetime | None = None
    effective_at: datetime | None = None
    due_at: datetime | None = None
    occurred_at: datetime | None = None

    confidence: float | None = Field(
        default=None, ge=0, le=1
    )

    @model_validator(mode="after")
    def validate_time_range(self):
        if self.end_time < self.start_time:
            raise ValueError(
                "end_time cannot precede start_time"
            )
        return self


class TemporalCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event: TemporalEventSnapshot
    relevance_score: float = Field(ge=0, le=1)
    same_meeting: bool
    retrieval_reasons: list[str] = Field(
        default_factory=list
    )


class TemporalInferenceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    meeting_id: str
    event_id: str
    max_candidates: int = Field(default=20, ge=1, le=100)
    include_cross_meeting: bool = True


class TemporalRelationshipProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_event_id: str
    target_event_id: str
    relationship_type: EventRelationshipType

    confidence: float = Field(ge=0, le=1)
    rationale: str = Field(min_length=1, max_length=2000)

    method: InferenceMethod
    disposition: InferenceDisposition = (
        InferenceDisposition.PROPOSED
    )

    source_evidence_ids: list[str] = Field(
        default_factory=list
    )
    target_evidence_ids: list[str] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def validate_relationship(self):
        if self.source_event_id == self.target_event_id:
            raise ValueError(
                "Temporal relationships cannot reference themselves"
            )
        return self


class TemporalInferenceResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_event_id: str
    meeting_id: str

    candidate_count: int = Field(default=0, ge=0)

    proposals: list[TemporalRelationshipProposal] = Field(
        default_factory=list
    )

    abstention_reasons: list[str] = Field(
        default_factory=list
    )

    validation_results: list[TemporalValidationResult] = Field(
        default_factory=list
    )

    engine_version: str = "temporal-v1"


class LLMTemporalProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_event_id: str = Field(
        min_length=1,
        max_length=100,
    )

    relationship_type: EventRelationshipType

    confidence: float = Field(
        ge=0,
        le=1,
        allow_inf_nan=False,
    )

    rationale: str = Field(
        min_length=1,
        max_length=2000,
    )


class LLMTemporalInferenceOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    proposal: LLMTemporalProposal | None

    abstention_reason: str | None = Field(
        default=None,
        max_length=2000,
    )

    @model_validator(mode="after")
    def validate_output(self):
        if self.proposal is None:
            if not (
                self.abstention_reason
                and self.abstention_reason.strip()
            ):
                raise ValueError(
                    "Abstention requires a reason"
                )

        elif self.abstention_reason is not None:
            raise ValueError(
                "A proposal cannot include an abstention reason"
            )

        return self


class ValidationReason(StrEnum):
    INVALID_PROPOSAL = "INVALID_PROPOSAL"
    SOURCE_NOT_FOUND = "SOURCE_NOT_FOUND"
    TARGET_NOT_FOUND = "TARGET_NOT_FOUND"
    SOURCE_MEETING_MISMATCH = "SOURCE_MEETING_MISMATCH"
    MEETING_NOT_FOUND = "MEETING_NOT_FOUND"
    SELF_REFERENCE = "SELF_REFERENCE"
    SCOPE_MISMATCH = "SCOPE_MISMATCH"
    INVALID_CHRONOLOGY = "INVALID_CHRONOLOGY"
    CROSS_MEETING_DISABLED = "CROSS_MEETING_DISABLED"
    SOURCE_EVIDENCE_INVALID = "SOURCE_EVIDENCE_INVALID"
    TARGET_EVIDENCE_INVALID = "TARGET_EVIDENCE_INVALID"
    INCOMPATIBLE_EVENT_TYPES = "INCOMPATIBLE_EVENT_TYPES"
    INVALID_STATE_TRANSITION = "INVALID_STATE_TRANSITION"
    CONFIDENCE_BELOW_THRESHOLD = "CONFIDENCE_BELOW_THRESHOLD"
    DUPLICATE_RELATIONSHIP = "DUPLICATE_RELATIONSHIP"
    CONFLICTING_RELATIONSHIP = "CONFLICTING_RELATIONSHIP"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    CANDIDATE_LIMIT_REACHED = "CANDIDATE_LIMIT_REACHED"
    TARGET_NOT_IN_CANDIDATES = "TARGET_NOT_IN_CANDIDATES"
    SEMANTIC_SAFETY_VIOLATION = "SEMANTIC_SAFETY_VIOLATION"


class TemporalValidationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_event_id: str
    target_event_id: str

    disposition: InferenceDisposition

    reasons: list[ValidationReason] = Field(
        default_factory=list
    )

    existing_relationship_id: str | None = None

    requires_review: bool = False

    validator_version: str = "temporal-validator-v1"

    @property
    def accepted(self) -> bool:
        return (
            self.disposition
            == InferenceDisposition.ACCEPTED
        )

TemporalInferenceResult.model_rebuild()


class PersistenceStatus(StrEnum):
    CREATED = "CREATED"
    REUSED = "REUSED"
    SKIPPED = "SKIPPED"


class TemporalPersistenceResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_event_id: str
    target_event_id: str

    status: PersistenceStatus

    relationship_id: str | None = None

    relationship_type: EventRelationshipType

    previous_state: EventTemporalState | None = None
    current_state: EventTemporalState | None = None

    reasons: list[str] = Field(default_factory=list)

    persistence_version: str = "temporal-persistence-v1"


class TemporalEventProcessingResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str

    candidate_count: int = 0
    proposal_count: int = 0

    persistence_results: list[TemporalPersistenceResult] = Field(
        default_factory=list
    )

    abstention_reasons: list[str] = Field(
        default_factory=list
    )


class MeetingTemporalProcessingResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    meeting_id: str
    extraction_run_id: str

    events_processed: int = 0
    proposals_generated: int = 0

    relationships_created: int = 0
    relationships_reused: int = 0
    relationships_skipped: int = 0

    events_abstained: int = 0

    event_results: list[TemporalEventProcessingResult] = Field(
        default_factory=list
    )

    engine_version: str = "temporal-orchestrator-v1"


class TemporalInferenceAPIRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(
        min_length=1,
        max_length=100,
    )

    max_candidates: int = Field(
        default=20,
        ge=1,
        le=100,
    )

    include_cross_meeting: bool = True

    enable_llm: bool = False


class TemporalProcessingAPIRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    extraction_run_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
    )

    max_candidates: int = Field(
        default=20,
        ge=1,
        le=100,
    )

    include_cross_meeting: bool = True


class TemporalTimelineEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event: TemporalEventSnapshot

    incoming_relationship_count: int = Field(
        default=0, ge=0
    )

    outgoing_relationship_count: int = Field(
        default=0, ge=0
    )


class MeetingTemporalTimeline(BaseModel):
    model_config = ConfigDict(extra="forbid")

    meeting_id: str
    extraction_run_id: str | None = None

    total: int = Field(default=0, ge=0)
    limit: int
    offset: int

    entries: list[TemporalTimelineEntry] = Field(
        default_factory=list
    )


class MeetingTemporalSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    meeting_id: str
    extraction_run_id: str | None = None

    total_events: int = 0

    active_events: int = 0
    superseded_events: int = 0
    cancelled_events: int = 0
    completed_events: int = 0
    reopened_events: int = 0

    total_relationships: int = 0
    same_meeting_relationships: int = 0
    cross_meeting_relationships: int = 0

    relationship_type_counts: dict[str, int] = Field(
        default_factory=dict
    )

    has_meeting_timestamp: bool = False
