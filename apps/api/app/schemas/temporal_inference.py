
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
