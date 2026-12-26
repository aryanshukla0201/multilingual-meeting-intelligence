
from __future__ import annotations

import math

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.services.temporal_candidates import (
    retrieve_temporal_candidates,
)

from app.services.temporal_safety import (
    relationship_safety_reasons,
)

from app.services.temporal_inference import (
    _event_text,
)

from app.models.entities import (
    Evidence,
    EvidenceType,
    Event,
    EventEvidence,
    EventRelationship,
    EventRelationshipType,
    Meeting,
    Transcript,
    TranscriptSegment,
)

from app.schemas.temporal_inference import (
    InferenceDisposition,
    InferenceMethod,
    TemporalInferenceRequest,
    TemporalRelationshipProposal,
    TemporalValidationResult,
    ValidationReason,
)

from app.services.temporal_candidates import (
    _snapshot,
)

from app.services.temporal_inference import (
    _historical_order_valid,
    _compatible_event_types,
    _valid_state_transition,
)

from app.services.temporal_service import (
    TemporalRelationshipError,
    _validate_relationship_scope,
)

from app.services.evidence_service import (
    EvidenceServiceError,
    _validate_meeting_ownership,
)

from app.settings import settings


VALIDATOR_VERSION = "temporal-validator-v1.1"


STATE_CHANGING_RELATIONSHIPS = {
    EventRelationshipType.SUPERSEDES,
    EventRelationshipType.CANCELS,
    EventRelationshipType.COMPLETES,
    EventRelationshipType.REOPENS,
}


def _valid_range(start, end) -> bool:
    if start is None or end is None:
        return False

    return (
        math.isfinite(start)
        and math.isfinite(end)
        and 0 <= start <= end
    )


def _validate_evidence_chain(
    db: Session,
    event: Event,
    evidence_ids: list[str],
) -> bool:
    if not evidence_ids:
        return False

    if len(evidence_ids) != len(set(evidence_ids)):
        return False

    if not _valid_range(
        event.start_time,
        event.end_time,
    ):
        return False

    for evidence_id in evidence_ids:
        evidence = db.get(
            Evidence,
            evidence_id,
        )

        if evidence is None:
            return False

        if evidence.meeting_id != event.meeting_id:
            return False

        # V1 validates transcript-backed relationships.
        if evidence.evidence_type != EvidenceType.TRANSCRIPT:
            return False

        if not evidence.transcript_segment_id:
            return False

        segment = db.get(
            TranscriptSegment,
            evidence.transcript_segment_id,
        )

        if segment is None:
            return False

        if segment.meeting_id != event.meeting_id:
            return False

        transcript = db.get(
            Transcript,
            segment.transcript_id,
        )

        if transcript is None:
            return False

        if transcript.meeting_id != event.meeting_id:
            return False

        try:
            _validate_meeting_ownership(
                db,
                event.meeting_id,
                evidence.transcript_segment_id,
                evidence.speaker_id,
                evidence.media_asset_id,
            )
        except EvidenceServiceError:
            return False

        if not _valid_range(
            segment.start_time,
            segment.end_time,
        ):
            return False

        if not _valid_range(
            evidence.start_time,
            evidence.end_time,
        ):
            return False

        if not (
            segment.start_time
            <= evidence.start_time
            <= evidence.end_time
            <= segment.end_time
        ):
            return False

        if not (
            event.start_time
            <= evidence.start_time
            <= evidence.end_time
            <= event.end_time
        ):
            return False

        if not segment.text or not segment.text.strip():
            return False

        if not evidence.content or not evidence.content.strip():
            return False

        # Evidence must contain an actual transcript excerpt.
        if evidence.content.strip() not in segment.text.strip():
            return False

        links = db.scalars(
            select(EventEvidence).where(
                EventEvidence.event_id == event.id,
                EventEvidence.evidence_id == evidence.id,
            )
        ).all()

        if not links:
            return False

        for link in links:
            if (
                link.transcript_segment_id
                != segment.id
            ):
                return False

            if not _valid_range(
                link.evidence_start,
                link.evidence_end,
            ):
                return False

            if not (
                evidence.start_time
                <= link.evidence_start
                <= link.evidence_end
                <= evidence.end_time
            ):
                return False

    return True


def validate_temporal_proposal(
    db: Session,
    request: TemporalInferenceRequest,
    proposal: TemporalRelationshipProposal,
) -> TemporalValidationResult:

    def finish(
        disposition,
        reason=None,
        existing_id=None,
        requires_review=False,
    ):
        return TemporalValidationResult(
            source_event_id=proposal.source_event_id,
            target_event_id=proposal.target_event_id,
            disposition=disposition,
            reasons=[reason] if reason else [],
            existing_relationship_id=existing_id,
            requires_review=requires_review,
            validator_version=VALIDATOR_VERSION,
        )

    def reject(reason):
        return finish(
            InferenceDisposition.REJECTED,
            reason,
        )

    def abstain(reason, requires_review=False):
        return finish(
            InferenceDisposition.ABSTAINED,
            reason,
            requires_review=requires_review,
        )

    # Revalidate mutable Pydantic objects.
    try:
        proposal = (
            TemporalRelationshipProposal.model_validate(
                proposal.model_dump()
            )
        )
    except (ValueError, TypeError):
        return reject(
            ValidationReason.INVALID_PROPOSAL
        )

    if (
        proposal.disposition
        != InferenceDisposition.PROPOSED
    ):
        return reject(
            ValidationReason.INVALID_PROPOSAL
        )

    if (
        proposal.source_event_id
        == proposal.target_event_id
    ):
        return reject(
            ValidationReason.SELF_REFERENCE
        )

    if proposal.source_event_id != request.event_id:
        return reject(
            ValidationReason.INVALID_PROPOSAL
        )

    source = db.get(
        Event,
        proposal.source_event_id,
    )

    if source is None:
        return reject(
            ValidationReason.SOURCE_NOT_FOUND
        )

    target = db.get(
        Event,
        proposal.target_event_id,
    )

    if target is None:
        return reject(
            ValidationReason.TARGET_NOT_FOUND
        )

    if source.meeting_id != request.meeting_id:
        return reject(
            ValidationReason.SOURCE_MEETING_MISMATCH
        )

    if (
        source.meeting_id != target.meeting_id
        and not request.include_cross_meeting
    ):
        return reject(
            ValidationReason.CROSS_MEETING_DISABLED
        )

    source_meeting = db.get(
        Meeting,
        source.meeting_id,
    )

    target_meeting = db.get(
        Meeting,
        target.meeting_id,
    )

    if source_meeting is None or target_meeting is None:
        return reject(
            ValidationReason.MEETING_NOT_FOUND
        )

    try:
        _validate_relationship_scope(
            db,
            source,
            target,
        )
    except TemporalRelationshipError:
        return reject(
            ValidationReason.SCOPE_MISMATCH
        )

    try:
        source_snapshot = _snapshot(
            source,
            source_meeting,
        )

        target_snapshot = _snapshot(
            target,
            target_meeting,
        )

        chronology_valid = _historical_order_valid(
            source_snapshot,
            target_snapshot,
        )
    except (ValueError, TypeError, OverflowError):
        return reject(
            ValidationReason.INVALID_CHRONOLOGY
        )

    if not chronology_valid:
        return reject(
            ValidationReason.INVALID_CHRONOLOGY
        )

    if not _validate_evidence_chain(
        db,
        source,
        proposal.source_evidence_ids,
    ):
        return reject(
            ValidationReason.SOURCE_EVIDENCE_INVALID
        )

    if not _validate_evidence_chain(
        db,
        target,
        proposal.target_evidence_ids,
    ):
        return reject(
            ValidationReason.TARGET_EVIDENCE_INVALID
        )

    relationship_type = proposal.relationship_type

    if relationship_type in STATE_CHANGING_RELATIONSHIPS:
        safety_reasons = relationship_safety_reasons(
            source_text=_event_text(source_snapshot),
            target_text=_event_text(target_snapshot),
        )

        if safety_reasons:
            return abstain(
                ValidationReason.SEMANTIC_SAFETY_VIOLATION
            )

    if not _compatible_event_types(
        relationship_type,
        source_snapshot,
        target_snapshot,
    ):
        return reject(
            ValidationReason.INCOMPATIBLE_EVENT_TYPES
        )

    # Check existing relationships before state transitions.
    # A previously persisted relationship may have changed
    # the target's temporal state already.
    existing = db.scalars(
        select(EventRelationship).where(
            EventRelationship.source_event_id == source.id,
            EventRelationship.target_event_id == target.id,
        )
    ).all()

    for relationship in existing:
        if (
            relationship.relationship_type
            == relationship_type
        ):
            return finish(
                InferenceDisposition.REJECTED,
                ValidationReason.DUPLICATE_RELATIONSHIP,
                existing_id=relationship.id,
            )

    for relationship in existing:
        if (
            relationship.relationship_type
            in STATE_CHANGING_RELATIONSHIPS
            and relationship_type
            in STATE_CHANGING_RELATIONSHIPS
        ):
            return finish(
                InferenceDisposition.REJECTED,
                ValidationReason.CONFLICTING_RELATIONSHIP,
                existing_id=relationship.id,
            )

    if not _valid_state_transition(
        relationship_type,
        target_snapshot,
    ):
        return reject(
            ValidationReason.INVALID_STATE_TRANSITION
        )

    candidates = retrieve_temporal_candidates(
        db,
        request,
    )

    if len(candidates) >= request.max_candidates:
        return abstain(
            ValidationReason.CANDIDATE_LIMIT_REACHED
        )

    candidate_ids = {
        candidate.event.event_id
        for candidate in candidates
    }

    if target.id not in candidate_ids:
        return reject(
            ValidationReason.TARGET_NOT_IN_CANDIDATES
        )

    threshold = (
        settings.temporal_deterministic_min_confidence
        if proposal.method == InferenceMethod.DETERMINISTIC
        else settings.temporal_inference_min_confidence
    )

    if not (
        math.isfinite(threshold)
        and 0 <= threshold <= 1
        and math.isfinite(proposal.confidence)
    ):
        return reject(
            ValidationReason.INVALID_PROPOSAL
        )

    if proposal.confidence < threshold:
        return abstain(
            ValidationReason.CONFIDENCE_BELOW_THRESHOLD
        )

    if (
        proposal.method == InferenceMethod.LLM_ASSISTED
        and relationship_type in STATE_CHANGING_RELATIONSHIPS
        and settings.temporal_llm_state_change_requires_review
    ):
        return abstain(
            ValidationReason.REVIEW_REQUIRED,
            requires_review=True,
        )

    return finish(
        InferenceDisposition.ACCEPTED
    )
