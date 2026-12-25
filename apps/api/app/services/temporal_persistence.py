
from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.services.temporal_candidates import _snapshot

from app.services.temporal_inference import (
    _historical_order_valid,
)

from app.models.entities import (
    Event,
    EventRelationship,
    EventTemporalState,
    Meeting,
)

from app.schemas.temporal_inference import (
    InferenceDisposition,
    InferenceMethod,
    PersistenceStatus,
    TemporalInferenceRequest,
    TemporalPersistenceResult,
    TemporalRelationshipProposal,
    ValidationReason,
)

from app.services.temporal_service import (
    create_event_relationship,
)

from app.services.temporal_validator import (
    STATE_CHANGING_RELATIONSHIPS,
    validate_temporal_proposal,
)

from app.services.temporal_inference import (
    infer_temporal_relationships,
)


PERSISTENCE_VERSION = "temporal-persistence-v1"


def _lock_events(
    db: Session,
    event_ids: list[str],
) -> dict[str, Event]:

    statement = (
        select(Event)
        .where(Event.id.in_(event_ids))
        .order_by(Event.id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )

    events = db.scalars(statement).all()

    return {
        event.id: event
        for event in events
    }


def _lock_meetings(
    db: Session,
    meeting_ids: list[str],
) -> None:

    statement = (
        select(Meeting)
        .where(Meeting.id.in_(meeting_ids))
        .order_by(Meeting.id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )

    db.scalars(statement).all()


def _has_newer_state_transition(
    db: Session,
    source: Event,
    target: Event,
) -> bool:

    relationships = db.scalars(
        select(EventRelationship).where(
            EventRelationship.target_event_id == target.id,
            EventRelationship.relationship_type.in_(
                STATE_CHANGING_RELATIONSHIPS
            ),
        )
    ).all()

    source_meeting = db.get(
        Meeting,
        source.meeting_id,
    )

    if source_meeting is None:
        return True

    source_snapshot = _snapshot(
        source,
        source_meeting,
    )

    for relationship in relationships:

        previous_source = db.get(
            Event,
            relationship.source_event_id,
            populate_existing=True,
        )

        if previous_source is None:
            return True

        if previous_source.id == source.id:
            continue

        previous_meeting = db.get(
            Meeting,
            previous_source.meeting_id,
            populate_existing=True,
        )

        if previous_meeting is None:
            return True

        previous_snapshot = _snapshot(
            previous_source,
            previous_meeting,
        )

        if not _historical_order_valid(
            source_snapshot,
            previous_snapshot,
        ):
            return True

    return False


def persist_temporal_proposal(
    db: Session,
    request: TemporalInferenceRequest,
    proposal: TemporalRelationshipProposal,
) -> TemporalPersistenceResult:

    def finish(
        status,
        relationship_id=None,
        previous_state=None,
        current_state=None,
        reasons=None,
    ):
        return TemporalPersistenceResult(
            source_event_id=proposal.source_event_id,
            target_event_id=proposal.target_event_id,
            relationship_type=proposal.relationship_type,
            status=status,
            relationship_id=relationship_id,
            previous_state=previous_state,
            current_state=current_state,
            reasons=reasons or [],
            persistence_version=PERSISTENCE_VERSION,
        )

    def skip(reason):
        return finish(
            PersistenceStatus.SKIPPED,
            reasons=[reason],
        )

    # Only validated proposals enter the write path.
    if (
        proposal.disposition
        != InferenceDisposition.ACCEPTED
    ):
        return skip("PROPOSAL_NOT_ACCEPTED")

    # Never trust a mutable proposal without revalidation.
    try:
        proposal = TemporalRelationshipProposal.model_validate(
            proposal.model_dump()
        )
    except (ValueError, TypeError):
        return skip("INVALID_PROPOSAL")

    # A savepoint keeps the relationship and state
    # transition atomic without committing caller work.
    with db.begin_nested():

        events = _lock_events(
            db,
            [
                proposal.source_event_id,
                proposal.target_event_id,
            ],
        )

        source = events.get(
            proposal.source_event_id
        )

        target = events.get(
            proposal.target_event_id
        )

        if source is None or target is None:
            return skip("EVENT_NOT_FOUND")

        _lock_meetings(
            db,
            list({
                source.meeting_id,
                target.meeting_id,
            }),
        )

        previous_state = EventTemporalState(
            target.temporal_state
        )

        # The validator expects a raw PROPOSED object.
        raw_proposal = proposal.model_copy(
            update={
                "disposition": InferenceDisposition.PROPOSED,
            }
        )

        validation = validate_temporal_proposal(
            db,
            request,
            raw_proposal,
        )

        if (
            ValidationReason.DUPLICATE_RELATIONSHIP
            in validation.reasons
            and validation.existing_relationship_id
        ):
            return finish(
                PersistenceStatus.REUSED,
                relationship_id=(
                    validation.existing_relationship_id
                ),
                previous_state=previous_state,
                current_state=previous_state,
                reasons=["RELATIONSHIP_ALREADY_EXISTS"],
            )

        if not validation.accepted:
            return finish(
                PersistenceStatus.SKIPPED,
                previous_state=previous_state,
                current_state=previous_state,
                reasons=[
                    reason.value
                    for reason in validation.reasons
                ],
            )

        changes_state = (
            proposal.relationship_type
            in STATE_CHANGING_RELATIONSHIPS
        )

        # V1 does not automatically apply LLM-generated
        # state changes, even if configuration permits them.
        if (
            changes_state
            and proposal.method == InferenceMethod.LLM_ASSISTED
        ):
            return skip("LLM_STATE_CHANGE_REQUIRES_REVIEW")

        # Recompute deterministic inference before a write.
        # This prevents trusting an old or forged confidence
        # score and relationship type.
        if proposal.method == InferenceMethod.DETERMINISTIC:

            fresh = infer_temporal_relationships(
                db,
                request,
            )

            if len(fresh.proposals) != 1:
                return skip("DETERMINISTIC_PROPOSAL_STALE")

            confirmed = fresh.proposals[0]

            if (
                confirmed.source_event_id
                != proposal.source_event_id
                or confirmed.target_event_id
                != proposal.target_event_id
                or confirmed.relationship_type
                != proposal.relationship_type
                or set(confirmed.source_evidence_ids)
                != set(proposal.source_evidence_ids)
                or set(confirmed.target_evidence_ids)
                != set(proposal.target_evidence_ids)
            ):
                return skip("DETERMINISTIC_PROPOSAL_CHANGED")

            fresh_validation = validate_temporal_proposal(
                db,
                request,
                confirmed,
            )

            if not fresh_validation.accepted:
                return finish(
                    PersistenceStatus.SKIPPED,
                    reasons=[
                        reason.value
                        for reason in fresh_validation.reasons
                    ],
                )

            raw_proposal = confirmed

        if changes_state and _has_newer_state_transition(
            db,
            source,
            target,
        ):
            return skip(
                "NEWER_STATE_TRANSITION_EXISTS"
            )

        metadata = {
            "origin": "temporal-inference",
            "method": raw_proposal.method.value,
            "validator_version": validation.validator_version,
            "persistence_version": PERSISTENCE_VERSION,
            "source_meeting_id": source.meeting_id,
            "target_meeting_id": target.meeting_id,
            "source_evidence_ids": (
                raw_proposal.source_evidence_ids
            ),
            "target_evidence_ids": (
                raw_proposal.target_evidence_ids
            ),
            "previous_target_state": previous_state.value,
            "state_change_applied": changes_state,
        }

        relationship = create_event_relationship(
            db,
            meeting_id=request.meeting_id,
            source_event_id=source.id,
            target_event_id=target.id,
            relationship_type=raw_proposal.relationship_type,
            confidence=raw_proposal.confidence,
            rationale=raw_proposal.rationale,
            metadata=metadata,
            update_state=changes_state,
            commit=False,
        )

        current_state = EventTemporalState(
            target.temporal_state
        )

        relationship.metadata_json = {
            **metadata,
            "current_target_state": current_state.value,
        }

        db.flush()

        return finish(
            PersistenceStatus.CREATED,
            relationship_id=relationship.id,
            previous_state=previous_state,
            current_state=current_state,
        )
