
from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.entities import (
    Event,
    EventRelationship,
    EventRelationshipType,
    EventTemporalState,
    Meeting,
)


class TemporalRelationshipError(RuntimeError):
    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 400,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def _get_event(db: Session, event_id: str, *, label: str) -> Event:
    event = db.get(Event, event_id)
    if event is None:
        raise TemporalRelationshipError(
            f"{label.upper()}_NOT_FOUND",
            f"{label} event not found",
            404,
        )
    return event

def _validate_relationship_scope(
    db: Session,
    source_event: Event,
    target_event: Event,
) -> None:
    if source_event.meeting_id == target_event.meeting_id:
        return

    source_meeting = db.get(Meeting, source_event.meeting_id)
    target_meeting = db.get(Meeting, target_event.meeting_id)

    if source_meeting is None or target_meeting is None:
        raise TemporalRelationshipError(
            "MEETING_NOT_FOUND",
            "Relationship meeting not found",
            404,
        )

    if (
        source_meeting.organization_id
        != target_meeting.organization_id
    ):
        raise TemporalRelationshipError(
            "ORGANIZATION_SCOPE_MISMATCH",
            "Relationships across organizations are not allowed",
            403,
        )

    if source_meeting.project_id != target_meeting.project_id:
        raise TemporalRelationshipError(
            "PROJECT_SCOPE_MISMATCH",
            "Relationships across projects are not allowed",
            403,
        )

    if (
        source_meeting.organization_id is None
        and source_meeting.project_id is None
        and source_meeting.created_by != target_meeting.created_by
    ):
        raise TemporalRelationshipError(
            "OWNER_SCOPE_MISMATCH",
            "Unscoped meetings have different owners",
            403,
        )


def _validate_relationship_type(
    value: EventRelationshipType | str,
) -> EventRelationshipType:
    if isinstance(value, EventRelationshipType):
        return value
    try:
        return EventRelationshipType(value)
    except ValueError as exc:
        raise TemporalRelationshipError(
            "INVALID_RELATIONSHIP_TYPE",
            "relationship type is not valid",
            422,
        ) from exc


def _validate_confidence(confidence: float) -> float:
    if not 0.0 <= confidence <= 1.0:
        raise TemporalRelationshipError(
            "INVALID_CONFIDENCE",
            "confidence must be between 0 and 1",
            422,
        )
    return confidence


def _duplicate_relationship_exists(
    db: Session,
    source_event_id: str,
    target_event_id: str,
    relationship_type: EventRelationshipType,
) -> bool:
    return (
        db.scalar(
            select(EventRelationship.id).where(
                EventRelationship.source_event_id == source_event_id,
                EventRelationship.target_event_id == target_event_id,
                EventRelationship.relationship_type == relationship_type,
            )
        )
        is not None
    )


def create_event_relationship(
    db: Session,
    meeting_id: str,
    source_event_id: str,
    target_event_id: str,
    relationship_type: EventRelationshipType | str,
    confidence: float = 0.0,
    rationale: str | None = None,
    metadata: dict | None = None,
    update_state: bool = False,
    *,
    commit: bool = True,
) -> EventRelationship:
    # meeting_id identifies the caller's anchor event, not both endpoints.
    source_event = _get_event(db, source_event_id, label="source")
    target_event = _get_event(db, target_event_id, label="target")

    if source_event.meeting_id != meeting_id and target_event.meeting_id != meeting_id:
        raise TemporalRelationshipError(
            "MEETING_NOT_FOUND",
            "Neither relationship event belongs to the requested meeting",
            404,
        )

    if source_event.id == target_event.id:
        raise TemporalRelationshipError(
            "SELF_REFERENCE",
            "source and target event must be different events",
            422,
        )

    _validate_relationship_scope(
    db,
    source_event,
    target_event,
    )

    normalized_type = _validate_relationship_type(relationship_type)
    normalized_confidence = _validate_confidence(confidence)

    if _duplicate_relationship_exists(
        db, source_event_id, target_event_id, normalized_type
    ):
        raise TemporalRelationshipError(
            "DUPLICATE_RELATIONSHIP",
            "relationship already exists",
            409,
        )

    relationship = EventRelationship(
        source_event_id=source_event_id,
        target_event_id=target_event_id,
        relationship_type=normalized_type,
        confidence=normalized_confidence,
        rationale=rationale,
        metadata_json=metadata,
    )
    db.add(relationship)
    db.flush()

    if update_state:
        _apply_relationship_state(db, target_event, normalized_type)

    if commit:
        db.commit()
        db.refresh(relationship)

    return relationship


def _apply_relationship_state(
    db: Session,
    event: Event,
    relationship_type: EventRelationshipType,
) -> None:
    if relationship_type == EventRelationshipType.SUPERSEDES:
        event.temporal_state = EventTemporalState.SUPERSEDED
    elif relationship_type == EventRelationshipType.CANCELS:
        event.temporal_state = EventTemporalState.CANCELLED
    elif relationship_type == EventRelationshipType.COMPLETES:
        event.temporal_state = EventTemporalState.COMPLETED
    elif relationship_type == EventRelationshipType.REOPENS:
        event.temporal_state = EventTemporalState.REOPENED
    db.flush()


def update_event_temporal_state(
    db: Session,
    event_id: str,
    relationship_type: EventRelationshipType | str,
) -> Event:
    event = _get_event(db, event_id, label="target")
    normalized_type = _validate_relationship_type(relationship_type)
    _apply_relationship_state(db, event, normalized_type)
    return event


def _get_relationships(
    db: Session,
    event_id: str,
    direction: str,
) -> list[EventRelationship]:
    _get_event(db, event_id, label="requested")
    query = select(EventRelationship)

    if direction == "all":
        query = query.where(
            (EventRelationship.source_event_id == event_id)
            | (EventRelationship.target_event_id == event_id)
        )
    elif direction == "outgoing":
        query = query.where(EventRelationship.source_event_id == event_id)
    elif direction == "incoming":
        query = query.where(EventRelationship.target_event_id == event_id)

    return list(
        db.scalars(
            query.order_by(EventRelationship.created_at, EventRelationship.id)
        ).all()
    )


def get_event_relationships(
    db: Session, meeting_id: str, event_id: str
) -> list[EventRelationship]:
    event = _get_event(db, event_id, label="requested")
    if event.meeting_id != meeting_id:
        raise TemporalRelationshipError(
            "EVENT_NOT_FOUND",
            "Event does not belong to the requested meeting",
            404,
        )
    return _get_relationships(db, event_id, "all")


def get_outgoing_event_relationships(
    db: Session, meeting_id: str, event_id: str
) -> list[EventRelationship]:
    event = _get_event(db, event_id, label="requested")
    if event.meeting_id != meeting_id:
        raise TemporalRelationshipError(
            "EVENT_NOT_FOUND",
            "Event does not belong to the requested meeting",
            404,
        )
    return _get_relationships(db, event_id, "outgoing")


def get_incoming_event_relationships(
    db: Session, meeting_id: str, event_id: str
) -> list[EventRelationship]:
    event = _get_event(db, event_id, label="requested")
    if event.meeting_id != meeting_id:
        raise TemporalRelationshipError(
            "EVENT_NOT_FOUND",
            "Event does not belong to the requested meeting",
            404,
        )
    return _get_relationships(db, event_id, "incoming")
