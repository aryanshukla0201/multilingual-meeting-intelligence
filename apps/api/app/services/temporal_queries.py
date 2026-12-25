
from __future__ import annotations

from collections import Counter

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, aliased

from app.models.entities import (
    Event,
    EventRelationship,
    EventRelationshipType,
    EventTemporalState,
    Meeting,
)

from app.schemas.temporal_inference import (
    MeetingTemporalSummary,
    MeetingTemporalTimeline,
    TemporalTimelineEntry,
)

from app.services.temporal_candidates import _snapshot

from app.services.temporal_service import (
    TemporalRelationshipError,
    _validate_relationship_scope,
)


def get_meeting_relationships(
    db: Session,
    meeting_id: str,
    *,
    extraction_run_id: str,
    include_cross_meeting: bool = True,
    relationship_type: EventRelationshipType | None = None,
) -> list[EventRelationship]:

    source = aliased(Event)
    target = aliased(Event)

    statement = (
        select(EventRelationship, source, target)
        .join(
            source,
            EventRelationship.source_event_id == source.id,
        )
        .join(
            target,
            EventRelationship.target_event_id == target.id,
        )
        .where(
            or_(
                (
                    (source.meeting_id == meeting_id)
                    & (
                        source.extraction_run_id
                        == extraction_run_id
                    )
                ),
                (
                    (target.meeting_id == meeting_id)
                    & (
                        target.extraction_run_id
                        == extraction_run_id
                    )
                ),
            )
        )
    )

    if not include_cross_meeting:
        statement = statement.where(
            source.meeting_id == meeting_id,
            target.meeting_id == meeting_id,
        )

    if relationship_type is not None:
        statement = statement.where(
            EventRelationship.relationship_type
            == relationship_type
        )

    statement = statement.order_by(
        EventRelationship.created_at,
        EventRelationship.id,
    )

    relationships = []

    for relationship, source_event, target_event in (
        db.execute(statement).all()
    ):

        try:
            _validate_relationship_scope(
                db,
                source_event,
                target_event,
            )
        except TemporalRelationshipError:
            continue

        relationships.append(relationship)

    return relationships


def get_meeting_temporal_timeline(
    db: Session,
    meeting: Meeting,
    extraction_run_id: str | None,
    *,
    limit: int = 100,
    offset: int = 0,
    temporal_state: EventTemporalState | None = None,
) -> MeetingTemporalTimeline:

    result = MeetingTemporalTimeline(
        meeting_id=meeting.id,
        extraction_run_id=extraction_run_id,
        limit=limit,
        offset=offset,
    )

    if extraction_run_id is None:
        return result

    filters = [
        Event.meeting_id == meeting.id,
        Event.extraction_run_id == extraction_run_id,
    ]

    if temporal_state is not None:
        filters.append(
            Event.temporal_state == temporal_state
        )

    result.total = db.scalar(
        select(func.count(Event.id)).where(*filters)
    ) or 0

    events = db.scalars(
        select(Event)
        .where(*filters)
        .order_by(
            Event.start_time,
            Event.end_time,
            Event.id,
        )
        .offset(offset)
        .limit(limit)
    ).all()

    relationships = get_meeting_relationships(
        db,
        meeting.id,
        extraction_run_id=extraction_run_id,
    )

    incoming = Counter(
        relationship.target_event_id
        for relationship in relationships
    )

    outgoing = Counter(
        relationship.source_event_id
        for relationship in relationships
    )

    result.entries = [
        TemporalTimelineEntry(
            event=_snapshot(event, meeting),
            incoming_relationship_count=incoming[event.id],
            outgoing_relationship_count=outgoing[event.id],
        )
        for event in events
    ]

    return result


def get_meeting_temporal_summary(
    db: Session,
    meeting: Meeting,
    extraction_run_id: str | None,
) -> MeetingTemporalSummary:

    result = MeetingTemporalSummary(
        meeting_id=meeting.id,
        extraction_run_id=extraction_run_id,
        has_meeting_timestamp=(
            meeting.started_at is not None
        ),
        relationship_type_counts={
            relationship_type.value: 0
            for relationship_type in EventRelationshipType
        },
    )

    if extraction_run_id is None:
        return result

    state_rows = db.execute(
        select(
            Event.temporal_state,
            func.count(Event.id),
        )
        .where(
            Event.meeting_id == meeting.id,
            Event.extraction_run_id == extraction_run_id,
        )
        .group_by(Event.temporal_state)
    ).all()

    counts = {
        EventTemporalState(state): count
        for state, count in state_rows
    }

    result.total_events = sum(counts.values())

    result.active_events = counts.get(
        EventTemporalState.ACTIVE, 0
    )

    result.superseded_events = counts.get(
        EventTemporalState.SUPERSEDED, 0
    )

    result.cancelled_events = counts.get(
        EventTemporalState.CANCELLED, 0
    )

    result.completed_events = counts.get(
        EventTemporalState.COMPLETED, 0
    )

    result.reopened_events = counts.get(
        EventTemporalState.REOPENED, 0
    )

    relationships = get_meeting_relationships(
        db,
        meeting.id,
        extraction_run_id=extraction_run_id,
    )

    result.total_relationships = len(relationships)

    for relationship in relationships:

        source = db.get(
            Event,
            relationship.source_event_id,
        )

        target = db.get(
            Event,
            relationship.target_event_id,
        )

        if source.meeting_id == target.meeting_id:
            result.same_meeting_relationships += 1
        else:
            result.cross_meeting_relationships += 1

        relationship_type = EventRelationshipType(
            relationship.relationship_type
        )

        result.relationship_type_counts[
            relationship_type.value
        ] += 1

    return result
