
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from sqlalchemy import create_engine, event as sa_event, select
from sqlalchemy.orm import Session, sessionmaker

from app.db.base import Base

from app.models.entities import (
    Evidence,
    EvidenceType,
    Event,
    EventEvidence,
    EventRelationship,
    EventRelationshipType,
    EventTemporalState,
    EventType,
    Meeting,
    MeetingStatus,
    Organization,
    SourceType,
    Transcript,
    TranscriptSegment,
)

from app.schemas.temporal_inference import (
    InferenceDisposition,
    InferenceMethod,
    TemporalInferenceRequest,
)

from app.services.temporal_inference import (
    infer_temporal_relationships,
)

from app.services.evidence_service import (
    create_evidence,
)


BASE_TIME = datetime(
    2026, 12, 20, 10, 0,
    tzinfo=timezone.utc,
)


@pytest.fixture
def database(tmp_path: Path):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'inference.db'}"
    )

    @sa_event.listens_for(engine, "connect")
    def enable_foreign_keys(connection, record):
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)

    session = sessionmaker(
        bind=engine,
        expire_on_commit=False,
    )()

    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def _meeting(
    db: Session,
    title: str = "Planning meeting",
    started_at: datetime | None = BASE_TIME,
    **scope,
) -> Meeting:
    meeting = Meeting(
        title=title,
        started_at=started_at,
        source_type=SourceType.AUDIO,
        status=MeetingStatus.UPLOADED,
        **scope,
    )

    db.add(meeting)
    db.flush()

    return meeting


def _event(
    db: Session,
    meeting: Meeting,
    text: str,
    start: float = 0,
    subject: str = "deployment",
    state: EventTemporalState = EventTemporalState.ACTIVE,
) -> Event:
    event = Event(
        meeting_id=meeting.id,
        event_type=EventType.COMMITMENT,
        temporal_state=state,
        title=text,
        subject=subject,
        original_text=text,
        start_time=start,
        end_time=start + 5,
        confidence_score=0.95,
    )

    db.add(event)
    db.flush()

    return event


def _attach_evidence(
    db: Session,
    event: Event,
) -> Evidence:
    transcript = db.scalars(
        select(Transcript).where(
            Transcript.meeting_id == event.meeting_id
        )
    ).first()

    if transcript is None:
        transcript = Transcript(
            meeting_id=event.meeting_id,
            status="TRANSCRIBED",
            text=event.original_text,
        )

        db.add(transcript)
        db.flush()

    segments = db.scalars(
        select(TranscriptSegment).where(
            TranscriptSegment.transcript_id == transcript.id
        )
    ).all()

    index = max(
        (segment.segment_index for segment in segments),
        default=-1,
    ) + 1

    segment = TranscriptSegment(
        transcript_id=transcript.id,
        meeting_id=event.meeting_id,
        segment_index=index,
        sequence=index,
        start_time=event.start_time,
        end_time=event.end_time,
        text=event.original_text,
    )

    db.add(segment)
    db.flush()

    evidence = create_evidence(
        db,
        meeting_id=event.meeting_id,
        event_id=event.id,
        evidence_type=EvidenceType.TRANSCRIPT,
        transcript_segment_id=segment.id,
        start_time=event.start_time,
        end_time=event.end_time,
        content=event.original_text,
        confidence=0.95,
    )

    link = EventEvidence(
        event_id=event.id,
        evidence_id=evidence.id,
        transcript_segment_id=segment.id,
        evidence_start=event.start_time,
        evidence_end=event.end_time,
        relevance=0.95,
    )

    db.add(link)
    db.flush()

    return evidence


def _infer(
    db: Session,
    source: Event,
    **options,
):
    return infer_temporal_relationships(
        db,
        TemporalInferenceRequest(
            meeting_id=source.meeting_id,
            event_id=source.id,
            **options,
        ),
    )


def _pair(db: Session):
    meeting = _meeting(db)

    target = _event(
        db,
        meeting,
        "Deploy application Friday.",
    )

    source = _event(
        db,
        meeting,
        "Deployment rescheduled to Monday.",
        start=20,
    )

    return target, source


def test_same_meeting_inference(database):
    target, source = _pair(database)

    _attach_evidence(database, target)
    _attach_evidence(database, source)

    result = _infer(database, source)

    assert result.candidate_count == 1
    assert len(result.proposals) == 1
    assert result.abstention_reasons == []

    proposal = result.proposals[0]

    assert proposal.source_event_id == source.id
    assert proposal.target_event_id == target.id

    assert (
        proposal.relationship_type
        == EventRelationshipType.SUPERSEDES
    )

    assert (
        proposal.method
        == InferenceMethod.DETERMINISTIC
    )

    assert (
        proposal.disposition
        == InferenceDisposition.PROPOSED
    )


def test_cross_meeting_inference(database):
    first = _meeting(
        database,
        "Original planning meeting",
    )

    second = _meeting(
        database,
        "Follow-up meeting",
        started_at=BASE_TIME + timedelta(days=1),
    )

    target = _event(
        database,
        first,
        "Deploy application Friday.",
    )

    source = _event(
        database,
        second,
        "Deployment rescheduled to Monday.",
    )

    _attach_evidence(database, target)
    _attach_evidence(database, source)

    result = _infer(database, source)

    assert result.candidate_count == 1
    assert len(result.proposals) == 1

    proposal = result.proposals[0]

    assert proposal.source_event_id == source.id
    assert proposal.target_event_id == target.id

    assert (
        proposal.relationship_type
        == EventRelationshipType.SUPERSEDES
    )

    assert source.meeting_id != target.meeting_id


def test_canonical_evidence_provenance(database):
    target, source = _pair(database)

    target_evidence = _attach_evidence(
        database, target,
    )

    source_evidence = _attach_evidence(
        database, source,
    )

    result = _infer(database, source)

    assert len(result.proposals) == 1

    proposal = result.proposals[0]

    assert proposal.source_evidence_ids == [
        source_evidence.id
    ]

    assert proposal.target_evidence_ids == [
        target_evidence.id
    ]

    for event, evidence_id in (
        (source, proposal.source_evidence_ids[0]),
        (target, proposal.target_evidence_ids[0]),
    ):
        evidence = database.get(
            Evidence, evidence_id,
        )

        assert evidence is not None
        assert evidence.meeting_id == event.meeting_id

        segment = database.get(
            TranscriptSegment,
            evidence.transcript_segment_id,
        )

        assert segment is not None
        assert segment.meeting_id == event.meeting_id
        assert segment.text == event.original_text

        assert evidence.start_time == event.start_time
        assert evidence.end_time == event.end_time


def test_missing_source_evidence_abstains(database):
    target, source = _pair(database)

    _attach_evidence(database, target)

    result = _infer(database, source)

    assert result.proposals == []

    assert (
        "SOURCE_EVIDENCE_MISSING"
        in result.abstention_reasons
    )


def test_missing_target_evidence_abstains(database):
    target, source = _pair(database)

    _attach_evidence(database, source)

    result = _infer(database, source)

    assert result.proposals == []

    assert (
        f"TARGET_EVIDENCE_MISSING:{target.id}"
        in result.abstention_reasons
    )


@pytest.mark.parametrize(
    "second_target_has_evidence",
    [True, False],
)
def test_ambiguous_targets_abstain(
    database,
    second_target_has_evidence,
):
    meeting = _meeting(database)

    first = _event(
        database,
        meeting,
        "Deploy application Friday.",
        start=0,
    )

    second = _event(
        database,
        meeting,
        "Deploy application Saturday.",
        start=10,
    )

    source = _event(
        database,
        meeting,
        "Deployment rescheduled to Monday.",
        start=30,
    )

    _attach_evidence(database, first)
    _attach_evidence(database, source)

    if second_target_has_evidence:
        _attach_evidence(database, second)

    result = _infer(database, source)

    assert result.candidate_count == 2
    assert result.proposals == []

    assert (
        "AMBIGUOUS_HISTORICAL_TARGET"
        in result.abstention_reasons
    )


def test_no_historical_candidates(database):
    meeting = _meeting(database)

    source = _event(
        database,
        meeting,
        "Deployment completed.",
    )

    _attach_evidence(database, source)

    result = _infer(database, source)

    assert result.candidate_count == 0
    assert result.proposals == []

    assert (
        "NO_HISTORICAL_CANDIDATES"
        in result.abstention_reasons
    )


def test_cross_scope_candidates_excluded(database):
    org_a = Organization(name="Organization A")
    org_b = Organization(name="Organization B")

    database.add_all([org_a, org_b])
    database.flush()

    first = _meeting(
        database,
        organization_id=org_a.id,
    )

    second = _meeting(
        database,
        started_at=BASE_TIME + timedelta(days=1),
        organization_id=org_b.id,
    )

    target = _event(
        database,
        first,
        "Deploy application Friday.",
    )

    source = _event(
        database,
        second,
        "Deployment rescheduled to Monday.",
    )

    _attach_evidence(database, target)
    _attach_evidence(database, source)

    result = _infer(database, source)

    assert result.candidate_count == 0
    assert result.proposals == []


def test_inference_does_not_mutate_database(database):
    target, source = _pair(database)

    _attach_evidence(database, target)
    _attach_evidence(database, source)

    database.commit()

    result = _infer(database, source)

    assert len(result.proposals) == 1

    database.commit()
    database.expire_all()

    assert (
        target.temporal_state
        == EventTemporalState.ACTIVE
    )

    assert (
        source.temporal_state
        == EventTemporalState.ACTIVE
    )

    relationships = database.scalars(
        select(EventRelationship)
    ).all()

    assert relationships == []


def test_repeated_inference_is_consistent(database):
    target, source = _pair(database)

    _attach_evidence(database, target)
    _attach_evidence(database, source)

    first = _infer(database, source)
    second = _infer(database, source)

    assert len(first.proposals) == 1
    assert first.model_dump() == second.model_dump()

    assert database.scalars(
        select(EventRelationship)
    ).all() == []


def test_cross_meeting_evidence_rejected(database):
    target, source = _pair(database)

    other_meeting = _meeting(
        database,
        "Unrelated meeting",
    )

    other_event = _event(
        database,
        other_meeting,
        "Unrelated discussion.",
        subject="unrelated",
    )

    foreign_evidence = _attach_evidence(
        database,
        other_event,
    )

    _attach_evidence(database, target)

    # Deliberately insert an inconsistent evidence link.
    # The foreign keys exist, but the meetings differ.
    database.add(
        EventEvidence(
            event_id=source.id,
            evidence_id=foreign_evidence.id,
            transcript_segment_id=(
                foreign_evidence.transcript_segment_id
            ),
            evidence_start=0,
            evidence_end=5,
            relevance=0.95,
        )
    )

    database.flush()

    result = _infer(database, source)

    assert result.proposals == []

    assert (
        "SOURCE_EVIDENCE_MISSING"
        in result.abstention_reasons
    )


def test_unrecognized_signal_abstains(database):
    meeting = _meeting(database)

    target = _event(
        database,
        meeting,
        "Deploy application Friday.",
    )

    source = _event(
        database,
        meeting,
        "Deployment discussed.",
        start=20,
    )

    _attach_evidence(database, target)
    _attach_evidence(database, source)

    result = _infer(database, source)

    assert result.candidate_count == 1
    assert result.proposals == []

    assert (
        "NO_UNAMBIGUOUS_DETERMINISTIC_RELATIONSHIP"
        in result.abstention_reasons
    )
