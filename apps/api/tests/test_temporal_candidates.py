
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from sqlalchemy import create_engine, event as sa_event, select
from sqlalchemy.orm import Session, sessionmaker

from app.db.base import Base
from app.models.entities import (
    Event,
    EventRelationship,
    EventTemporalState,
    EventType,
    Meeting,
    MeetingStatus,
    Organization,
    Project,
    SourceType,
    User,
)

from app.schemas.temporal_inference import (
    TemporalInferenceRequest,
)

from app.services.temporal_candidates import (
    retrieve_temporal_candidates,
)

from app.services.temporal_service import (
    TemporalRelationshipError,
)


BASE_TIME = datetime(
    2026, 12, 20, 10, 0,
    tzinfo=timezone.utc,
)


@pytest.fixture
def database(tmp_path: Path):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'candidates.db'}"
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


def _make_meeting(
    db: Session,
    title: str = "Test meeting",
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


def _make_event(
    db: Session,
    meeting: Meeting,
    title: str = "Deploy application",
    start: float = 0.0,
    end: float = 5.0,
    subject: str | None = "deployment",
    event_type: EventType = EventType.COMMITMENT,
) -> Event:
    event = Event(
        meeting_id=meeting.id,
        event_type=event_type,
        title=title,
        subject=subject,
        original_text=title,
        start_time=start,
        end_time=end,
        confidence_score=0.9,
        temporal_state=EventTemporalState.ACTIVE,
    )

    db.add(event)
    db.flush()

    return event


def _retrieve(
    db: Session,
    source: Event,
    **options,
):
    request = TemporalInferenceRequest(
        meeting_id=source.meeting_id,
        event_id=source.id,
        **options,
    )

    return retrieve_temporal_candidates(
        db, request
    )


def _ids(candidates) -> set[str]:
    return {
        candidate.event.event_id
        for candidate in candidates
    }


def test_retrieve_historical_event(database):
    meeting = _make_meeting(database)

    earlier = _make_event(
        database, meeting,
        "Deploy application Friday",
    )

    source = _make_event(
        database, meeting,
        "Deploy application Monday",
        start=20,
        end=25,
    )

    candidates = _retrieve(database, source)

    assert len(candidates) == 1
    assert candidates[0].event.event_id == earlier.id
    assert candidates[0].same_meeting is True
    assert candidates[0].relevance_score > 0
    assert "exact_subject_match" in (
        candidates[0].retrieval_reasons
    )


def test_exclude_source_future_and_overlap(database):
    meeting = _make_meeting(database)

    earlier = _make_event(
        database, meeting,
        start=0, end=5,
    )

    overlapping = _make_event(
        database, meeting,
        start=8, end=15,
    )

    source = _make_event(
        database, meeting,
        start=10, end=20,
    )

    future = _make_event(
        database, meeting,
        start=30, end=40,
    )

    ids = _ids(_retrieve(database, source))

    assert ids == {earlier.id}
    assert source.id not in ids
    assert future.id not in ids
    assert overlapping.id not in ids


def test_cross_meeting_retrieval(database):
    first = _make_meeting(
        database, "Planning",
        started_at=BASE_TIME,
    )

    second = _make_meeting(
        database, "Review",
        started_at=BASE_TIME + timedelta(days=1),
    )

    earlier = _make_event(
        database, first,
        "Deploy Friday",
    )

    source = _make_event(
        database, second,
        "Deploy Monday instead",
    )

    candidates = _retrieve(database, source)

    assert len(candidates) == 1
    assert candidates[0].event.event_id == earlier.id
    assert candidates[0].same_meeting is False
    assert candidates[0].event.observed_at == BASE_TIME


def test_future_meeting_excluded(database):
    current = _make_meeting(
        database, "Current",
        started_at=BASE_TIME,
    )

    future = _make_meeting(
        database, "Future",
        started_at=BASE_TIME + timedelta(days=1),
    )

    source = _make_event(database, current)
    _make_event(database, future)

    assert _retrieve(database, source) == []


def test_cross_meeting_overlap_excluded(database):
    first = _make_meeting(
        database, "First",
        started_at=BASE_TIME,
    )

    second = _make_meeting(
        database, "Second",
        started_at=BASE_TIME + timedelta(seconds=10),
    )

    _make_event(
        database, first,
        start=0, end=20,
    )

    source = _make_event(database, second)

    assert _retrieve(database, source) == []


@pytest.mark.parametrize(
    "missing_timestamp",
    ["source", "target"],
)
def test_missing_timestamp_excludes_cross_meeting(
    database,
    missing_timestamp,
):
    first = _make_meeting(
        database,
        started_at=(
            None
            if missing_timestamp == "target"
            else BASE_TIME
        ),
    )

    second = _make_meeting(
        database,
        started_at=(
            None
            if missing_timestamp == "source"
            else BASE_TIME + timedelta(days=1)
        ),
    )

    _make_event(database, first)
    source = _make_event(database, second)

    assert _retrieve(database, source) == []


def test_same_meeting_without_timestamp(database):
    meeting = _make_meeting(
        database,
        started_at=None,
    )

    earlier = _make_event(database, meeting)

    source = _make_event(
        database, meeting,
        start=10, end=15,
    )

    candidates = _retrieve(database, source)

    assert _ids(candidates) == {earlier.id}
    assert candidates[0].event.observed_at is None


def test_cross_meeting_disabled(database):
    first = _make_meeting(
        database,
        started_at=BASE_TIME,
    )

    second = _make_meeting(
        database,
        started_at=BASE_TIME + timedelta(days=1),
    )

    _make_event(database, first)

    earlier = _make_event(database, second)

    source = _make_event(
        database, second,
        start=10, end=15,
    )

    candidates = _retrieve(
        database,
        source,
        include_cross_meeting=False,
    )

    assert _ids(candidates) == {earlier.id}


def test_organization_isolation(database):
    org_a = Organization(name="Organization A")
    org_b = Organization(name="Organization B")

    database.add_all([org_a, org_b])
    database.flush()

    first = _make_meeting(
        database,
        organization_id=org_a.id,
    )

    second = _make_meeting(
        database,
        started_at=BASE_TIME + timedelta(days=1),
        organization_id=org_b.id,
    )

    _make_event(database, first)
    source = _make_event(database, second)

    assert _retrieve(database, source) == []


def test_project_isolation(database):
    organization = Organization(name="Organization")

    database.add(organization)
    database.flush()

    project_a = Project(
        name="Project A",
        organization_id=organization.id,
    )

    project_b = Project(
        name="Project B",
        organization_id=organization.id,
    )

    database.add_all([project_a, project_b])
    database.flush()

    first = _make_meeting(
        database,
        organization_id=organization.id,
        project_id=project_a.id,
    )

    second = _make_meeting(
        database,
        started_at=BASE_TIME + timedelta(days=1),
        organization_id=organization.id,
        project_id=project_b.id,
    )

    _make_event(database, first)
    source = _make_event(database, second)

    assert _retrieve(database, source) == []


def test_same_project_retrieval(database):
    organization = Organization(name="Organization")

    database.add(organization)
    database.flush()

    project = Project(
        name="Shared project",
        organization_id=organization.id,
    )

    database.add(project)
    database.flush()

    scope = {
        "organization_id": organization.id,
        "project_id": project.id,
    }

    first = _make_meeting(
        database, **scope,
    )

    second = _make_meeting(
        database,
        started_at=BASE_TIME + timedelta(days=1),
        **scope,
    )

    earlier = _make_event(database, first)
    source = _make_event(database, second)

    assert _ids(
        _retrieve(database, source)
    ) == {earlier.id}


def test_owner_isolation(database):
    user_a = User(
        email="a@example.com",
        display_name="User A",
    )

    user_b = User(
        email="b@example.com",
        display_name="User B",
    )

    database.add_all([user_a, user_b])
    database.flush()

    first = _make_meeting(
        database,
        created_by=user_a.id,
    )

    second = _make_meeting(
        database,
        started_at=BASE_TIME + timedelta(days=1),
        created_by=user_b.id,
    )

    _make_event(database, first)
    source = _make_event(database, second)

    assert _retrieve(database, source) == []


def test_scoped_and_unscoped_isolation(database):
    organization = Organization(name="Organization")

    database.add(organization)
    database.flush()

    first = _make_meeting(
        database,
        organization_id=organization.id,
    )

    second = _make_meeting(
        database,
        started_at=BASE_TIME + timedelta(days=1),
    )

    _make_event(database, first)
    source = _make_event(database, second)

    assert _retrieve(database, source) == []


def test_unrelated_events_excluded(database):
    meeting = _make_meeting(database)

    _make_event(
        database, meeting,
        title="Purchase furniture",
        subject="office supplies",
    )

    source = _make_event(
        database, meeting,
        title="Deploy application",
        subject="deployment",
        start=10, end=15,
    )

    assert _retrieve(database, source) == []


def test_relevance_ranking(database):
    meeting = _make_meeting(database)

    weak = _make_event(
        database, meeting,
        title="Application documentation",
        subject="documentation",
    )

    strong = _make_event(
        database, meeting,
        title="Deploy application",
        subject="deployment",
        start=10, end=15,
    )

    source = _make_event(
        database, meeting,
        title="Deploy application",
        subject="deployment",
        start=20, end=25,
    )

    candidates = _retrieve(database, source)

    assert len(candidates) == 2
    assert candidates[0].event.event_id == strong.id
    assert candidates[1].event.event_id == weak.id

    assert (
        candidates[0].relevance_score
        > candidates[1].relevance_score
    )


def test_candidate_limit(database):
    meeting = _make_meeting(database)

    for index in range(5):
        _make_event(
            database, meeting,
            title=f"Deploy application version {index}",
            start=index * 10,
            end=index * 10 + 5,
        )

    source = _make_event(
        database, meeting,
        start=100, end=105,
    )

    candidates = _retrieve(
        database, source,
        max_candidates=2,
    )

    assert len(candidates) == 2


def test_invalid_source_event(database):
    meeting = _make_meeting(database)

    request = TemporalInferenceRequest(
        meeting_id=meeting.id,
        event_id="missing-event",
    )

    with pytest.raises(
        TemporalRelationshipError
    ) as exc:
        retrieve_temporal_candidates(
            database, request
        )

    assert exc.value.code == "EVENT_NOT_FOUND"
    assert exc.value.status_code == 404


def test_wrong_meeting_rejected(database):
    first = _make_meeting(database)
    second = _make_meeting(database)

    source = _make_event(database, first)

    request = TemporalInferenceRequest(
        meeting_id=second.id,
        event_id=source.id,
    )

    with pytest.raises(
        TemporalRelationshipError
    ) as exc:
        retrieve_temporal_candidates(
            database, request
        )

    assert exc.value.code == "EVENT_NOT_FOUND"
    assert exc.value.status_code == 404


def test_retrieval_does_not_mutate_state(database):
    meeting = _make_meeting(database)

    earlier = _make_event(database, meeting)

    source = _make_event(
        database, meeting,
        start=10, end=15,
    )

    candidates = _retrieve(database, source)

    assert len(candidates) == 1

    database.refresh(earlier)
    database.refresh(source)

    assert (
        earlier.temporal_state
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
