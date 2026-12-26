from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session, sessionmaker

from app.db.base import Base
from app.db.session import get_db
from app.main import app
from app.models.entities import (
    Event,
    EventExtractionRun,
    EventExtractionStatus,
    EventType,
    Meeting,
    MeetingIntelligence,
    MeetingIntelligenceRun,
    MeetingIntelligenceStatus,
    MeetingStatus,
    SourceType,
)
from app.services.intelligence import (
    IntelligenceError,
    IntelligenceEventInput,
    IntelligenceItem,
    MeetingIntelligenceOutput,
    MeetingIntelligenceProvider,
    generate_meeting_intelligence,
)
from app.services.jobs import JobStatus


class DeterministicFakeIntelligenceProvider(MeetingIntelligenceProvider):
    name = "test-fake-intelligence"
    model_name = "deterministic"
    temperature = 0.0

    def __init__(self, output: MeetingIntelligenceOutput, failure: Exception | None = None) -> None:
        self.output = output
        self.failure = failure
        self.calls = 0

    def synthesize(
        self,
        events: list[IntelligenceEventInput],
        meeting_context: str | None = None,
    ) -> MeetingIntelligenceOutput:
        self.calls += 1
        if self.failure:
            raise self.failure
        return self.output


@pytest.fixture
def database(tmp_path: Path):
    engine = create_engine(f"sqlite:///{tmp_path / 'intelligence.db'}")
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine, expire_on_commit=False)()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(engine)


def create_event_fixture(session: Session) -> tuple[Meeting, list[Event]]:
    meeting = Meeting(title="Deployment discussion", source_type=SourceType.AUDIO, status=MeetingStatus.UPLOADED)
    session.add(meeting)
    session.flush()
    extraction_run = EventExtractionRun(
        meeting_id=meeting.id,
        provider="test-fake-events",
        provider_model="deterministic",
        configuration_key="events-config",
        status=EventExtractionStatus.COMPLETED,
    )
    session.add(extraction_run)
    session.flush()
    events = [
        Event(
            meeting_id=meeting.id,
            extraction_run_id=extraction_run.id,
            event_type=EventType.COMMITMENT,
            title="Deploy API",
            subject="API deployment",
            value="Friday",
            original_text="I'll deploy the new API this Friday.",
            start_time=6,
            end_time=11,
            confidence_score=0.94,
        ),
        Event(
            meeting_id=meeting.id,
            extraction_run_id=extraction_run.id,
            event_type=EventType.RISK,
            title="Security review incomplete",
            subject="Security review",
            value="Incomplete",
            original_text="The security review isn't complete.",
            start_time=12,
            end_time=17,
            confidence_score=0.88,
        ),
        Event(
            meeting_id=meeting.id,
            extraction_run_id=extraction_run.id,
            event_type=EventType.PROPOSAL,
            title="Deploy next Monday",
            subject="API deployment",
            value="Next Monday",
            original_text="Could we instead deploy next Monday?",
            start_time=18,
            end_time=23,
            confidence_score=0.81,
        ),
    ]
    session.add_all(events)
    session.commit()
    return meeting, events


def intelligence_output(events: list[Event]) -> MeetingIntelligenceOutput:
    return MeetingIntelligenceOutput(
        summary="The meeting covered deployment timing and an incomplete security review.",
        commitments=[IntelligenceItem(title="Deploy API", summary="Deploy API Friday.", event_ids=[events[0].id], confidence=0.94)],
        risks=[IntelligenceItem(title="Security review", summary="Security review is incomplete.", event_ids=[events[1].id], confidence=0.88)],
        proposals=[IntelligenceItem(title="Deploy next Monday", summary="Monday was proposed as an alternative.", event_ids=[events[2].id], confidence=0.81)],
        highlights=[IntelligenceItem(title="Deployment timing", summary="Deployment timing was discussed.", event_ids=[events[0].id, events[2].id])],
        open_items=[IntelligenceItem(title="Deployment timing", summary="Deployment timing requires clarification.", event_ids=[events[0].id, events[2].id])],
    )


def test_intelligence_persistence_sections_and_temporal_boundary(database) -> None:
    meeting, events = create_event_fixture(database)
    provider = DeterministicFakeIntelligenceProvider(intelligence_output(events))

    state = generate_meeting_intelligence(database, meeting.id, provider)

    assert state.intelligence is not None
    assert state.intelligence.status == MeetingIntelligenceStatus.COMPLETED
    assert state.intelligence.summary.startswith("The meeting")
    assert state.intelligence.sections["commitments"][0]["event_ids"] == [events[0].id]
    assert state.intelligence.sections["proposals"][0]["event_ids"] == [events[2].id]
    assert "supersedes_event_id" not in state.intelligence.sections["proposals"][0]
    assert database.scalar(select(func.count(Event.id))) == 3


def test_invalid_cross_meeting_reference_is_rejected(database) -> None:
    meeting_a, events_a = create_event_fixture(database)
    meeting_b, events_b = create_event_fixture(database)
    output = MeetingIntelligenceOutput(
        summary="Invalid cross-meeting output",
        commitments=[IntelligenceItem(title="Bad", summary="Bad", event_ids=[events_b[0].id])],
    )
    with pytest.raises(IntelligenceError, match="Invalid event reference"):
        generate_meeting_intelligence(database, meeting_a.id, DeterministicFakeIntelligenceProvider(output))
    assert database.scalar(select(func.count(MeetingIntelligence.id)).where(MeetingIntelligence.meeting_id == meeting_a.id)) == 0


def test_empty_events_and_prerequisite(database) -> None:
    meeting = Meeting(title="No events", source_type=SourceType.AUDIO, status=MeetingStatus.UPLOADED)
    database.add(meeting)
    database.commit()
    with pytest.raises(IntelligenceError, match="Event extraction must be completed"):
        generate_meeting_intelligence(database, meeting.id, DeterministicFakeIntelligenceProvider(MeetingIntelligenceOutput(summary="none")))

    extraction_run = EventExtractionRun(
        meeting_id=meeting.id,
        provider="test-fake-events",
        configuration_key="empty-events",
        status=EventExtractionStatus.COMPLETED,
    )
    database.add(extraction_run)
    database.commit()
    output = MeetingIntelligenceOutput(summary="No structured events were detected in this meeting.")
    state = generate_meeting_intelligence(database, meeting.id, DeterministicFakeIntelligenceProvider(output))
    assert state.intelligence.sections["decisions"] == []


def test_idempotency_and_retry(database) -> None:
    meeting, events = create_event_fixture(database)
    provider = DeterministicFakeIntelligenceProvider(intelligence_output(events))
    first = generate_meeting_intelligence(database, meeting.id, provider)
    second = generate_meeting_intelligence(database, meeting.id, provider)
    assert second.reused is True
    assert provider.calls == 1
    assert database.scalar(select(func.count(MeetingIntelligenceRun.id)).where(MeetingIntelligenceRun.meeting_id == meeting.id)) == 1

    retry_meeting, retry_events = create_event_fixture(database)
    failing = DeterministicFakeIntelligenceProvider(MeetingIntelligenceOutput(summary="unused"), IntelligenceError("provider failed"))
    with pytest.raises(IntelligenceError, match="provider failed"):
        generate_meeting_intelligence(database, retry_meeting.id, failing)
    retry = generate_meeting_intelligence(database, retry_meeting.id, DeterministicFakeIntelligenceProvider(intelligence_output(retry_events)))
    assert retry.run.status == MeetingIntelligenceStatus.COMPLETED


def test_intelligence_api_and_worker(database, monkeypatch: pytest.MonkeyPatch) -> None:
    meeting, events = create_event_fixture(database)
    provider = DeterministicFakeIntelligenceProvider(intelligence_output(events))
    generate_meeting_intelligence(database, meeting.id, provider)

    import app.api.intelligence as intelligence_api

    monkeypatch.setattr(intelligence_api, "create_meeting_intelligence_provider", lambda: provider)
    monkeypatch.setattr(
        intelligence_api,
        "enqueue_meeting_intelligence_job",
        lambda meeting_id, **kwargs: JobStatus("intelligence-job", meeting_id, "QUEUED"),
    )
    app.dependency_overrides[get_db] = lambda: database
    try:
        with TestClient(app) as client:
            latest = client.get(f"/api/meetings/{meeting.id}/intelligence")
            assert latest.status_code == 200
            intelligence_id = latest.json()["data"]["id"]
            detail = client.get(f"/api/meetings/{meeting.id}/intelligence/{intelligence_id}")
            assert detail.status_code == 200
            status = client.get(f"/api/meetings/{meeting.id}/intelligence/status")
            assert status.status_code == 200
            assert status.json()["data"]["event_count"] == 3
            queued = client.post(f"/api/meetings/{meeting.id}/intelligence/generate")
            assert queued.status_code == 200
            assert queued.json()["data"]["status"] == "COMPLETED"
    finally:
        app.dependency_overrides.clear()

    import app.worker as worker

    class DummySession:
        def close(self) -> None:
            pass

    statuses: list[str] = []
    monkeypatch.setattr(worker, "SessionLocal", lambda: DummySession())
    monkeypatch.setattr(worker, "update_job", lambda job_id, meeting_id, status, error=None: statuses.append(status.value if hasattr(status, "value") else status))
    monkeypatch.setattr(worker, "create_meeting_intelligence_provider", lambda: provider)
    received = {}

    def fake_generate(
        db,
        meeting_id,
        provider,
        **kwargs,
    ):
        received.update(kwargs)

    monkeypatch.setattr(
        worker,
        "generate_meeting_intelligence",
        fake_generate,
    )

    worker.process_transcription_job(
        {
            "kind": "meeting_intelligence",
            "job_id": "job",
            "meeting_id": meeting.id,
            "generation_run_id": "test-run",
            "expected_snapshot_key": "test-key",
        }
    )

    assert statuses == ["PROCESSING", "COMPLETED"]

    assert received == {
        "generation_run_id": "test-run",
        "expected_snapshot_key": "test-key",
    }


def test_intelligence_receives_temporal_state(database):

    from app.models.entities import EventTemporalState

    meeting, events = create_event_fixture(database)

    events[0].temporal_state = EventTemporalState.SUPERSEDED

    database.commit()

    class CapturingProvider(
        DeterministicFakeIntelligenceProvider
    ):
        def synthesize(self, events, meeting_context=None):
            self.received_events = events
            return super().synthesize(
                events,
                meeting_context,
            )

    provider = CapturingProvider(
        intelligence_output(events)
    )

    generate_meeting_intelligence(
        database,
        meeting.id,
        provider,
    )

    received = {
        event.id: event
        for event in provider.received_events
    }

    assert (
        received[events[0].id].temporal_state
        == EventTemporalState.SUPERSEDED
    )

    assert (
        received[events[1].id].temporal_state
        == EventTemporalState.ACTIVE
    )


def test_intelligence_cache_invalidated_by_temporal_state(
    database,
):
    from app.models.entities import EventTemporalState

    meeting, events = create_event_fixture(database)

    provider = DeterministicFakeIntelligenceProvider(
        intelligence_output(events)
    )

    first = generate_meeting_intelligence(
        database,
        meeting.id,
        provider,
    )

    events[0].temporal_state = EventTemporalState.SUPERSEDED

    database.commit()

    second = generate_meeting_intelligence(
        database,
        meeting.id,
        provider,
    )

    assert second.reused is False
    assert provider.calls == 2

    assert first.run.id != second.run.id

    assert (
        first.run.configuration_key
        != second.run.configuration_key
    )

    third = generate_meeting_intelligence(
        database,
        meeting.id,
        provider,
    )

    assert third.reused is True
    assert provider.calls == 2


def test_intelligence_cache_invalidated_by_event_content(
    database,
):
    meeting, events = create_event_fixture(database)

    provider = DeterministicFakeIntelligenceProvider(
        intelligence_output(events)
    )

    first = generate_meeting_intelligence(
        database,
        meeting.id,
        provider,
    )

    events[0].value = "Monday"

    database.commit()

    second = generate_meeting_intelligence(
        database,
        meeting.id,
        provider,
    )

    assert second.reused is False
    assert provider.calls == 2
    assert first.run.id != second.run.id


def test_intelligence_cache_invalidated_by_meeting_context(
    database,
):
    meeting, events = create_event_fixture(database)

    provider = DeterministicFakeIntelligenceProvider(
        intelligence_output(events)
    )

    first = generate_meeting_intelligence(
        database,
        meeting.id,
        provider,
    )

    meeting.title = "Updated deployment discussion"

    database.commit()

    second = generate_meeting_intelligence(
        database,
        meeting.id,
        provider,
    )

    assert second.reused is False
    assert provider.calls == 2
    assert first.run.id != second.run.id


def test_intelligence_api_cache_invalidation(
    database,
    monkeypatch,
):
    import app.api.intelligence as intelligence_api

    from app.models.entities import EventTemporalState

    meeting, events = create_event_fixture(database)

    provider = DeterministicFakeIntelligenceProvider(
        intelligence_output(events)
    )

    generate_meeting_intelligence(
        database,
        meeting.id,
        provider,
    )

    monkeypatch.setattr(
        intelligence_api,
        "create_meeting_intelligence_provider",
        lambda: provider,
    )

    monkeypatch.setattr(
        intelligence_api,
        "enqueue_meeting_intelligence_job",
        lambda meeting_id, **kwargs: JobStatus(
            "new-intelligence-job",
            meeting_id,
            "QUEUED",
        ),
    )

    app.dependency_overrides[get_db] = lambda: database

    try:
        with TestClient(app) as client:

            endpoint = (
                f"/api/meetings/{meeting.id}"
                "/intelligence/generate"
            )

            cached = client.post(endpoint)

            assert cached.status_code == 200
            assert (
                cached.json()["data"]["status"]
                == "COMPLETED"
            )

            events[0].temporal_state = (
                EventTemporalState.SUPERSEDED
            )

            database.commit()

            refreshed = client.post(endpoint)

            assert refreshed.status_code == 202

            assert (
                refreshed.json()["data"]["status"]
                == "QUEUED"
            )

            assert (
                refreshed.json()["data"]["job_id"]
                == "new-intelligence-job"
            )

            generated = generate_meeting_intelligence(
                database,
                meeting.id,
                provider,
            )

            assert generated.reused is False

            cached_again = client.post(endpoint)

            assert cached_again.status_code == 200

            assert (
                cached_again.json()["data"]["status"]
                == "COMPLETED"
            )

            assert provider.calls == 2

    finally:
        app.dependency_overrides.clear()


def test_intelligence_historical_report_retrieval(
    database,
):
    from app.models.entities import EventTemporalState

    meeting, events = create_event_fixture(database)

    provider = DeterministicFakeIntelligenceProvider(
        intelligence_output(events)
    )

    first = generate_meeting_intelligence(
        database,
        meeting.id,
        provider,
    )

    events[0].temporal_state = (
        EventTemporalState.COMPLETED
    )

    database.commit()

    second = generate_meeting_intelligence(
        database,
        meeting.id,
        provider,
    )

    assert first.intelligence.id != second.intelligence.id

    app.dependency_overrides[get_db] = lambda: database

    try:
        with TestClient(app) as client:

            for state in (first, second):

                response = client.get(
                    f"/api/meetings/{meeting.id}"
                    f"/intelligence/{state.intelligence.id}"
                )

                assert response.status_code == 200

                assert (
                    response.json()["data"]["id"]
                    == state.intelligence.id
                )

    finally:
        app.dependency_overrides.clear()

def test_generation_captures_event_inputs_once(
    database,
    monkeypatch,
):
    import app.services.intelligence as service

    meeting, events = create_event_fixture(database)

    provider = DeterministicFakeIntelligenceProvider(
        intelligence_output(events)
    )

    original = service._event_inputs
    calls = []

    def tracked_inputs(db, meeting_id, extraction_run_id):
        calls.append((meeting_id, extraction_run_id))

        return original(
            db,
            meeting_id,
            extraction_run_id,
        )

    monkeypatch.setattr(
        service,
        "_event_inputs",
        tracked_inputs,
    )

    state = service.generate_meeting_intelligence(
        database,
        meeting.id,
        provider,
    )

    assert state.intelligence is not None
    assert len(calls) == 1
    assert provider.calls == 1

def test_report_key_matches_provider_inputs(database):
    import app.services.intelligence as service

    meeting, events = create_event_fixture(database)

    class CapturingProvider(
        DeterministicFakeIntelligenceProvider
    ):
        def synthesize(self, events, meeting_context=None):
            self.received_events = [
                event.model_copy(deep=True)
                for event in events
            ]

            self.received_context = meeting_context

            return super().synthesize(
                events,
                meeting_context,
            )

    provider = CapturingProvider(
        intelligence_output(events)
    )

    state = service.generate_meeting_intelligence(
        database,
        meeting.id,
        provider,
    )

    expected_key = service._snapshot_key_from_inputs(
        meeting_id=meeting.id,
        meeting_context=provider.received_context,
        extraction_run_id=events[0].extraction_run_id,
        provider=provider,
        inputs=provider.received_events,
    )

    assert state.run.configuration_key == expected_key

    assert (
        state.intelligence.configuration_key
        == expected_key
    )

def test_snapshot_preserved_during_generation(
    database,
):
    import app.services.intelligence as service

    from app.models.entities import EventTemporalState

    meeting, events = create_event_fixture(database)

    class ChangingProvider(
        DeterministicFakeIntelligenceProvider
    ):
        def synthesize(self, inputs, meeting_context=None):

            self.received_events = [
                event.model_copy(deep=True)
                for event in inputs
            ]

            self.received_context = meeting_context

            # Simulate a state change during LLM synthesis.
            events[0].temporal_state = (
                EventTemporalState.COMPLETED
            )

            meeting.title = "Updated meeting context"

            database.commit()

            return super().synthesize(
                inputs,
                meeting_context,
            )

    provider = ChangingProvider(
        intelligence_output(events)
    )

    state = service.generate_meeting_intelligence(
        database,
        meeting.id,
        provider,
    )

    captured_key = service._snapshot_key_from_inputs(
        meeting_id=meeting.id,
        meeting_context=provider.received_context,
        extraction_run_id=events[0].extraction_run_id,
        provider=provider,
        inputs=provider.received_events,
    )

    current_key = service.intelligence_snapshot_key(
        database,
        meeting.id,
        events[0].extraction_run_id,
        provider,
    )

    assert (
        provider.received_events[0].temporal_state
        == EventTemporalState.ACTIVE
    )

    assert (
        events[0].temporal_state
        == EventTemporalState.COMPLETED
    )

    assert state.intelligence.configuration_key == captured_key

    assert captured_key != current_key

def test_queued_snapshot_generation(database):
    from app.services.intelligence import (
        intelligence_snapshot_key,
    )

    meeting, events = create_event_fixture(database)

    provider = DeterministicFakeIntelligenceProvider(
        intelligence_output(events)
    )

    key = intelligence_snapshot_key(
        database,
        meeting.id,
        events[0].extraction_run_id,
        provider,
    )

    run = MeetingIntelligenceRun(
        meeting_id=meeting.id,
        provider=provider.name,
        provider_model=provider.model_name,
        configuration_key=key,
        status=MeetingIntelligenceStatus.QUEUED,
    )

    database.add(run)
    database.commit()

    state = generate_meeting_intelligence(
        database,
        meeting.id,
        provider,
        generation_run_id=run.id,
        expected_snapshot_key=key,
    )

    assert state.run.id == run.id

    assert (
        state.run.status
        == MeetingIntelligenceStatus.COMPLETED
    )

    assert state.intelligence.configuration_key == key

    assert provider.calls == 1

def test_queued_snapshot_change_rejected(database):
    from app.models.entities import EventTemporalState

    from app.services.intelligence import (
        intelligence_snapshot_key,
    )

    meeting, events = create_event_fixture(database)

    provider = DeterministicFakeIntelligenceProvider(
        intelligence_output(events)
    )

    key = intelligence_snapshot_key(
        database,
        meeting.id,
        events[0].extraction_run_id,
        provider,
    )

    run = MeetingIntelligenceRun(
        meeting_id=meeting.id,
        provider=provider.name,
        provider_model=provider.model_name,
        configuration_key=key,
        status=MeetingIntelligenceStatus.QUEUED,
    )

    database.add(run)
    database.commit()

    events[0].temporal_state = (
        EventTemporalState.COMPLETED
    )

    database.commit()

    with pytest.raises(
        IntelligenceError,
        match="INTELLIGENCE_SNAPSHOT_CHANGED",
    ):
        generate_meeting_intelligence(
            database,
            meeting.id,
            provider,
            generation_run_id=run.id,
            expected_snapshot_key=key,
        )

    database.refresh(run)

    assert (
        run.status
        == MeetingIntelligenceStatus.FAILED
    )

    assert run.error == "INTELLIGENCE_SNAPSHOT_CHANGED"

    assert provider.calls == 0

    assert database.scalar(
        select(func.count(MeetingIntelligence.id))
        .where(
            MeetingIntelligence.meeting_id == meeting.id
        )
    ) == 0

    # A fresh request can still succeed.
    refreshed = generate_meeting_intelligence(
        database,
        meeting.id,
        provider,
    )

    assert refreshed.run.id != run.id

    assert (
        refreshed.run.status
        == MeetingIntelligenceStatus.COMPLETED
    )

def test_intelligence_queue_commits_before_publish(
    database,
    monkeypatch,
):
    import app.api.intelligence as intelligence_api

    meeting, events = create_event_fixture(database)

    provider = DeterministicFakeIntelligenceProvider(
        intelligence_output(events)
    )

    monkeypatch.setattr(
        intelligence_api,
        "create_meeting_intelligence_provider",
        lambda: provider,
    )

    published = []

    def fake_enqueue(
        meeting_id,
        *,
        generation_run_id,
        expected_snapshot_key,
    ):

        with Session(database.get_bind()) as observer:

            run = observer.get(
                MeetingIntelligenceRun,
                generation_run_id,
            )

            assert run is not None

            assert run.meeting_id == meeting_id

            assert (
                run.status
                == MeetingIntelligenceStatus.QUEUED
            )

            assert (
                run.configuration_key
                == expected_snapshot_key
            )

        published.append(generation_run_id)

        return JobStatus(
            "committed-job",
            meeting_id,
            "QUEUED",
        )

    monkeypatch.setattr(
        intelligence_api,
        "enqueue_meeting_intelligence_job",
        fake_enqueue,
    )

    app.dependency_overrides[get_db] = lambda: database

    try:
        with TestClient(app) as client:

            response = client.post(
                f"/api/meetings/{meeting.id}"
                "/intelligence/generate"
            )

            assert response.status_code == 202

            assert len(published) == 1

    finally:
        app.dependency_overrides.clear()

def test_intelligence_queue_failure_retryable(
    database,
    monkeypatch,
):
    import app.api.intelligence as intelligence_api

    from app.services.jobs import JobQueueError

    meeting, events = create_event_fixture(database)

    provider = DeterministicFakeIntelligenceProvider(
        intelligence_output(events)
    )

    monkeypatch.setattr(
        intelligence_api,
        "create_meeting_intelligence_provider",
        lambda: provider,
    )

    def failing_enqueue(*args, **kwargs):
        raise JobQueueError("Redis unavailable")

    monkeypatch.setattr(
        intelligence_api,
        "enqueue_meeting_intelligence_job",
        failing_enqueue,
    )

    app.dependency_overrides[get_db] = lambda: database

    try:
        with TestClient(app) as client:

            endpoint = (
                f"/api/meetings/{meeting.id}"
                "/intelligence/generate"
            )

            failed = client.post(endpoint)

            assert failed.status_code == 503

            run = database.scalar(
                select(MeetingIntelligenceRun).where(
                    MeetingIntelligenceRun.meeting_id
                    == meeting.id
                )
            )

            assert (
                run.status
                == MeetingIntelligenceStatus.FAILED
            )

            run_id = run.id

            monkeypatch.setattr(
                intelligence_api,
                "enqueue_meeting_intelligence_job",
                lambda meeting_id, **kwargs: JobStatus(
                    "retry-job",
                    meeting_id,
                    "QUEUED",
                ),
            )

            retried = client.post(endpoint)

            assert retried.status_code == 202

            database.refresh(run)

            assert run.id == run_id

            assert (
                run.status
                == MeetingIntelligenceStatus.QUEUED
            )

            assert run.error is None

    finally:
        app.dependency_overrides.clear()

def test_intelligence_freshness_current(database):
    from app.services.intelligence import (
        get_intelligence_freshness,
    )

    meeting, events = create_event_fixture(database)

    provider = DeterministicFakeIntelligenceProvider(
        intelligence_output(events)
    )

    state = generate_meeting_intelligence(
        database, meeting.id, provider
    )

    assert get_intelligence_freshness(
        database, state.intelligence, provider
    ) == "CURRENT"


def test_intelligence_freshness_after_temporal_change(database):
    from app.models.entities import EventTemporalState
    from app.services.intelligence import (
        get_intelligence_freshness,
    )

    meeting, events = create_event_fixture(database)

    provider = DeterministicFakeIntelligenceProvider(
        intelligence_output(events)
    )

    state = generate_meeting_intelligence(
        database, meeting.id, provider
    )

    events[0].temporal_state = EventTemporalState.COMPLETED
    database.commit()

    assert get_intelligence_freshness(
        database, state.intelligence, provider
    ) == "STALE"


def test_intelligence_freshness_provider_change(database):
    from app.services.intelligence import (
        get_intelligence_freshness,
    )

    meeting, events = create_event_fixture(database)

    provider = DeterministicFakeIntelligenceProvider(
        intelligence_output(events)
    )

    state = generate_meeting_intelligence(
        database, meeting.id, provider
    )

    provider.model_name = "updated-model"

    assert get_intelligence_freshness(
        database, state.intelligence, provider
    ) == "STALE"


def test_intelligence_api_freshness_lifecycle(
    database,
    monkeypatch,
):
    import app.api.intelligence as intelligence_api
    from app.models.entities import EventTemporalState

    meeting, events = create_event_fixture(database)

    provider = DeterministicFakeIntelligenceProvider(
        intelligence_output(events)
    )

    first = generate_meeting_intelligence(
        database, meeting.id, provider
    )

    monkeypatch.setattr(
        intelligence_api,
        "create_meeting_intelligence_provider",
        lambda: provider,
    )

    app.dependency_overrides[get_db] = lambda: database

    endpoint = f"/api/meetings/{meeting.id}/intelligence"

    try:
        with TestClient(app) as client:

            current = client.get(endpoint)

            assert current.status_code == 200
            assert current.json()["data"]["freshness"] == "CURRENT"

            events[0].temporal_state = EventTemporalState.COMPLETED
            database.commit()

            stale = client.get(endpoint)

            assert stale.status_code == 200
            assert stale.json()["data"]["freshness"] == "STALE"

            second = generate_meeting_intelligence(
                database, meeting.id, provider
            )

            refreshed = client.get(endpoint)

            assert refreshed.status_code == 200
            assert refreshed.json()["data"]["freshness"] == "CURRENT"
            assert refreshed.json()["data"]["id"] == second.intelligence.id

            historical = client.get(
                f"{endpoint}/{first.intelligence.id}"
            )

            assert historical.status_code == 200
            assert historical.json()["data"]["freshness"] == "STALE"
            assert historical.json()["data"]["id"] == first.intelligence.id

    finally:
        app.dependency_overrides.clear()


def test_intelligence_freshness_unknown(
    database,
    monkeypatch,
):
    import app.api.intelligence as intelligence_api

    meeting, events = create_event_fixture(database)

    provider = DeterministicFakeIntelligenceProvider(
        intelligence_output(events)
    )

    state = generate_meeting_intelligence(
        database, meeting.id, provider
    )

    def unavailable_provider():
        raise IntelligenceError("Provider unavailable")

    monkeypatch.setattr(
        intelligence_api,
        "create_meeting_intelligence_provider",
        unavailable_provider,
    )

    app.dependency_overrides[get_db] = lambda: database

    try:
        with TestClient(app) as client:

            response = client.get(
                f"/api/meetings/{meeting.id}/intelligence"
            )

            assert response.status_code == 200
            assert response.json()["data"]["freshness"] == "UNKNOWN"
            assert response.json()["data"]["id"] == state.intelligence.id

    finally:
        app.dependency_overrides.clear()