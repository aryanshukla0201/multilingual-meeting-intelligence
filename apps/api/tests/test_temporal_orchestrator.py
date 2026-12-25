
from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sqlalchemy import select

from app.models.entities import (
    Event,
    EventExtractionRun,
    EventExtractionStatus,
    EventRelationship,
    EventRelationshipType,
    EventTemporalState,
)

from app.services.temporal_orchestrator import (
    TemporalOrchestrationError,
    process_meeting_temporal_intelligence,
)

from app.settings import settings

from test_temporal_inference_integration import (
    database,
    BASE_TIME,
    _meeting,
    _event,
    _attach_evidence,
)


def _completed_run(db, meeting, events):

    run = EventExtractionRun(
        meeting_id=meeting.id,
        provider="test",
        provider_model="test-model",
        configuration_key=f"test-{meeting.id}",
        status=EventExtractionStatus.COMPLETED,
        started_at=BASE_TIME,
        completed_at=BASE_TIME,
    )

    db.add(run)
    db.flush()

    for event in events:
        event.extraction_run_id = run.id

    db.flush()

    return run


@pytest.fixture
def orchestration_pair(database, monkeypatch):

    monkeypatch.setattr(
        settings,
        "temporal_deterministic_min_confidence",
        0.80,
    )

    meeting = _meeting(database)

    target = _event(
        database,
        meeting,
        "Deploy application Friday.",
        start=0,
    )

    source = _event(
        database,
        meeting,
        "Deployment rescheduled to Monday.",
        start=20,
    )

    _attach_evidence(database, target)
    _attach_evidence(database, source)

    run = _completed_run(
        database,
        meeting,
        [target, source],
    )

    database.commit()

    return meeting, run, target, source


def test_orchestrator_creates_relationship(
    database,
    orchestration_pair,
):
    meeting, run, target, source = orchestration_pair

    result = process_meeting_temporal_intelligence(
        database,
        meeting.id,
        run.id,
    )

    assert result.events_processed == 2
    assert result.proposals_generated == 1
    assert result.relationships_created == 1
    assert result.relationships_reused == 0

    assert target.temporal_state == EventTemporalState.SUPERSEDED
    assert source.temporal_state == EventTemporalState.ACTIVE

    relationship = database.scalar(
        select(EventRelationship)
    )

    assert relationship.source_event_id == source.id
    assert relationship.target_event_id == target.id

    assert (
        relationship.relationship_type
        == EventRelationshipType.SUPERSEDES
    )


def test_orchestrator_chronological_order(
    database,
    orchestration_pair,
):
    meeting, run, target, source = orchestration_pair

    result = process_meeting_temporal_intelligence(
        database,
        meeting.id,
        run.id,
    )

    assert [
        item.event_id
        for item in result.event_results
    ] == [target.id, source.id]


def test_orchestrator_idempotent(
    database,
    orchestration_pair,
):
    meeting, run, _, _ = orchestration_pair

    first = process_meeting_temporal_intelligence(
        database,
        meeting.id,
        run.id,
    )

    database.commit()

    second = process_meeting_temporal_intelligence(
        database,
        meeting.id,
        run.id,
    )

    assert first.relationships_created == 1
    assert second.relationships_created == 0
    assert second.relationships_reused == 1

    assert len(
        database.scalars(
            select(EventRelationship)
        ).all()
    ) == 1


def test_orchestrator_cross_meeting(
    database,
    monkeypatch,
):
    monkeypatch.setattr(
        settings,
        "temporal_deterministic_min_confidence",
        0.80,
    )

    first = _meeting(
        database,
        title="Initial planning",
        started_at=BASE_TIME,
    )

    second = _meeting(
        database,
        title="Follow-up meeting",
        started_at=BASE_TIME + timedelta(days=1),
    )

    target = _event(
        database,
        first,
        "Deploy application Friday.",
        start=0,
    )

    source = _event(
        database,
        second,
        "Deployment rescheduled to Monday.",
        start=0,
    )

    _attach_evidence(database, target)
    _attach_evidence(database, source)

    _completed_run(database, first, [target])

    run = _completed_run(
        database,
        second,
        [source],
    )

    database.commit()

    result = process_meeting_temporal_intelligence(
        database,
        second.id,
        run.id,
        include_cross_meeting=True,
    )

    assert result.relationships_created == 1
    assert target.temporal_state == EventTemporalState.SUPERSEDED

    relationship = database.scalar(
        select(EventRelationship)
    )

    assert relationship.source_event_id == source.id
    assert relationship.target_event_id == target.id

    assert (
        relationship.metadata_json["source_meeting_id"]
        == second.id
    )

    assert (
        relationship.metadata_json["target_meeting_id"]
        == first.id
    )


def test_orchestrator_empty_run(database):

    meeting = _meeting(database)
    run = _completed_run(database, meeting, [])

    result = process_meeting_temporal_intelligence(
        database,
        meeting.id,
        run.id,
    )

    assert result.events_processed == 0
    assert result.relationships_created == 0
    assert result.event_results == []


def test_orchestrator_missing_meeting(database):

    with pytest.raises(
        TemporalOrchestrationError,
        match="Meeting not found",
    ):
        process_meeting_temporal_intelligence(
            database,
            "missing-meeting",
            "missing-run",
        )


def test_orchestrator_missing_run(database):

    meeting = _meeting(database)

    with pytest.raises(
        TemporalOrchestrationError,
        match="Extraction run not found",
    ):
        process_meeting_temporal_intelligence(
            database,
            meeting.id,
            "missing-run",
        )


def test_orchestrator_wrong_meeting(
    database,
    orchestration_pair,
):
    _, run, _, _ = orchestration_pair

    other = _meeting(
        database,
        title="Unrelated meeting",
    )

    with pytest.raises(
        TemporalOrchestrationError,
        match="another meeting",
    ):
        process_meeting_temporal_intelligence(
            database,
            other.id,
            run.id,
        )


def test_orchestrator_incomplete_extraction(
    database,
    orchestration_pair,
):
    meeting, run, _, _ = orchestration_pair

    run.status = EventExtractionStatus.PROCESSING
    database.flush()

    with pytest.raises(
        TemporalOrchestrationError,
        match="must be completed",
    ):
        process_meeting_temporal_intelligence(
            database,
            meeting.id,
            run.id,
        )


@pytest.mark.parametrize("limit", [0, 101])
def test_orchestrator_invalid_candidate_limit(
    database,
    orchestration_pair,
    limit,
):
    meeting, run, _, _ = orchestration_pair

    with pytest.raises(
        TemporalOrchestrationError,
        match="Invalid temporal candidate limit",
    ):
        process_meeting_temporal_intelligence(
            database,
            meeting.id,
            run.id,
            max_candidates=limit,
        )


def test_orchestrator_atomic_failure(
    database,
    orchestration_pair,
    monkeypatch,
):
    from app.services import temporal_orchestrator

    meeting, run, target, _ = orchestration_pair

    original = temporal_orchestrator.persist_temporal_proposal

    def fail_after_persistence(*args, **kwargs):

        original(*args, **kwargs)

        raise RuntimeError("Simulated orchestration failure")

    monkeypatch.setattr(
        temporal_orchestrator,
        "persist_temporal_proposal",
        fail_after_persistence,
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated orchestration failure",
    ):
        process_meeting_temporal_intelligence(
            database,
            meeting.id,
            run.id,
        )

    database.expire_all()

    assert target.temporal_state == EventTemporalState.ACTIVE

    assert database.scalars(
        select(EventRelationship)
    ).all() == []


def test_orchestrator_deterministic_only(
    database,
    orchestration_pair,
    monkeypatch,
):
    from app.services import temporal_orchestrator

    meeting, run, _, _ = orchestration_pair

    original = (
        temporal_orchestrator
        .infer_validated_temporal_relationships
    )

    calls = []

    def inspect_inference(*args, **kwargs):

        calls.append(kwargs.get("enable_llm"))

        return original(*args, **kwargs)

    monkeypatch.setattr(
        temporal_orchestrator,
        "infer_validated_temporal_relationships",
        inspect_inference,
    )

    monkeypatch.setattr(
        settings,
        "temporal_inference_enabled",
        True,
    )

    process_meeting_temporal_intelligence(
        database,
        meeting.id,
        run.id,
    )

    assert calls == [False, False]


# Worker integration


@pytest.fixture
def worker_dependencies(monkeypatch):

    from app import worker

    db = Mock()

    extraction = SimpleNamespace(
        run=SimpleNamespace(id="run-1")
    )

    temporal_result = SimpleNamespace(
        relationships_created=1,
        relationships_reused=0,
    )

    provider = Mock()

    extract = Mock(return_value=extraction)
    process = Mock(return_value=temporal_result)
    update = Mock()

    monkeypatch.setattr(
        worker,
        "SessionLocal",
        lambda: db,
    )

    monkeypatch.setattr(
        worker,
        "create_event_extraction_provider",
        lambda: provider,
    )

    monkeypatch.setattr(
        worker,
        "extract_meeting_events",
        extract,
    )

    monkeypatch.setattr(
        worker,
        "process_meeting_temporal_intelligence",
        process,
    )

    monkeypatch.setattr(
        worker,
        "update_job",
        update,
    )

    return worker, db, extract, process, update


def _worker_payload():

    return {
        "kind": "event_extraction",
        "job_id": "job-1",
        "meeting_id": "meeting-1",
    }


def test_worker_temporal_disabled(
    worker_dependencies,
    monkeypatch,
):
    worker, db, extract, process, update = worker_dependencies

    monkeypatch.setattr(
        settings,
        "temporal_auto_processing_enabled",
        False,
    )

    worker.process_transcription_job(
        _worker_payload()
    )

    extract.assert_called_once()
    process.assert_not_called()

    db.commit.assert_not_called()
    db.close.assert_called_once()

    update.assert_called_with(
        "job-1",
        "meeting-1",
        "COMPLETED",
    )


def test_worker_temporal_enabled(
    worker_dependencies,
    monkeypatch,
):
    worker, db, extract, process, update = worker_dependencies

    monkeypatch.setattr(
        settings,
        "temporal_auto_processing_enabled",
        True,
    )

    worker.process_transcription_job(
        _worker_payload()
    )

    extract.assert_called_once()

    process.assert_called_once_with(
        db,
        "meeting-1",
        "run-1",
    )

    db.commit.assert_called_once()
    db.close.assert_called_once()

    update.assert_called_with(
        "job-1",
        "meeting-1",
        "COMPLETED",
    )


def test_worker_temporal_failure(
    worker_dependencies,
    monkeypatch,
):
    worker, db, extract, process, update = worker_dependencies

    monkeypatch.setattr(
        settings,
        "temporal_auto_processing_enabled",
        True,
    )

    process.side_effect = TemporalOrchestrationError(
        "Simulated temporal failure"
    )

    worker.process_transcription_job(
        _worker_payload()
    )

    extract.assert_called_once()
    process.assert_called_once()

    db.commit.assert_not_called()
    db.rollback.assert_called_once()
    db.close.assert_called_once()

    update.assert_called_with(
        "job-1",
        "meeting-1",
        "FAILED",
        "Simulated temporal failure",
    )


def test_worker_extraction_failure(
    worker_dependencies,
    monkeypatch,
):
    from app.services.event_service import EventServiceError

    worker, db, extract, process, update = worker_dependencies

    monkeypatch.setattr(
        settings,
        "temporal_auto_processing_enabled",
        True,
    )

    extract.side_effect = EventServiceError(
        "EXTRACTION_FAILED",
        "Simulated extraction failure",
    )

    worker.process_transcription_job(
        _worker_payload()
    )

    process.assert_not_called()

    db.commit.assert_not_called()
    db.rollback.assert_called_once()
    db.close.assert_called_once()

    update.assert_called_with(
        "job-1",
        "meeting-1",
        "FAILED",
        "Simulated extraction failure",
    )


def _chronology_fixture(database):

    from app.services.temporal_service import (
        create_event_relationship,
    )

    original_meeting = _meeting(
        database,
        title="Original commitment",
        started_at=BASE_TIME,
    )

    older_meeting = _meeting(
        database,
        title="Older cancellation",
        started_at=BASE_TIME + timedelta(days=1),
    )

    newer_meeting = _meeting(
        database,
        title="Newer reopening",
        started_at=BASE_TIME + timedelta(days=2),
    )

    target = _event(
        database,
        original_meeting,
        "Deploy application Friday.",
        start=0,
        state=EventTemporalState.CANCELLED,
    )

    older_source = _event(
        database,
        older_meeting,
        "Deployment cancelled.",
        start=0,
    )

    newer_source = _event(
        database,
        newer_meeting,
        "Deployment reopened.",
        start=0,
    )

    for event in (target, older_source, newer_source):
        _attach_evidence(database, event)

    _completed_run(
        database,
        original_meeting,
        [target],
    )

    older_run = _completed_run(
        database,
        older_meeting,
        [older_source],
    )

    _completed_run(
        database,
        newer_meeting,
        [newer_source],
    )

    relationship = create_event_relationship(
        database,
        meeting_id=newer_meeting.id,
        source_event_id=newer_source.id,
        target_event_id=target.id,
        relationship_type=EventRelationshipType.REOPENS,
        confidence=0.95,
        rationale="Verified newer reopening.",
        metadata={
            "origin": "temporal-inference",
            "method": "DETERMINISTIC",
            "state_change_applied": True,
        },
        update_state=True,
    )

    database.commit()

    assert target.temporal_state == EventTemporalState.REOPENED

    return (
        target,
        older_source,
        newer_source,
        older_meeting,
        older_run,
        relationship,
    )


def test_chronology_detects_newer_transition(database):

    from app.services.temporal_persistence import (
        _has_newer_state_transition,
    )

    target, older, newer, _, _, _ = (
        _chronology_fixture(database)
    )

    assert _has_newer_state_transition(
        database,
        older,
        target,
    ) is True

    assert _has_newer_state_transition(
        database,
        newer,
        target,
    ) is False


def test_chronology_blocks_older_state_change(
    database,
    monkeypatch,
):
    from app.schemas.temporal_inference import (
        InferenceDisposition,
        PersistenceStatus,
        TemporalInferenceRequest,
    )

    from app.services.temporal_pipeline import (
        infer_validated_temporal_relationships,
    )

    from app.services.temporal_persistence import (
        persist_temporal_proposal,
    )

    monkeypatch.setattr(
        settings,
        "temporal_deterministic_min_confidence",
        0.80,
    )

    target, older, _, meeting, _, existing = (
        _chronology_fixture(database)
    )

    request = TemporalInferenceRequest(
        meeting_id=meeting.id,
        event_id=older.id,
        include_cross_meeting=True,
    )

    inference = infer_validated_temporal_relationships(
        database,
        request,
        enable_llm=False,
    )

    accepted = [
        proposal
        for proposal in inference.proposals
        if proposal.disposition
        == InferenceDisposition.ACCEPTED
    ]

    assert len(accepted) == 1

    result = persist_temporal_proposal(
        database,
        request,
        accepted[0],
    )

    assert result.status == PersistenceStatus.SKIPPED

    assert (
        "NEWER_STATE_TRANSITION_EXISTS"
        in result.reasons
    )

    assert target.temporal_state == EventTemporalState.REOPENED

    relationships = database.scalars(
        select(EventRelationship)
    ).all()

    assert len(relationships) == 1
    assert relationships[0].id == existing.id


def test_orchestrator_preserves_newer_state(
    database,
    monkeypatch,
):
    monkeypatch.setattr(
        settings,
        "temporal_deterministic_min_confidence",
        0.80,
    )

    target, _, _, meeting, run, existing = (
        _chronology_fixture(database)
    )

    result = process_meeting_temporal_intelligence(
        database,
        meeting.id,
        run.id,
        include_cross_meeting=True,
    )

    assert result.relationships_created == 0

    assert target.temporal_state == EventTemporalState.REOPENED

    relationships = database.scalars(
        select(EventRelationship)
    ).all()

    assert len(relationships) == 1
    assert relationships[0].id == existing.id


def test_chronology_allows_later_source(database):

    from app.services.temporal_persistence import (
        _has_newer_state_transition,
    )

    target, _, _, _, _, _ = (
        _chronology_fixture(database)
    )

    later_meeting = _meeting(
        database,
        title="Later meeting",
        started_at=BASE_TIME + timedelta(days=3),
    )

    later_source = _event(
        database,
        later_meeting,
        "Deployment cancelled.",
        start=0,
    )

    assert _has_newer_state_transition(
        database,
        later_source,
        target,
    ) is False
