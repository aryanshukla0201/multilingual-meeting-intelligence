
from __future__ import annotations

import pytest

from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.db.session import get_db
from app.main import app

from app.models.entities import (
    EventRelationship,
    EventTemporalState,
    EventExtractionStatus,
)

from app.settings import settings

from test_temporal_inference_integration import (
    database,
    _meeting,
    _event,
    _attach_evidence,
)

from test_temporal_orchestrator import (
    _completed_run,
)


@pytest.fixture
def temporal_pair(database, monkeypatch):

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

    return meeting, target, source, run


@pytest.fixture
def client(database):

    app.dependency_overrides[get_db] = lambda: database

    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()


def _endpoint(meeting_id, action):

    return (
        f"/api/meetings/{meeting_id}"
        f"/temporal/{action}"
    )


def _relationship_count(database):

    return database.scalar(
        select(func.count(EventRelationship.id))
    )


def test_temporal_preview_read_only(
    client,
    database,
    temporal_pair,
):
    meeting, target, source, _ = temporal_pair

    response = client.post(
        _endpoint(meeting.id, "infer"),
        json={"event_id": source.id},
    )

    assert response.status_code == 200

    result = response.json()["data"]

    assert len(result["proposals"]) == 1

    proposal = result["proposals"][0]

    assert proposal["disposition"] == "ACCEPTED"
    assert proposal["relationship_type"] == "SUPERSEDES"
    assert proposal["target_event_id"] == target.id

    assert _relationship_count(database) == 0

    assert target.temporal_state == EventTemporalState.ACTIVE


def test_temporal_process_persists(
    client,
    database,
    temporal_pair,
):
    meeting, target, _, run = temporal_pair

    response = client.post(
        _endpoint(meeting.id, "process"),
        json={"extraction_run_id": run.id},
    )

    assert response.status_code == 200

    result = response.json()["data"]

    assert result["events_processed"] == 2
    assert result["relationships_created"] == 1

    database.refresh(target)

    assert target.temporal_state == EventTemporalState.SUPERSEDED

    assert _relationship_count(database) == 1


def test_temporal_process_idempotent(
    client,
    database,
    temporal_pair,
):
    meeting, _, _, _ = temporal_pair

    endpoint = _endpoint(meeting.id, "process")

    first = client.post(endpoint, json={})
    second = client.post(endpoint, json={})

    assert first.status_code == 200
    assert second.status_code == 200

    assert first.json()["data"]["relationships_created"] == 1
    assert second.json()["data"]["relationships_created"] == 0
    assert second.json()["data"]["relationships_reused"] == 1

    assert _relationship_count(database) == 1


@pytest.mark.parametrize(
    "action,payload",
    [
        ("infer", {"event_id": "missing"}),
        ("process", {}),
    ],
)
def test_temporal_missing_meeting(
    client,
    action,
    payload,
):
    response = client.post(
        _endpoint("missing-meeting", action),
        json=payload,
    )

    assert response.status_code == 404

    assert (
        response.json()["error"]["code"]
        == "MEETING_NOT_FOUND"
    )


def test_temporal_missing_event(
    client,
    temporal_pair,
):
    meeting, _, _, _ = temporal_pair

    response = client.post(
        _endpoint(meeting.id, "infer"),
        json={"event_id": "missing-event"},
    )

    assert response.status_code == 404

    assert (
        response.json()["error"]["code"]
        == "EVENT_NOT_FOUND"
    )


def test_temporal_event_meeting_mismatch(
    client,
    database,
    temporal_pair,
):
    _, _, source, _ = temporal_pair

    another = _meeting(database)
    database.commit()

    response = client.post(
        _endpoint(another.id, "infer"),
        json={"event_id": source.id},
    )

    assert response.status_code == 404


def test_temporal_run_meeting_mismatch(
    client,
    database,
    temporal_pair,
):
    _, _, _, run = temporal_pair

    another = _meeting(database)
    database.commit()

    response = client.post(
        _endpoint(another.id, "process"),
        json={"extraction_run_id": run.id},
    )

    assert response.status_code == 404

    assert (
        response.json()["error"]["code"]
        == "EXTRACTION_RUN_NOT_FOUND"
    )


def test_temporal_incomplete_run(
    client,
    database,
    temporal_pair,
):
    meeting, _, source, run = temporal_pair

    run.status = EventExtractionStatus.PROCESSING
    database.commit()

    preview = client.post(
        _endpoint(meeting.id, "infer"),
        json={"event_id": source.id},
    )

    process = client.post(
        _endpoint(meeting.id, "process"),
        json={"extraction_run_id": run.id},
    )

    assert preview.status_code == 409
    assert process.status_code == 409


def test_temporal_llm_disabled(
    client,
    temporal_pair,
    monkeypatch,
):
    meeting, _, source, _ = temporal_pair

    monkeypatch.setattr(
        settings,
        "temporal_inference_enabled",
        False,
    )

    response = client.post(
        _endpoint(meeting.id, "infer"),
        json={
            "event_id": source.id,
            "enable_llm": True,
        },
    )

    assert response.status_code == 409

    assert (
        response.json()["error"]["code"]
        == "TEMPORAL_LLM_DISABLED"
    )


@pytest.mark.parametrize("limit", [0, 101])
def test_temporal_invalid_candidate_limit(
    client,
    temporal_pair,
    limit,
):
    meeting, _, source, _ = temporal_pair

    preview = client.post(
        _endpoint(meeting.id, "infer"),
        json={
            "event_id": source.id,
            "max_candidates": limit,
        },
    )

    process = client.post(
        _endpoint(meeting.id, "process"),
        json={"max_candidates": limit},
    )

    assert preview.status_code == 422
    assert process.status_code == 422


def test_temporal_rejects_client_proposal(
    client,
    temporal_pair,
):
    meeting, target, source, _ = temporal_pair

    response = client.post(
        _endpoint(meeting.id, "process"),
        json={
            "source_event_id": source.id,
            "target_event_id": target.id,
            "relationship_type": "CANCELS",
            "confidence": 1.0,
        },
    )

    assert response.status_code == 422


def test_temporal_process_failure(
    client,
    database,
    temporal_pair,
    monkeypatch,
):
    import app.api.temporal as temporal_api

    meeting, target, _, _ = temporal_pair

    def fail(*args, **kwargs):

        target.temporal_state = EventTemporalState.CANCELLED

        database.flush()

        raise RuntimeError("Simulated processing failure")

    monkeypatch.setattr(
        temporal_api,
        "process_meeting_temporal_intelligence",
        fail,
    )

    response = client.post(
        _endpoint(meeting.id, "process"),
        json={},
    )

    assert response.status_code == 500

    assert (
        response.json()["error"]["code"]
        == "TEMPORAL_PROCESSING_FAILED"
    )

    database.refresh(target)

    assert target.temporal_state == EventTemporalState.ACTIVE

    assert _relationship_count(database) == 0


@pytest.fixture
def processed_pair(client, temporal_pair):

    meeting, target, source, run = temporal_pair

    response = client.post(
        _endpoint(meeting.id, "process"),
        json={"extraction_run_id": run.id},
    )

    assert response.status_code == 200
    assert response.json()["data"]["relationships_created"] == 1

    return temporal_pair


def test_temporal_read_relationships(
    client,
    processed_pair,
):
    meeting, target, source, run = processed_pair

    response = client.get(
        _endpoint(meeting.id, "relationships")
    )

    assert response.status_code == 200

    data = response.json()["data"]

    assert data["total"] == 1
    assert data["extraction_run_id"] == run.id

    relationship = data["relationships"][0]

    assert relationship["source_event_id"] == source.id
    assert relationship["target_event_id"] == target.id
    assert relationship["relationship_type"] == "SUPERSEDES"


def test_temporal_relationship_type_filter(
    client,
    processed_pair,
):
    meeting, _, _, _ = processed_pair

    endpoint = _endpoint(
        meeting.id,
        "relationships",
    )

    matching = client.get(
        endpoint,
        params={"relationship_type": "SUPERSEDES"},
    )

    unmatched = client.get(
        endpoint,
        params={"relationship_type": "CANCELS"},
    )

    assert matching.status_code == 200
    assert matching.json()["data"]["total"] == 1

    assert unmatched.status_code == 200
    assert unmatched.json()["data"]["total"] == 0


def test_temporal_timeline_order(
    client,
    processed_pair,
):
    meeting, target, source, _ = processed_pair

    response = client.get(
        _endpoint(meeting.id, "timeline")
    )

    assert response.status_code == 200

    data = response.json()["data"]

    assert data["total"] == 2

    entries = data["entries"]

    assert entries[0]["event"]["event_id"] == target.id
    assert entries[1]["event"]["event_id"] == source.id

    assert (
        entries[0]["event"]["temporal_state"]
        == "SUPERSEDED"
    )

    assert entries[0]["incoming_relationship_count"] == 1
    assert entries[1]["outgoing_relationship_count"] == 1


def test_temporal_timeline_state_filter(
    client,
    processed_pair,
):
    meeting, target, _, _ = processed_pair

    response = client.get(
        _endpoint(meeting.id, "timeline"),
        params={"temporal_state": "SUPERSEDED"},
    )

    assert response.status_code == 200

    data = response.json()["data"]

    assert data["total"] == 1

    assert (
        data["entries"][0]["event"]["event_id"]
        == target.id
    )


def test_temporal_timeline_pagination(
    client,
    processed_pair,
):
    meeting, _, source, _ = processed_pair

    response = client.get(
        _endpoint(meeting.id, "timeline"),
        params={"limit": 1, "offset": 1},
    )

    assert response.status_code == 200

    data = response.json()["data"]

    assert data["total"] == 2
    assert len(data["entries"]) == 1

    assert (
        data["entries"][0]["event"]["event_id"]
        == source.id
    )


def test_temporal_summary(
    client,
    processed_pair,
):
    meeting, _, _, run = processed_pair

    response = client.get(
        _endpoint(meeting.id, "summary")
    )

    assert response.status_code == 200

    data = response.json()["data"]

    assert data["extraction_run_id"] == run.id

    assert data["total_events"] == 2
    assert data["active_events"] == 1
    assert data["superseded_events"] == 1

    assert data["cancelled_events"] == 0
    assert data["completed_events"] == 0
    assert data["reopened_events"] == 0

    assert data["total_relationships"] == 1
    assert data["same_meeting_relationships"] == 1
    assert data["cross_meeting_relationships"] == 0

    assert data["relationship_type_counts"]["SUPERSEDES"] == 1


@pytest.mark.parametrize(
    "action",
    ["relationships", "timeline", "summary"],
)
def test_temporal_read_missing_meeting(
    client,
    action,
):
    response = client.get(
        _endpoint("missing-meeting", action)
    )

    assert response.status_code == 404

    assert (
        response.json()["error"]["code"]
        == "MEETING_NOT_FOUND"
    )


def test_temporal_read_empty_meeting(
    client,
    database,
):
    meeting = _meeting(database)

    database.commit()

    relationships = client.get(
        _endpoint(meeting.id, "relationships")
    )

    timeline = client.get(
        _endpoint(meeting.id, "timeline")
    )

    summary = client.get(
        _endpoint(meeting.id, "summary")
    )

    assert relationships.status_code == 200
    assert timeline.status_code == 200
    assert summary.status_code == 200

    assert relationships.json()["data"]["total"] == 0
    assert timeline.json()["data"]["total"] == 0
    assert summary.json()["data"]["total_events"] == 0

    assert summary.json()["data"]["extraction_run_id"] is None


@pytest.mark.parametrize(
    "action",
    ["relationships", "timeline"],
)
def test_temporal_read_invalid_pagination(
    client,
    temporal_pair,
    action,
):
    meeting, _, _, _ = temporal_pair

    response = client.get(
        _endpoint(meeting.id, action),
        params={"limit": 0},
    )

    assert response.status_code == 422


def test_temporal_cross_meeting_relationships(
    client,
    database,
    monkeypatch,
):
    from datetime import timedelta

    from test_temporal_inference_integration import (
        BASE_TIME,
    )

    monkeypatch.setattr(
        settings,
        "temporal_deterministic_min_confidence",
        0.80,
    )

    first = _meeting(
        database,
        started_at=BASE_TIME,
    )

    second = _meeting(
        database,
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
    _completed_run(database, second, [source])

    database.commit()

    processed = client.post(
        _endpoint(second.id, "process"),
        json={"include_cross_meeting": True},
    )

    assert processed.status_code == 200
    assert processed.json()["data"]["relationships_created"] == 1

    for meeting in (first, second):

        endpoint = _endpoint(
            meeting.id,
            "relationships",
        )

        included = client.get(endpoint)

        excluded = client.get(
            endpoint,
            params={"include_cross_meeting": False},
        )

        assert included.status_code == 200
        assert included.json()["data"]["total"] == 1

        assert excluded.status_code == 200
        assert excluded.json()["data"]["total"] == 0

        relationship = included.json()["data"]["relationships"][0]

        assert relationship["source_meeting_id"] == second.id
        assert relationship["target_meeting_id"] == first.id

        summary = client.get(
            _endpoint(meeting.id, "summary")
        )

        assert summary.status_code == 200

        assert (
            summary.json()["data"]["cross_meeting_relationships"]
            == 1
        )

        assert (
            summary.json()["data"]["same_meeting_relationships"]
            == 0
        )


def test_temporal_read_endpoints_do_not_mutate(
    client,
    database,
    temporal_pair,
):
    meeting, target, _, _ = temporal_pair

    for action in (
        "relationships",
        "timeline",
        "summary",
    ):
        response = client.get(
            _endpoint(meeting.id, action)
        )

        assert response.status_code == 200

    database.refresh(target)

    assert target.temporal_state == EventTemporalState.ACTIVE

    assert _relationship_count(database) == 0


@pytest.fixture
def processed_pair(client, temporal_pair):

    meeting, target, source, run = temporal_pair

    response = client.post(
        _endpoint(meeting.id, "process"),
        json={"extraction_run_id": run.id},
    )

    assert response.status_code == 200
    assert response.json()["data"]["relationships_created"] == 1

    return temporal_pair


def test_temporal_read_relationships(
    client,
    processed_pair,
):
    meeting, target, source, run = processed_pair

    response = client.get(
        _endpoint(meeting.id, "relationships")
    )

    assert response.status_code == 200

    data = response.json()["data"]

    assert data["total"] == 1
    assert data["extraction_run_id"] == run.id

    relationship = data["relationships"][0]

    assert relationship["source_event_id"] == source.id
    assert relationship["target_event_id"] == target.id
    assert relationship["relationship_type"] == "SUPERSEDES"


def test_temporal_relationship_type_filter(
    client,
    processed_pair,
):
    meeting, _, _, _ = processed_pair

    endpoint = _endpoint(
        meeting.id,
        "relationships",
    )

    matching = client.get(
        endpoint,
        params={"relationship_type": "SUPERSEDES"},
    )

    unmatched = client.get(
        endpoint,
        params={"relationship_type": "CANCELS"},
    )

    assert matching.status_code == 200
    assert matching.json()["data"]["total"] == 1

    assert unmatched.status_code == 200
    assert unmatched.json()["data"]["total"] == 0


def test_temporal_timeline_order(
    client,
    processed_pair,
):
    meeting, target, source, _ = processed_pair

    response = client.get(
        _endpoint(meeting.id, "timeline")
    )

    assert response.status_code == 200

    data = response.json()["data"]

    assert data["total"] == 2

    entries = data["entries"]

    assert entries[0]["event"]["event_id"] == target.id
    assert entries[1]["event"]["event_id"] == source.id

    assert (
        entries[0]["event"]["temporal_state"]
        == "SUPERSEDED"
    )

    assert entries[0]["incoming_relationship_count"] == 1
    assert entries[1]["outgoing_relationship_count"] == 1


def test_temporal_timeline_state_filter(
    client,
    processed_pair,
):
    meeting, target, _, _ = processed_pair

    response = client.get(
        _endpoint(meeting.id, "timeline"),
        params={"temporal_state": "SUPERSEDED"},
    )

    assert response.status_code == 200

    data = response.json()["data"]

    assert data["total"] == 1

    assert (
        data["entries"][0]["event"]["event_id"]
        == target.id
    )


def test_temporal_timeline_pagination(
    client,
    processed_pair,
):
    meeting, _, source, _ = processed_pair

    response = client.get(
        _endpoint(meeting.id, "timeline"),
        params={"limit": 1, "offset": 1},
    )

    assert response.status_code == 200

    data = response.json()["data"]

    assert data["total"] == 2
    assert len(data["entries"]) == 1

    assert (
        data["entries"][0]["event"]["event_id"]
        == source.id
    )


def test_temporal_summary(
    client,
    processed_pair,
):
    meeting, _, _, run = processed_pair

    response = client.get(
        _endpoint(meeting.id, "summary")
    )

    assert response.status_code == 200

    data = response.json()["data"]

    assert data["extraction_run_id"] == run.id

    assert data["total_events"] == 2
    assert data["active_events"] == 1
    assert data["superseded_events"] == 1

    assert data["cancelled_events"] == 0
    assert data["completed_events"] == 0
    assert data["reopened_events"] == 0

    assert data["total_relationships"] == 1
    assert data["same_meeting_relationships"] == 1
    assert data["cross_meeting_relationships"] == 0

    assert data["relationship_type_counts"]["SUPERSEDES"] == 1


@pytest.mark.parametrize(
    "action",
    ["relationships", "timeline", "summary"],
)
def test_temporal_read_missing_meeting(
    client,
    action,
):
    response = client.get(
        _endpoint("missing-meeting", action)
    )

    assert response.status_code == 404

    assert (
        response.json()["error"]["code"]
        == "MEETING_NOT_FOUND"
    )


def test_temporal_read_empty_meeting(
    client,
    database,
):
    meeting = _meeting(database)

    database.commit()

    relationships = client.get(
        _endpoint(meeting.id, "relationships")
    )

    timeline = client.get(
        _endpoint(meeting.id, "timeline")
    )

    summary = client.get(
        _endpoint(meeting.id, "summary")
    )

    assert relationships.status_code == 200
    assert timeline.status_code == 200
    assert summary.status_code == 200

    assert relationships.json()["data"]["total"] == 0
    assert timeline.json()["data"]["total"] == 0
    assert summary.json()["data"]["total_events"] == 0

    assert summary.json()["data"]["extraction_run_id"] is None


@pytest.mark.parametrize(
    "action",
    ["relationships", "timeline"],
)
def test_temporal_read_invalid_pagination(
    client,
    temporal_pair,
    action,
):
    meeting, _, _, _ = temporal_pair

    response = client.get(
        _endpoint(meeting.id, action),
        params={"limit": 0},
    )

    assert response.status_code == 422


def test_temporal_cross_meeting_relationships(
    client,
    database,
    monkeypatch,
):
    from datetime import timedelta

    from test_temporal_inference_integration import (
        BASE_TIME,
    )

    monkeypatch.setattr(
        settings,
        "temporal_deterministic_min_confidence",
        0.80,
    )

    first = _meeting(
        database,
        started_at=BASE_TIME,
    )

    second = _meeting(
        database,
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
    _completed_run(database, second, [source])

    database.commit()

    processed = client.post(
        _endpoint(second.id, "process"),
        json={"include_cross_meeting": True},
    )

    assert processed.status_code == 200
    assert processed.json()["data"]["relationships_created"] == 1

    for meeting in (first, second):

        endpoint = _endpoint(
            meeting.id,
            "relationships",
        )

        included = client.get(endpoint)

        excluded = client.get(
            endpoint,
            params={"include_cross_meeting": False},
        )

        assert included.status_code == 200
        assert included.json()["data"]["total"] == 1

        assert excluded.status_code == 200
        assert excluded.json()["data"]["total"] == 0

        relationship = included.json()["data"]["relationships"][0]

        assert relationship["source_meeting_id"] == second.id
        assert relationship["target_meeting_id"] == first.id

        summary = client.get(
            _endpoint(meeting.id, "summary")
        )

        assert summary.status_code == 200

        assert (
            summary.json()["data"]["cross_meeting_relationships"]
            == 1
        )

        assert (
            summary.json()["data"]["same_meeting_relationships"]
            == 0
        )


def test_temporal_read_endpoints_do_not_mutate(
    client,
    database,
    temporal_pair,
):
    meeting, target, _, _ = temporal_pair

    for action in (
        "relationships",
        "timeline",
        "summary",
    ):
        response = client.get(
            _endpoint(meeting.id, action)
        )

        assert response.status_code == 200

    database.refresh(target)

    assert target.temporal_state == EventTemporalState.ACTIVE

    assert _relationship_count(database) == 0


@pytest.fixture
def processed_pair(client, temporal_pair):

    meeting, target, source, run = temporal_pair

    response = client.post(
        _endpoint(meeting.id, "process"),
        json={"extraction_run_id": run.id},
    )

    assert response.status_code == 200
    assert response.json()["data"]["relationships_created"] == 1

    return temporal_pair


def test_temporal_read_relationships(
    client,
    processed_pair,
):
    meeting, target, source, run = processed_pair

    response = client.get(
        _endpoint(meeting.id, "relationships")
    )

    assert response.status_code == 200

    data = response.json()["data"]

    assert data["total"] == 1
    assert data["extraction_run_id"] == run.id

    relationship = data["relationships"][0]

    assert relationship["source_event_id"] == source.id
    assert relationship["target_event_id"] == target.id
    assert relationship["relationship_type"] == "SUPERSEDES"


def test_temporal_relationship_type_filter(
    client,
    processed_pair,
):
    meeting, _, _, _ = processed_pair

    endpoint = _endpoint(
        meeting.id,
        "relationships",
    )

    matching = client.get(
        endpoint,
        params={"relationship_type": "SUPERSEDES"},
    )

    unmatched = client.get(
        endpoint,
        params={"relationship_type": "CANCELS"},
    )

    assert matching.status_code == 200
    assert matching.json()["data"]["total"] == 1

    assert unmatched.status_code == 200
    assert unmatched.json()["data"]["total"] == 0


def test_temporal_timeline_order(
    client,
    processed_pair,
):
    meeting, target, source, _ = processed_pair

    response = client.get(
        _endpoint(meeting.id, "timeline")
    )

    assert response.status_code == 200

    data = response.json()["data"]

    assert data["total"] == 2

    entries = data["entries"]

    assert entries[0]["event"]["event_id"] == target.id
    assert entries[1]["event"]["event_id"] == source.id

    assert (
        entries[0]["event"]["temporal_state"]
        == "SUPERSEDED"
    )

    assert entries[0]["incoming_relationship_count"] == 1
    assert entries[1]["outgoing_relationship_count"] == 1


def test_temporal_timeline_state_filter(
    client,
    processed_pair,
):
    meeting, target, _, _ = processed_pair

    response = client.get(
        _endpoint(meeting.id, "timeline"),
        params={"temporal_state": "SUPERSEDED"},
    )

    assert response.status_code == 200

    data = response.json()["data"]

    assert data["total"] == 1

    assert (
        data["entries"][0]["event"]["event_id"]
        == target.id
    )


def test_temporal_timeline_pagination(
    client,
    processed_pair,
):
    meeting, _, source, _ = processed_pair

    response = client.get(
        _endpoint(meeting.id, "timeline"),
        params={"limit": 1, "offset": 1},
    )

    assert response.status_code == 200

    data = response.json()["data"]

    assert data["total"] == 2
    assert len(data["entries"]) == 1

    assert (
        data["entries"][0]["event"]["event_id"]
        == source.id
    )


def test_temporal_summary(
    client,
    processed_pair,
):
    meeting, _, _, run = processed_pair

    response = client.get(
        _endpoint(meeting.id, "summary")
    )

    assert response.status_code == 200

    data = response.json()["data"]

    assert data["extraction_run_id"] == run.id

    assert data["total_events"] == 2
    assert data["active_events"] == 1
    assert data["superseded_events"] == 1

    assert data["cancelled_events"] == 0
    assert data["completed_events"] == 0
    assert data["reopened_events"] == 0

    assert data["total_relationships"] == 1
    assert data["same_meeting_relationships"] == 1
    assert data["cross_meeting_relationships"] == 0

    assert data["relationship_type_counts"]["SUPERSEDES"] == 1


@pytest.mark.parametrize(
    "action",
    ["relationships", "timeline", "summary"],
)
def test_temporal_read_missing_meeting(
    client,
    action,
):
    response = client.get(
        _endpoint("missing-meeting", action)
    )

    assert response.status_code == 404

    assert (
        response.json()["error"]["code"]
        == "MEETING_NOT_FOUND"
    )


def test_temporal_read_empty_meeting(
    client,
    database,
):
    meeting = _meeting(database)

    database.commit()

    relationships = client.get(
        _endpoint(meeting.id, "relationships")
    )

    timeline = client.get(
        _endpoint(meeting.id, "timeline")
    )

    summary = client.get(
        _endpoint(meeting.id, "summary")
    )

    assert relationships.status_code == 200
    assert timeline.status_code == 200
    assert summary.status_code == 200

    assert relationships.json()["data"]["total"] == 0
    assert timeline.json()["data"]["total"] == 0
    assert summary.json()["data"]["total_events"] == 0

    assert summary.json()["data"]["extraction_run_id"] is None


@pytest.mark.parametrize(
    "action",
    ["relationships", "timeline"],
)
def test_temporal_read_invalid_pagination(
    client,
    temporal_pair,
    action,
):
    meeting, _, _, _ = temporal_pair

    response = client.get(
        _endpoint(meeting.id, action),
        params={"limit": 0},
    )

    assert response.status_code == 422


def test_temporal_cross_meeting_relationships(
    client,
    database,
    monkeypatch,
):
    from datetime import timedelta

    from test_temporal_inference_integration import (
        BASE_TIME,
    )

    monkeypatch.setattr(
        settings,
        "temporal_deterministic_min_confidence",
        0.80,
    )

    first = _meeting(
        database,
        started_at=BASE_TIME,
    )

    second = _meeting(
        database,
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
    _completed_run(database, second, [source])

    database.commit()

    processed = client.post(
        _endpoint(second.id, "process"),
        json={"include_cross_meeting": True},
    )

    assert processed.status_code == 200
    assert processed.json()["data"]["relationships_created"] == 1

    for meeting in (first, second):

        endpoint = _endpoint(
            meeting.id,
            "relationships",
        )

        included = client.get(endpoint)

        excluded = client.get(
            endpoint,
            params={"include_cross_meeting": False},
        )

        assert included.status_code == 200
        assert included.json()["data"]["total"] == 1

        assert excluded.status_code == 200
        assert excluded.json()["data"]["total"] == 0

        relationship = included.json()["data"]["relationships"][0]

        assert relationship["source_meeting_id"] == second.id
        assert relationship["target_meeting_id"] == first.id

        summary = client.get(
            _endpoint(meeting.id, "summary")
        )

        assert summary.status_code == 200

        assert (
            summary.json()["data"]["cross_meeting_relationships"]
            == 1
        )

        assert (
            summary.json()["data"]["same_meeting_relationships"]
            == 0
        )


def test_temporal_read_endpoints_do_not_mutate(
    client,
    database,
    temporal_pair,
):
    meeting, target, _, _ = temporal_pair

    for action in (
        "relationships",
        "timeline",
        "summary",
    ):
        response = client.get(
            _endpoint(meeting.id, action)
        )

        assert response.status_code == 200

    database.refresh(target)

    assert target.temporal_state == EventTemporalState.ACTIVE

    assert _relationship_count(database) == 0
