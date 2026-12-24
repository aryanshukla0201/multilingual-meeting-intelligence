
from __future__ import annotations

import pytest

from app.models.entities import (
    EventRelationshipType,
    EventTemporalState,
    EventType,
)

from app.schemas.temporal_inference import (
    InferenceDisposition,
    InferenceMethod,
    TemporalCandidate,
    TemporalEventSnapshot,
)

from app.services.temporal_inference import (
    infer_deterministic_relationship,
)


def _snapshot(
    event_id: str,
    text: str,
    start: float,
    subject: str | None = "deployment",
    state: EventTemporalState = EventTemporalState.ACTIVE,
    event_type: EventType = EventType.COMMITMENT,
    confidence: float = 0.9,
) -> TemporalEventSnapshot:
    return TemporalEventSnapshot(
        event_id=event_id,
        meeting_id="meeting-1",
        event_type=event_type,
        temporal_state=state,
        title=text,
        subject=subject,
        original_text=text,
        start_time=start,
        end_time=start + 5,
        confidence=confidence,
    )


def _candidate(
    event: TemporalEventSnapshot,
    relevance: float = 0.85,
) -> TemporalCandidate:
    return TemporalCandidate(
        event=event,
        relevance_score=relevance,
        same_meeting=True,
        retrieval_reasons=[
            "exact_subject_match",
        ],
    )


@pytest.mark.parametrize(
    "text,state,expected",
    [
        (
            "Deployment rescheduled to Monday.",
            EventTemporalState.ACTIVE,
            EventRelationshipType.SUPERSEDES,
        ),
        (
            "Deployment cancelled.",
            EventTemporalState.ACTIVE,
            EventRelationshipType.CANCELS,
        ),
        (
            "Deployment completed.",
            EventTemporalState.ACTIVE,
            EventRelationshipType.COMPLETES,
        ),
        (
            "Deployment reopened.",
            EventTemporalState.CANCELLED,
            EventRelationshipType.REOPENS,
        ),
        (
            "Deployment restarted.",
            EventTemporalState.COMPLETED,
            EventRelationshipType.REOPENS,
        ),
        (
            "Deployment रद्द हो गया।",
            EventTemporalState.ACTIVE,
            EventRelationshipType.CANCELS,
        ),
        (
            "Deployment पूरा हो गया।",
            EventTemporalState.ACTIVE,
            EventRelationshipType.COMPLETES,
        ),
    ],
)
def test_explicit_relationship_signals(
    text,
    state,
    expected,
):
    target = _snapshot(
        "old",
        "Deploy application Friday.",
        start=0,
        state=state,
    )

    source = _snapshot(
        "new",
        text,
        start=20,
    )

    proposal = infer_deterministic_relationship(
        source,
        _candidate(target),
    )

    assert proposal is not None
    assert proposal.relationship_type == expected
    assert proposal.source_event_id == "new"
    assert proposal.target_event_id == "old"

    assert (
        proposal.method
        == InferenceMethod.DETERMINISTIC
    )

    assert (
        proposal.disposition
        == InferenceDisposition.PROPOSED
    )

    assert 0 <= proposal.confidence <= 0.95


@pytest.mark.parametrize(
    "text",
    [
        "Deployment not completed.",
        "Maybe deployment cancelled.",
        "Should deployment be cancelled?",
        "Deployment will be completed.",
        "If deployment is cancelled.",
        "Deployment might be postponed.",
        "Deployment completed and reopened.",
        "Discuss deployment requirements.",
        "Deployment scheduled for Monday.",
        "Deployment अभी पूरा नहीं हुआ।",
        "Please cancel deployment.",
        "Deployment must be completed.",
    ],
)
def test_ambiguous_or_uncertain_signals_abstain(text):
    target = _snapshot(
        "old",
        "Deploy Friday.",
        start=0,
    )

    source = _snapshot(
        "new",
        text,
        start=20,
    )

    assert infer_deterministic_relationship(
        source,
        _candidate(target),
    ) is None


def test_different_subject_abstains():
    target = _snapshot(
        "old",
        "Complete database migration.",
        start=0,
        subject="database migration",
    )

    source = _snapshot(
        "new",
        "Deployment completed.",
        start=20,
        subject="deployment",
    )

    assert infer_deterministic_relationship(
        source,
        _candidate(target),
    ) is None


def test_missing_subject_abstains():
    target = _snapshot(
        "old",
        "Deploy Friday.",
        start=0,
        subject=None,
    )

    source = _snapshot(
        "new",
        "Deployment completed.",
        start=20,
        subject=None,
    )

    assert infer_deterministic_relationship(
        source,
        _candidate(target),
    ) is None


def test_low_relevance_abstains():
    target = _snapshot(
        "old",
        "Deploy Friday.",
        start=0,
    )

    source = _snapshot(
        "new",
        "Deployment completed.",
        start=20,
    )

    assert infer_deterministic_relationship(
        source,
        _candidate(target, relevance=0.2),
    ) is None


@pytest.mark.parametrize(
    "text,state",
    [
        (
            "Deployment completed.",
            EventTemporalState.COMPLETED,
        ),
        (
            "Deployment cancelled.",
            EventTemporalState.CANCELLED,
        ),
        (
            "Deployment reopened.",
            EventTemporalState.ACTIVE,
        ),
        (
            "Deployment postponed.",
            EventTemporalState.SUPERSEDED,
        ),
    ],
)
def test_invalid_state_transitions_abstain(
    text,
    state,
):
    target = _snapshot(
        "old",
        "Deploy Friday.",
        start=0,
        state=state,
    )

    source = _snapshot(
        "new",
        text,
        start=20,
    )

    assert infer_deterministic_relationship(
        source,
        _candidate(target),
    ) is None


def test_future_target_abstains():
    target = _snapshot(
        "old",
        "Deploy Friday.",
        start=40,
    )

    source = _snapshot(
        "new",
        "Deployment completed.",
        start=20,
    )

    assert infer_deterministic_relationship(
        source,
        _candidate(target),
    ) is None


def test_overlapping_target_abstains():
    target = _snapshot(
        "old",
        "Deploy Friday.",
        start=18,
    )

    source = _snapshot(
        "new",
        "Deployment completed.",
        start=20,
    )

    assert infer_deterministic_relationship(
        source,
        _candidate(target),
    ) is None


def test_self_reference_abstains():
    source = _snapshot(
        "same",
        "Deployment completed.",
        start=20,
    )

    assert infer_deterministic_relationship(
        source,
        _candidate(source),
    ) is None


def test_incompatible_target_type_abstains():
    target = _snapshot(
        "old",
        "Deployment is expensive.",
        start=0,
        event_type=EventType.OPINION,
    )

    source = _snapshot(
        "new",
        "Deployment completed.",
        start=20,
    )

    assert infer_deterministic_relationship(
        source,
        _candidate(target),
    ) is None


def test_question_event_abstains():
    target = _snapshot(
        "old",
        "Deploy Friday.",
        start=0,
    )

    source = _snapshot(
        "new",
        "Deployment completed.",
        start=20,
        event_type=EventType.QUESTION,
    )

    assert infer_deterministic_relationship(
        source,
        _candidate(target),
    ) is None


def test_cross_meeting_unknown_chronology_abstains():
    target = _snapshot(
        "old",
        "Deploy Friday.",
        start=0,
    ).model_copy(
        update={"meeting_id": "meeting-0"}
    )

    source = _snapshot(
        "new",
        "Deployment completed.",
        start=20,
    )

    assert infer_deterministic_relationship(
        source,
        _candidate(target),
    ) is None

