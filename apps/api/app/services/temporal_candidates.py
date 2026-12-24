
from __future__ import annotations

import re
import unicodedata

from datetime import datetime, timedelta, timezone

from sqlalchemy import and_, or_, select
from sqlalchemy.orm import Session

from app.models.entities import Event, Meeting

from app.schemas.temporal_inference import (
    TemporalCandidate,
    TemporalEventSnapshot,
    TemporalInferenceRequest,
)

from app.services.temporal_service import (
    TemporalRelationshipError,
)


STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "be", "been", "to", "of", "for", "in", "on",
    "at", "and", "or", "it", "this", "that",
    "we", "will", "has", "have", "had", "with",
}


def _normalize_datetime(
    value: datetime | None,
) -> datetime | None:
    if value is None:
        return None

    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)

    return value.astimezone(timezone.utc)


def _observed_at(
    event: Event,
    meeting: Meeting,
) -> datetime | None:
    started_at = _normalize_datetime(meeting.started_at)

    if started_at is None:
        return None

    return started_at + timedelta(
        seconds=event.start_time
    )


def _snapshot(
    event: Event,
    meeting: Meeting,
) -> TemporalEventSnapshot:
    return TemporalEventSnapshot(
        event_id=event.id,
        meeting_id=event.meeting_id,
        event_type=event.event_type,
        temporal_state=event.temporal_state,
        title=event.title,
        subject=event.subject,
        predicate=event.predicate,
        value=event.value or event.object_value,
        original_text=event.original_text,
        translated_text=event.translated_text,
        language=event.language,
        start_time=event.start_time,
        end_time=event.end_time,
        observed_at=_observed_at(event, meeting),
        effective_at=event.effective_at,
        due_at=event.due_at,
        occurred_at=event.occurred_at,
        confidence=event.confidence_score,
    )


def _normalize_text(value: str | None) -> str:
    return unicodedata.normalize(
        "NFKC", value or ""
    ).casefold().strip()


def _tokens(value: str | None) -> set[str]:
    text = _normalize_text(value)

    words = re.findall(
        r"[\w\u0900-\u097F]+",
        text,
        flags=re.UNICODE,
    )

    return {
        word for word in words
        if len(word) > 1 and word not in STOP_WORDS
    }


def _similarity(
    first: set[str],
    second: set[str],
) -> float:
    if not first or not second:
        return 0.0

    return len(first & second) / len(first | second)


def _event_tokens(event: Event) -> set[str]:
    return _tokens(
        " ".join(
            value for value in (
                event.title,
                event.subject,
                event.predicate,
                event.original_text,
                event.translated_text,
            )
            if value
        )
    )


def _is_historical(
    source: Event,
    source_meeting: Meeting,
    target: Event,
    target_meeting: Meeting,
) -> bool:
    if source.meeting_id == target.meeting_id:
        return (
            target.start_time < source.start_time
            and target.end_time <= source.start_time
        )

    source_time = _observed_at(
        source, source_meeting
    )

    target_time = _observed_at(
        target, target_meeting
    )

    if source_time is None or target_time is None:
        return False

    target_end = target_time + timedelta(
        seconds=target.end_time - target.start_time
    )

    return (
        target_time < source_time
        and target_end <= source_time
    )


def _relevance(
    source: Event,
    target: Event,
) -> tuple[float, list[str]]:
    reasons: list[str] = []

    source_subject = _normalize_text(source.subject)
    target_subject = _normalize_text(target.subject)

    subject_score = _similarity(
        _tokens(source.subject),
        _tokens(target.subject),
    )

    if (
        source_subject
        and source_subject == target_subject
    ):
        subject_score = 1.0
        reasons.append("exact_subject_match")

    elif subject_score > 0:
        reasons.append("subject_token_overlap")

    title_score = _similarity(
        _tokens(source.title),
        _tokens(target.title),
    )

    if title_score > 0:
        reasons.append("title_token_overlap")

    text_score = _similarity(
        _event_tokens(source),
        _event_tokens(target),
    )

    if text_score > 0:
        reasons.append("event_text_overlap")

    if max(subject_score, title_score, text_score) == 0:
        return 0.0, []

    same_type = float(
        source.event_type == target.event_type
    )

    same_meeting = float(
        source.meeting_id == target.meeting_id
    )

    if same_type:
        reasons.append("same_event_type")

    if same_meeting:
        reasons.append("same_meeting")

    score = (
        0.45 * subject_score
        + 0.20 * title_score
        + 0.25 * text_score
        + 0.05 * same_type
        + 0.05 * same_meeting
    )

    return round(min(score, 1.0), 4), reasons


def retrieve_temporal_candidates(
    db: Session,
    request: TemporalInferenceRequest,
) -> list[TemporalCandidate]:
    source = db.get(Event, request.event_id)

    if (
        source is None
        or source.meeting_id != request.meeting_id
    ):
        raise TemporalRelationshipError(
            "EVENT_NOT_FOUND",
            "Source event not found in requested meeting",
            404,
        )

    source_meeting = db.get(
        Meeting, source.meeting_id
    )

    if source_meeting is None:
        raise TemporalRelationshipError(
            "MEETING_NOT_FOUND",
            "Source meeting not found",
            404,
        )

    same_meeting_filter = (
        Meeting.id == source.meeting_id
    )

    scope_conditions = [
        Meeting.organization_id
        == source_meeting.organization_id,

        Meeting.project_id
        == source_meeting.project_id,
    ]

    if (
        source_meeting.organization_id is None
        and source_meeting.project_id is None
    ):
        scope_conditions.append(
            Meeting.created_by
            == source_meeting.created_by
        )

    scope_filter = same_meeting_filter

    if (
        request.include_cross_meeting
        and source_meeting.started_at is not None
    ):
        scope_filter = or_(
            same_meeting_filter,
            and_(
                *scope_conditions,
                Meeting.started_at.is_not(None),
            ),
        )

    statement = (
        select(Event, Meeting)
        .join(
            Meeting,
            Meeting.id == Event.meeting_id,
        )
        .where(
            Event.id != source.id,
            scope_filter,
        )
    )

    candidates: list[TemporalCandidate] = []

    for target, target_meeting in db.execute(statement):
        if not _is_historical(
            source,
            source_meeting,
            target,
            target_meeting,
        ):
            continue

        score, reasons = _relevance(
            source, target
        )

        if score <= 0:
            continue

        candidates.append(
            TemporalCandidate(
                event=_snapshot(
                    target, target_meeting
                ),
                relevance_score=score,
                same_meeting=(
                    source.meeting_id
                    == target.meeting_id
                ),
                retrieval_reasons=reasons,
            )
        )

    candidates.sort(
        key=lambda candidate: (
            -candidate.relevance_score,
            candidate.event.event_id,
        )
    )

    return candidates[:request.max_candidates]
