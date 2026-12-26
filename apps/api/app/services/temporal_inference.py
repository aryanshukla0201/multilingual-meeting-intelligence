
from __future__ import annotations

import re
import unicodedata

from sqlalchemy import select
from sqlalchemy.orm import Session
from app.models.entities import Evidence

from app.models.entities import (
    Event,
    EventEvidence,
    EventRelationshipType,
    EventTemporalState,
    EventType,
)

from app.services.temporal_safety import (
    source_safety_reasons,
    relationship_safety_reasons,
)

from app.schemas.temporal_inference import (
    InferenceMethod,
    TemporalCandidate,
    TemporalEventSnapshot,
    TemporalInferenceRequest,
    TemporalInferenceResult,
    TemporalRelationshipProposal,
)

from app.services.temporal_candidates import (
    _snapshot,
    retrieve_temporal_candidates,
)

from app.models.entities import Meeting

from app.services.temporal_service import (
    TemporalRelationshipError,
)


ENGINE_VERSION = "temporal-v1.3"

MIN_RELEVANCE = 0.45


TRACKABLE_TYPES = {
    EventType.ACTION,
    EventType.COMMITMENT,
    EventType.DECISION,
    EventType.DEADLINE,
    EventType.PROPOSAL,
}


COMPLETABLE_TYPES = {
    EventType.ACTION,
    EventType.COMMITMENT,
}


OPEN_STATES = {
    EventTemporalState.ACTIVE,
    EventTemporalState.REOPENED,
}


CLOSED_STATES = {
    EventTemporalState.COMPLETED,
    EventTemporalState.CANCELLED,
}


RELATIONSHIP_PATTERNS = {
    EventRelationshipType.CANCELS: (
        r"\bcancel(?:led|ed)?\b",
        r"\bcall(?:ed)? off\b",
        r"\bno longer required\b",
        r"\bwithdrawn\b",
        r"रद्द",

        # Romanized Hindi
        r"\b(?:radd|rad)\s+ho\s+"
        r"(?:gaya|gayi|gaye)\b",

        r"\b(?:radd|rad)\s+kar\s+"
        r"(?:diya|di|diye)\b",
    ),

    EventRelationshipType.REOPENS: (
        r"\breopen(?:ed)?\b",
        r"\brestart(?:ed)?\b",
        r"\bresume(?:d)?\b",
        r"दोबारा शुरू",
        r"फिर से शुरू",

        # Romanized Hindi
        r"\b(?:dobara|dobaara|dubara|phir se)"
        r"\s+(?:shuru|shuroo|start)"
        r"\s+ho\s+(?:gaya|gayi|gaye)\b",

        r"\b(?:dobara|dobaara|dubara|phir se)"
        r"\s+(?:shuru|shuroo|start)"
        r"\s+kar\s+(?:diya|di|diye)\b",
    ),

    EventRelationshipType.COMPLETES: (
        r"\bcompleted\b",
        r"\bfinished\b",
        r"\bhas been done\b",
        r"\bis done\b",
        r"\bfully resolved\b",
        r"पूरा हो गया",
        r"पूरी हो गई",

        # Romanized Hindi
        r"\b(?:pura|poora|puri|poori|pure|poore)"
        r"\s+ho\s+(?:gaya|gayi|gaye)\b",

        r"\b(?:pura|poora|puri|poori)"
        r"\s+kar\s+(?:diya|di|diye)\b",

        r"\b(?:khatam|khatm)"
        r"\s+ho\s+(?:gaya|gayi|gaye)\b",
    ),

    EventRelationshipType.SUPERSEDES: (
        r"\breschedul(?:e|ed)\b",
        r"\bpostpon(?:e|ed)\b",
        r"\breplac(?:e|ed)\b",
        r"\binstead of\b",
        r"\bmoved from\b",
        r"\bchanged from\b",
        r"की जगह",
        r"स्थगित",

        # Explicit Romanized Hindi changes
        r"\b(?:ki jagah|ke bajay|ke bajaay)\b",

        r"\b(?:sthagit|multavi)"
        r"\s+(?:ho|kar)\s+"
        r"(?:gaya|gayi|diya|di)\b",
    ),
}


UNCERTAINTY_PATTERNS = (
    r"\bnot\b",
    r"\bnever\b",
    r"\bno\b(?! longer required\b)",
    r"\bmaybe\b",
    r"\bmight\b",
    r"\bcould\b",
    r"\bshould\b",
    r"\bif\b",
    r"\bwhether\b",
    r"\bconsider(?:ing)?\b",
    r"\bplanning to\b",
    r"\bwill\b",
    r"\bwould\b",
    r"\bmust\b",
    r"\bneed to\b",
    r"\bcan we\b",
    r"\bshall\b",
    r"\bplease\b",
    r"\bpossibly\b",
    r"\bproposed\b",
    r"\bdo not\b",
    r"\bdon't\b",
    r"\bcan't\b",
    r"\bwon't\b",
    r"नहीं",
    r"शायद",
    r"अगर",
    r"क्या",
    r"करना है",
    r"करेंगे",
)


UNCERTAIN_EVENT_TYPES = {
    EventType.QUESTION,
    EventType.PROPOSAL,
    EventType.OPINION,
    EventType.ASSUMPTION,
    EventType.OBJECTION,
    EventType.DISAGREEMENT,
}


def _normalize(value: str | None) -> str:
    return unicodedata.normalize(
        "NFKC",
        value or "",
    ).casefold().strip()


def _event_text(
    event: TemporalEventSnapshot,
) -> str:
    return _normalize(
        " ".join(
            value for value in (
                event.original_text,
                event.translated_text,
            )
            if value
        )
    )


def _has_uncertainty(text: str) -> bool:
    if "?" in text:
        return True

    return any(
        re.search(pattern, text)
        for pattern in UNCERTAINTY_PATTERNS
    )


def _same_subject(
    source: TemporalEventSnapshot,
    target: TemporalEventSnapshot,
) -> bool:
    first = _normalize(source.subject)
    second = _normalize(target.subject)

    return bool(first and first == second)


def _detect_relationship_signals(
    text: str,
) -> set[EventRelationshipType]:
    return {
        relationship_type
        for relationship_type, patterns
        in RELATIONSHIP_PATTERNS.items()
        if any(
            re.search(pattern, text)
            for pattern in patterns
        )
    }


def _valid_state_transition(
    relationship_type: EventRelationshipType,
    target: TemporalEventSnapshot,
) -> bool:
    if relationship_type == EventRelationshipType.REOPENS:
        return target.temporal_state in CLOSED_STATES

    if relationship_type in {
        EventRelationshipType.CANCELS,
        EventRelationshipType.COMPLETES,
        EventRelationshipType.SUPERSEDES,
    }:
        return target.temporal_state in OPEN_STATES

    return True


def _compatible_event_types(
    relationship_type: EventRelationshipType,
    source: TemporalEventSnapshot,
    target: TemporalEventSnapshot,
) -> bool:
    if source.event_type in UNCERTAIN_EVENT_TYPES:
        return False

    if relationship_type == EventRelationshipType.COMPLETES:
        return target.event_type in COMPLETABLE_TYPES

    if relationship_type in {
        EventRelationshipType.CANCELS,
        EventRelationshipType.REOPENS,
        EventRelationshipType.SUPERSEDES,
    }:
        return target.event_type in TRACKABLE_TYPES

    return True


def _historical_order_valid(
    source: TemporalEventSnapshot,
    target: TemporalEventSnapshot,
) -> bool:
    if source.event_id == target.event_id:
        return False

    if source.meeting_id == target.meeting_id:
        return (
            target.start_time < source.start_time
            and target.end_time <= source.start_time
        )

    if (
        source.observed_at is None
        or target.observed_at is None
    ):
        return False

    from datetime import timedelta

    target_end = (
        target.observed_at
        + timedelta(
            seconds=target.end_time - target.start_time
        )
    )

    return (
        target.observed_at < source.observed_at
        and target_end <= source.observed_at
    )


def _evidence_ids(
    db: Session,
    event_id: str,
) -> list[str]:
    statement = (
        select(Evidence.id)
        .join(
            EventEvidence,
            EventEvidence.evidence_id == Evidence.id,
        )
        .join(
            Event,
            Event.id == EventEvidence.event_id,
        )
        .where(
            Event.id == event_id,
            Evidence.meeting_id == Event.meeting_id,
        )
        .distinct()
        .order_by(Evidence.id)
    )

    return list(db.scalars(statement).all())


def _proposal_confidence(
    source: TemporalEventSnapshot,
    candidate: TemporalCandidate,
) -> float:
    source_confidence = (
        source.confidence
        if source.confidence is not None
        else 0.5
    )

    target_confidence = (
        candidate.event.confidence
        if candidate.event.confidence is not None
        else 0.5
    )

    score = (
        0.45
        + 0.25 * candidate.relevance_score
        + 0.15 * source_confidence
        + 0.15 * target_confidence
    )

    return round(min(score, 0.95), 4)


def infer_deterministic_relationship(
    source: TemporalEventSnapshot,
    candidate: TemporalCandidate,
) -> TemporalRelationshipProposal | None:
    target = candidate.event

    if not _historical_order_valid(source, target):
        return None

    if candidate.relevance_score < MIN_RELEVANCE:
        return None

    if not _same_subject(source, target):
        return None

    if source.event_type in UNCERTAIN_EVENT_TYPES:
        return None

    text = _event_text(source)

    if not text or _has_uncertainty(text):
        return None

    safety_reasons = relationship_safety_reasons(
        source_text=text,
        target_text=_event_text(target),
    )

    if safety_reasons:
        return None

    signals = _detect_relationship_signals(text)

    # Ambiguous or absent signals require abstention.
    if len(signals) != 1:
        return None

    relationship_type = next(iter(signals))

    if not _compatible_event_types(
        relationship_type,
        source,
        target,
    ):
        return None

    if not _valid_state_transition(
        relationship_type,
        target,
    ):
        return None

    confidence = _proposal_confidence(
        source,
        candidate,
    )

    rationale = (
        f"Explicit {relationship_type.value} signal "
        f"detected in source event text; "
        f"matching normalized subject, "
        f"historical ordering and compatible "
        f"target state. "
        f"Candidate relevance: "
        f"{candidate.relevance_score:.4f}."
    )

    return TemporalRelationshipProposal(
        source_event_id=source.event_id,
        target_event_id=target.event_id,
        relationship_type=relationship_type,
        confidence=confidence,
        rationale=rationale,
        method=InferenceMethod.DETERMINISTIC,
    )


def infer_temporal_relationships(
    db: Session,
    request: TemporalInferenceRequest,
) -> TemporalInferenceResult:
    candidates = retrieve_temporal_candidates(
        db,
        request,
    )

    source_event = db.get(Event, request.event_id)

    if source_event is None:
        raise TemporalRelationshipError(
            "EVENT_NOT_FOUND",
            "Source event not found",
            404,
        )

    source_meeting = db.get(
        Meeting,
        source_event.meeting_id,
    )

    if source_meeting is None:
        raise TemporalRelationshipError(
            "MEETING_NOT_FOUND",
            "Source meeting not found",
            404,
        )

    source = _snapshot(
        source_event,
        source_meeting,
    )

    result = TemporalInferenceResult(
        source_event_id=source.event_id,
        meeting_id=source.meeting_id,
        candidate_count=len(candidates),
        engine_version=ENGINE_VERSION,
    )

    if not candidates:
        result.abstention_reasons.append(
            "NO_HISTORICAL_CANDIDATES"
        )
        return result

    source_evidence = _evidence_ids(
        db,
        source.event_id,
    )

    if not source_evidence:
        result.abstention_reasons.append(
            "SOURCE_EVIDENCE_MISSING"
        )
        return result

    safety_reasons = source_safety_reasons(
        _event_text(source)
    )

    if safety_reasons:
        result.abstention_reasons.extend(
            safety_reasons
        )
        return result

    proposals = []

    for candidate in candidates:
        proposal = infer_deterministic_relationship(
            source,
            candidate,
        )

        if proposal is not None:
            proposals.append(proposal)

    if len(proposals) > 1:
        result.abstention_reasons.append(
            "AMBIGUOUS_HISTORICAL_TARGET"
        )
        return result

    if not proposals:
        result.abstention_reasons.append(
            "NO_UNAMBIGUOUS_DETERMINISTIC_RELATIONSHIP"
        )
        return result

    proposal = proposals[0]

    target_evidence = _evidence_ids(
        db,
        proposal.target_event_id,
    )

    if not target_evidence:
        result.abstention_reasons.append(
            "TARGET_EVIDENCE_MISSING:"
            + proposal.target_event_id
        )
        return result

    proposal.source_evidence_ids = source_evidence
    proposal.target_evidence_ids = target_evidence

    result.proposals = [proposal]

    return result