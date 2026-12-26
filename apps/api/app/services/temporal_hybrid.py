
from __future__ import annotations

from sqlalchemy.orm import Session

from app.models.entities import Event, Meeting

from app.settings import settings

from app.services.temporal_safety import (
    relationship_safety_reasons,
)

from app.services.temporal_inference import (
    _event_text,
)

from app.schemas.temporal_inference import (
    InferenceMethod,
    LLMTemporalInferenceOutput,
    TemporalInferenceRequest,
    TemporalInferenceResult,
    TemporalRelationshipProposal,
)

from app.services.temporal_candidates import (
    _snapshot,
    retrieve_temporal_candidates,
)

from app.services.temporal_inference import (
    _evidence_ids,
    _historical_order_valid,
    _compatible_event_types,
    _valid_state_transition,
    infer_temporal_relationships,
)

from app.services.temporal_llm import (
    TemporalInferenceProvider,
    TemporalInferenceProviderError,
    create_temporal_inference_provider,
)


ENGINE_VERSION = "temporal-hybrid-v1.1"


FALLBACK_ELIGIBLE_REASONS = {
    "NO_UNAMBIGUOUS_DETERMINISTIC_RELATIONSHIP",
    "AMBIGUOUS_HISTORICAL_TARGET",
}


def infer_hybrid_temporal_relationships(
    db: Session,
    request: TemporalInferenceRequest,
    provider: TemporalInferenceProvider | None = None,
    *,
    enable_llm: bool | None = None,
) -> TemporalInferenceResult:
    result = infer_temporal_relationships(
        db,
        request,
    )

    result.engine_version = ENGINE_VERSION

    # Deterministic proposals take precedence.
    if result.proposals:
        return result

    llm_enabled = (
        enable_llm
        if enable_llm is not None
        else settings.temporal_inference_enabled
    )

    if not llm_enabled:
        return result

    # Only semantic abstentions permit LLM fallback.
    if not result.abstention_reasons:
        return result

    if not all(
        reason in FALLBACK_ELIGIBLE_REASONS
        for reason in result.abstention_reasons
    ):
        return result

    source_event = db.get(
        Event,
        request.event_id,
    )

    if source_event is None:
        result.abstention_reasons.append(
            "LLM_SOURCE_EVENT_MISSING"
        )
        return result

    source_meeting = db.get(
        Meeting,
        source_event.meeting_id,
    )

    if source_meeting is None:
        result.abstention_reasons.append(
            "LLM_SOURCE_MEETING_MISSING"
        )
        return result

    source = _snapshot(
        source_event,
        source_meeting,
    )

    source_evidence = _evidence_ids(
        db,
        source.event_id,
    )

    if not source_evidence:
        result.abstention_reasons.append(
            "SOURCE_EVIDENCE_MISSING"
        )
        return result

    candidates = retrieve_temporal_candidates(
        db,
        request,
    )

    if not candidates:
        result.abstention_reasons.append(
            "NO_HISTORICAL_CANDIDATES"
        )
        return result

    evidence_by_candidate = {}

    for candidate in candidates:
        target = candidate.event

        if not _historical_order_valid(
            source,
            target,
        ):
            result.abstention_reasons.append(
                "LLM_INVALID_CANDIDATE_CHRONOLOGY"
            )
            return result

        evidence_ids = _evidence_ids(
            db,
            target.event_id,
        )

        if not evidence_ids:
            result.abstention_reasons.append(
                "TARGET_EVIDENCE_MISSING:"
                + target.event_id
            )
            return result

        evidence_by_candidate[
            target.event_id
        ] = evidence_ids

    try:
        active_provider = (
            provider
            if provider is not None
            else create_temporal_inference_provider()
        )

        output = active_provider.infer(
            source,
            candidates,
        )

        # Revalidate even custom provider responses.
        output = LLMTemporalInferenceOutput.model_validate(
            output.model_dump()
            if isinstance(
                output,
                LLMTemporalInferenceOutput,
            )
            else output
        )

    except (
        TemporalInferenceProviderError,
        ValueError,
        TypeError,
    ):
        result.abstention_reasons.append(
            "LLM_PROVIDER_FAILED"
        )
        return result

    if output.proposal is None:
        result.abstention_reasons.append(
            "LLM_ABSTAINED"
        )
        return result

    raw = output.proposal

    candidate_map = {
        candidate.event.event_id: candidate
        for candidate in candidates
    }

    selected = candidate_map.get(
        raw.target_event_id
    )

    if selected is None:
        result.abstention_reasons.append(
            "LLM_UNKNOWN_TARGET"
        )
        return result

    target = selected.event

    safety_reasons = relationship_safety_reasons(
        source_text=_event_text(source),
        target_text=_event_text(target),
    )

    if safety_reasons:
        result.abstention_reasons.extend(
            safety_reasons
        )
        return result

    if not _historical_order_valid(
        source,
        target,
    ):
        result.abstention_reasons.append(
            "LLM_INVALID_CHRONOLOGY"
        )
        return result

    if not _compatible_event_types(
        raw.relationship_type,
        source,
        target,
    ):
        result.abstention_reasons.append(
            "LLM_INCOMPATIBLE_EVENT_TYPES"
        )
        return result

    if not _valid_state_transition(
        raw.relationship_type,
        target,
    ):
        result.abstention_reasons.append(
            "LLM_INVALID_STATE_TRANSITION"
        )
        return result

    if (
        raw.confidence
        < settings.temporal_inference_min_confidence
    ):
        result.abstention_reasons.append(
            "LLM_CONFIDENCE_BELOW_THRESHOLD"
        )
        return result

    proposal = TemporalRelationshipProposal(
        source_event_id=source.event_id,
        target_event_id=target.event_id,
        relationship_type=raw.relationship_type,
        confidence=raw.confidence,
        rationale=raw.rationale,
        method=InferenceMethod.LLM_ASSISTED,
        source_evidence_ids=source_evidence,
        target_evidence_ids=evidence_by_candidate[
            target.event_id
        ],
    )

    result.proposals = [proposal]
    result.abstention_reasons = []

    return result
