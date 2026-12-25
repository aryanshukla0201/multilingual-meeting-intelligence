
from __future__ import annotations

import logging

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.entities import (
    Event,
    EventExtractionRun,
    EventExtractionStatus,
    EventRelationship,
    Meeting,
)

from app.schemas.temporal_inference import (
    InferenceDisposition,
    InferenceMethod,
    MeetingTemporalProcessingResult,
    PersistenceStatus,
    TemporalEventProcessingResult,
    TemporalInferenceRequest,
)

from app.services.temporal_pipeline import (
    infer_validated_temporal_relationships,
)

from app.services.temporal_persistence import (
    persist_temporal_proposal,
)

from app.settings import settings


logger = logging.getLogger(__name__)

ENGINE_VERSION = "temporal-orchestrator-v1"


class TemporalOrchestrationError(RuntimeError):
    pass


def process_meeting_temporal_intelligence(
    db: Session,
    meeting_id: str,
    extraction_run_id: str,
    *,
    include_cross_meeting: bool | None = None,
    max_candidates: int | None = None,
) -> MeetingTemporalProcessingResult:

    meeting = db.get(Meeting, meeting_id)

    if meeting is None:
        raise TemporalOrchestrationError(
            "Meeting not found"
        )

    run = db.get(
        EventExtractionRun,
        extraction_run_id,
    )

    if run is None:
        raise TemporalOrchestrationError(
            "Extraction run not found"
        )

    if run.meeting_id != meeting_id:
        raise TemporalOrchestrationError(
            "Extraction run belongs to another meeting"
        )

    if run.status != EventExtractionStatus.COMPLETED:
        raise TemporalOrchestrationError(
            "Event extraction must be completed"
        )

    cross_meeting = (
        settings.temporal_auto_include_cross_meeting
        if include_cross_meeting is None
        else include_cross_meeting
    )

    candidate_limit = (
        settings.temporal_auto_max_candidates
        if max_candidates is None
        else max_candidates
    )

    if not 1 <= candidate_limit <= 100:
        raise TemporalOrchestrationError(
            "Invalid temporal candidate limit"
        )

    result = MeetingTemporalProcessingResult(
        meeting_id=meeting_id,
        extraction_run_id=extraction_run_id,
        engine_version=ENGINE_VERSION,
    )

    events = db.scalars(
        select(Event)
        .where(
            Event.meeting_id == meeting_id,
            Event.extraction_run_id == extraction_run_id,
        )
        .order_by(
            Event.start_time,
            Event.end_time,
            Event.id,
        )
    ).all()

    # The caller owns the outer transaction.
    # Roll back this batch if any unexpected error occurs.
    with db.begin_nested():

        for event in events:

            event_result = TemporalEventProcessingResult(
                event_id=event.id,
            )

            result.events_processed += 1

            existing = db.scalars(
                select(EventRelationship).where(
                    EventRelationship.source_event_id == event.id
                )
            ).all()

            # Previously persisted inference is not replayed.
            inferred_relationships = [
                relationship
                for relationship in existing
                if (
                    relationship.metadata_json or {}
                ).get("origin") == "temporal-inference"
            ]

            if inferred_relationships:

                result.relationships_reused += len(
                    inferred_relationships
                )

                event_result.abstention_reasons.append(
                    "EVENT_ALREADY_PROCESSED"
                )

                result.event_results.append(
                    event_result
                )

                continue

            request = TemporalInferenceRequest(
                meeting_id=meeting_id,
                event_id=event.id,
                max_candidates=candidate_limit,
                include_cross_meeting=cross_meeting,
            )

            inference = infer_validated_temporal_relationships(
                db,
                request,
                enable_llm=False,
            )

            event_result.candidate_count = (
                inference.candidate_count
            )

            event_result.proposal_count = len(
                inference.proposals
            )

            event_result.abstention_reasons = list(
                inference.abstention_reasons
            )

            result.proposals_generated += len(
                inference.proposals
            )

            for proposal in inference.proposals:

                if (
                    proposal.disposition
                    != InferenceDisposition.ACCEPTED
                    or proposal.method
                    != InferenceMethod.DETERMINISTIC
                ):
                    result.relationships_skipped += 1
                    continue

                persistence = persist_temporal_proposal(
                    db,
                    request,
                    proposal,
                )

                event_result.persistence_results.append(
                    persistence
                )

                if persistence.status == PersistenceStatus.CREATED:
                    result.relationships_created += 1

                elif persistence.status == PersistenceStatus.REUSED:
                    result.relationships_reused += 1

                else:
                    result.relationships_skipped += 1

                    for reason in persistence.reasons:
                        if reason not in event_result.abstention_reasons:
                            event_result.abstention_reasons.append(
                                reason
                            )

            successful = any(
                persistence.status in {
                    PersistenceStatus.CREATED,
                    PersistenceStatus.REUSED,
                }
                for persistence
                in event_result.persistence_results
            )

            if not successful:
                result.events_abstained += 1

            result.event_results.append(
                event_result
            )

    logger.info(
        "temporal processing finished "
        "meeting_id=%s run_id=%s events=%s "
        "created=%s reused=%s skipped=%s",
        meeting_id,
        extraction_run_id,
        result.events_processed,
        result.relationships_created,
        result.relationships_reused,
        result.relationships_skipped,
    )

    return result
