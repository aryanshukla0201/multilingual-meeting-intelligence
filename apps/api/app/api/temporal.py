
from __future__ import annotations

import logging

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.session import get_db

from fastapi import Query

from app.models.entities import (
    EventRelationshipType,
    EventTemporalState,
)

from app.api.events import _relationship_data

from app.services.temporal_queries import (
    get_meeting_relationships,
    get_meeting_temporal_timeline,
    get_meeting_temporal_summary,
)

from app.models.entities import (
    Event,
    EventExtractionRun,
    EventExtractionStatus,
    Meeting,
)

from app.schemas.temporal_inference import (
    TemporalInferenceAPIRequest,
    TemporalInferenceRequest,
    TemporalProcessingAPIRequest,
)

from app.services.temporal_pipeline import (
    infer_validated_temporal_relationships,
)

from app.services.temporal_orchestrator import (
    TemporalOrchestrationError,
    process_meeting_temporal_intelligence,
)

from app.settings import settings


logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/api/meetings/{meeting_id}/temporal",
    tags=["temporal"],
)


def _success(
    data: object,
    status_code: int = 200,
) -> JSONResponse:

    return JSONResponse(
        status_code=status_code,
        content={
            "success": True,
            "data": data,
            "error": None,
            "meta": {},
        },
    )


def _error(
    code: str,
    message: str,
    status_code: int,
) -> JSONResponse:

    return JSONResponse(
        status_code=status_code,
        content={
            "success": False,
            "data": None,
            "error": {
                "code": code,
                "message": message,
            },
            "meta": {},
        },
    )


def _latest_completed_run(
    db: Session,
    meeting_id: str,
) -> EventExtractionRun | None:

    return db.scalar(
        select(EventExtractionRun)
        .where(
            EventExtractionRun.meeting_id == meeting_id,
            EventExtractionRun.status
            == EventExtractionStatus.COMPLETED,
        )
        .order_by(
            EventExtractionRun.completed_at.desc().nulls_last(),
            EventExtractionRun.created_at.desc(),
            EventExtractionRun.id.desc(),
        )
        .limit(1)
    )


@router.post(
    "/infer",
    summary="Preview validated temporal inference",
)
def preview_temporal_inference(
    meeting_id: str,
    payload: TemporalInferenceAPIRequest,
    db: Session = Depends(get_db),
) -> JSONResponse:

    if db.get(Meeting, meeting_id) is None:
        return _error(
            "MEETING_NOT_FOUND",
            "Meeting not found",
            404,
        )

    event = db.get(Event, payload.event_id)

    if event is None or event.meeting_id != meeting_id:
        return _error(
            "EVENT_NOT_FOUND",
            "Event not found",
            404,
        )

    run = (
        db.get(EventExtractionRun, event.extraction_run_id)
        if event.extraction_run_id
        else None
    )

    if (
        run is None
        or run.meeting_id != meeting_id
        or run.status != EventExtractionStatus.COMPLETED
    ):
        return _error(
            "EVENT_EXTRACTION_REQUIRED",
            "Event extraction must be completed",
            409,
        )

    if (
        payload.enable_llm
        and not settings.temporal_inference_enabled
    ):
        return _error(
            "TEMPORAL_LLM_DISABLED",
            "LLM-assisted temporal inference is disabled",
            409,
        )

    request = TemporalInferenceRequest(
        meeting_id=meeting_id,
        event_id=payload.event_id,
        max_candidates=payload.max_candidates,
        include_cross_meeting=payload.include_cross_meeting,
    )

    try:
        result = infer_validated_temporal_relationships(
            db,
            request,
            enable_llm=payload.enable_llm,
        )

        return _success(
            result.model_dump(mode="json")
        )

    except Exception:
        db.rollback()

        logger.exception(
            "Temporal inference failed meeting_id=%s event_id=%s",
            meeting_id,
            payload.event_id,
        )

        return _error(
            "TEMPORAL_INFERENCE_FAILED",
            "Temporal inference failed",
            500,
        )


@router.post(
    "/process",
    summary="Process deterministic temporal intelligence",
)
def process_temporal_intelligence(
    meeting_id: str,
    payload: TemporalProcessingAPIRequest,
    db: Session = Depends(get_db),
) -> JSONResponse:

    if db.get(Meeting, meeting_id) is None:
        return _error(
            "MEETING_NOT_FOUND",
            "Meeting not found",
            404,
        )

    if payload.extraction_run_id is not None:

        run = db.get(
            EventExtractionRun,
            payload.extraction_run_id,
        )

        if run is None or run.meeting_id != meeting_id:
            return _error(
                "EXTRACTION_RUN_NOT_FOUND",
                "Extraction run not found",
                404,
            )

    else:
        run = _latest_completed_run(
            db,
            meeting_id,
        )

    if (
        run is None
        or run.status != EventExtractionStatus.COMPLETED
    ):
        return _error(
            "EVENT_EXTRACTION_REQUIRED",
            "Event extraction must be completed",
            409,
        )

    try:
        result = process_meeting_temporal_intelligence(
            db,
            meeting_id,
            run.id,
            include_cross_meeting=payload.include_cross_meeting,
            max_candidates=payload.max_candidates,
        )

        data = result.model_dump(mode="json")

        db.commit()

        return _success(data)

    except TemporalOrchestrationError as exc:
        db.rollback()

        return _error(
            "TEMPORAL_PROCESSING_REJECTED",
            str(exc),
            409,
        )

    except Exception:
        db.rollback()

        logger.exception(
            "Temporal processing failed meeting_id=%s",
            meeting_id,
        )

        return _error(
            "TEMPORAL_PROCESSING_FAILED",
            "Temporal processing failed",
            500,
        )


@router.get(
    "/relationships",
    summary="Get meeting temporal relationships",
)
def read_meeting_temporal_relationships(
    meeting_id: str,
    include_cross_meeting: bool = Query(True),
    relationship_type: EventRelationshipType | None = Query(None),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
) -> JSONResponse:

    if db.get(Meeting, meeting_id) is None:
        return _error(
            "MEETING_NOT_FOUND",
            "Meeting not found",
            404,
        )

    run = _latest_completed_run(db, meeting_id)

    relationships = (
        get_meeting_relationships(
            db,
            meeting_id,
            extraction_run_id=run.id,
            include_cross_meeting=include_cross_meeting,
            relationship_type=relationship_type,
        )
        if run is not None
        else []
    )

    return _success({
        "meeting_id": meeting_id,
        "extraction_run_id": run.id if run else None,
        "total": len(relationships),
        "limit": limit,
        "offset": offset,
        "relationships": [
            _relationship_data(db, relationship)
            for relationship
            in relationships[offset:offset + limit]
        ],
    })


@router.get(
    "/timeline",
    summary="Get chronological meeting events",
)
def read_temporal_timeline(
    meeting_id: str,
    temporal_state: EventTemporalState | None = Query(None),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
) -> JSONResponse:

    meeting = db.get(Meeting, meeting_id)

    if meeting is None:
        return _error(
            "MEETING_NOT_FOUND",
            "Meeting not found",
            404,
        )

    run = _latest_completed_run(db, meeting_id)

    result = get_meeting_temporal_timeline(
        db,
        meeting,
        run.id if run else None,
        limit=limit,
        offset=offset,
        temporal_state=temporal_state,
    )

    return _success(
        result.model_dump(mode="json")
    )


@router.get(
    "/summary",
    summary="Get meeting temporal state statistics",
)
def read_temporal_summary(
    meeting_id: str,
    db: Session = Depends(get_db),
) -> JSONResponse:

    meeting = db.get(Meeting, meeting_id)

    if meeting is None:
        return _error(
            "MEETING_NOT_FOUND",
            "Meeting not found",
            404,
        )

    run = _latest_completed_run(db, meeting_id)

    result = get_meeting_temporal_summary(
        db,
        meeting,
        run.id if run else None,
    )

    return _success(
        result.model_dump(mode="json")
    )
