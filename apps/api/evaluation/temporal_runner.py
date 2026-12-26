from __future__ import annotations

import argparse
import json

from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import perf_counter

from sqlalchemy import create_engine, event as sa_event, select
from sqlalchemy.orm import sessionmaker

from app.db.base import Base

from app.models.entities import (
    Event,
    EventRelationship,
    EventTemporalState,
    EventType,
    EvidenceType,
    Meeting,
    MeetingStatus,
    Organization,
    SourceType,
    Transcript,
    TranscriptSegment,
)

from app.schemas.temporal_inference import (
    InferenceDisposition,
    TemporalInferenceRequest,
)

from app.services.evidence_service import create_evidence

from app.services.temporal_candidates import (
    retrieve_temporal_candidates,
)

from app.services.temporal_pipeline import (
    infer_validated_temporal_relationships,
)

from app.settings import settings

from evaluation.temporal_metrics import (
    calculate_metrics,
    grouped_metrics,
)


ROOT = Path(__file__).resolve().parent

BASE_TIME = datetime(
    2026, 12, 20, 10, 0,
    tzinfo=timezone.utc,
)


def create_meeting(
    db,
    title,
    started_at,
    organization_id=None,
):
    meeting = Meeting(
        title=title,
        started_at=started_at,
        organization_id=organization_id,
        source_type=SourceType.AUDIO,
        status=MeetingStatus.UPLOADED,
    )

    db.add(meeting)
    db.flush()

    return meeting


def create_event(
    db,
    meeting,
    text,
    subject,
    start,
    state="ACTIVE",
    event_type="COMMITMENT",
    language=None,
):
    event = Event(
        meeting_id=meeting.id,
        event_type=EventType(event_type),
        temporal_state=EventTemporalState(state),
        title=text,
        subject=subject,
        original_text=text,
        language=language,
        start_time=start,
        end_time=start + 5,
        confidence_score=0.95,
    )

    db.add(event)
    db.flush()

    return event


def attach_evidence(db, event):
    transcript = db.scalars(
        select(Transcript).where(
            Transcript.meeting_id == event.meeting_id
        )
    ).first()

    if transcript is None:
        transcript = Transcript(
            meeting_id=event.meeting_id,
            status="TRANSCRIBED",
            text=event.original_text,
        )

        db.add(transcript)
        db.flush()

    segments = db.scalars(
        select(TranscriptSegment).where(
            TranscriptSegment.transcript_id
            == transcript.id
        )
    ).all()

    index = max(
        (segment.segment_index for segment in segments),
        default=-1,
    ) + 1

    segment = TranscriptSegment(
        transcript_id=transcript.id,
        meeting_id=event.meeting_id,
        segment_index=index,
        sequence=index,
        start_time=event.start_time,
        end_time=event.end_time,
        text=event.original_text,
    )

    db.add(segment)
    db.flush()

    return create_evidence(
        db,
        meeting_id=event.meeting_id,
        event_id=event.id,
        evidence_type=EvidenceType.TRANSCRIPT,
        transcript_segment_id=segment.id,
        start_time=event.start_time,
        end_time=event.end_time,
        content=event.original_text,
        confidence=0.95,
    )


def evaluate_case(case, *, enable_llm=False):
    engine = create_engine("sqlite:///:memory:")

    @sa_event.listens_for(engine, "connect")
    def enable_foreign_keys(connection, record):
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    try:
        Base.metadata.create_all(engine)

        session_factory = sessionmaker(
            bind=engine,
            expire_on_commit=False,
            autoflush=False,
        )

        with session_factory() as db:

            target_org_id = None
            source_org_id = None

            if case.get("different_scope", False):
                target_org = Organization(name="Target Org")
                source_org = Organization(name="Source Org")

                db.add_all([target_org, source_org])
                db.flush()

                target_org_id = target_org.id
                source_org_id = source_org.id

            target_meeting = create_meeting(
                db,
                "Original meeting",
                BASE_TIME,
                target_org_id,
            )

            if case.get("cross_meeting", False):
                source_meeting = create_meeting(
                    db,
                    "Follow-up meeting",
                    BASE_TIME + timedelta(days=1),
                    source_org_id,
                )
            else:
                source_meeting = target_meeting

            target = create_event(
                db,
                target_meeting,
                case["target"],
                case.get("target_subject", case["subject"]),
                case.get("target_start", 0),
                state=case.get("target_state", "ACTIVE"),
                event_type=case.get(
                    "target_event_type",
                    "COMMITMENT",
                ),
                language=case["language"],
            )

            source = create_event(
                db,
                source_meeting,
                case["source"],
                case.get("source_subject", case["subject"]),
                case.get("source_start", 20),
                event_type=case.get(
                    "source_event_type",
                    "COMMITMENT",
                ),
                language=case["language"],
            )

            if case.get("target_evidence", True):
                attach_evidence(db, target)

            if case.get("source_evidence", True):
                attach_evidence(db, source)

            db.commit()

            original_target_state = target.temporal_state
            original_source_state = source.temporal_state

            request = TemporalInferenceRequest(
                meeting_id=source.meeting_id,
                event_id=source.id,
                max_candidates=case.get(
                    "max_candidates",
                    20,
                ),
                include_cross_meeting=case.get(
                    "include_cross_meeting",
                    True,
                ),
            )

            candidates = retrieve_temporal_candidates(
                db,
                request,
            )

            target_retrieved = any(
                candidate.event.event_id == target.id
                for candidate in candidates
            )

            started = perf_counter()

            result = infer_validated_temporal_relationships(
                db,
                request,
                enable_llm=enable_llm,
            )

            latency_ms = (
                perf_counter() - started
            ) * 1000

            if len(result.proposals) > 1:
                raise RuntimeError(
                    "Benchmark requires at most one proposal"
                )

            proposal = (
                result.proposals[0]
                if result.proposals
                else None
            )

            accepted = bool(
                proposal is not None
                and proposal.disposition
                == InferenceDisposition.ACCEPTED
            )

            requires_review = any(
                validation.requires_review
                for validation in result.validation_results
            )

            predicted_relationship = (
                proposal.relationship_type.value
                if proposal is not None
                else None
            )

            target_correct = bool(
                proposal is not None
                and proposal.target_event_id == target.id
            )

            db.expire_all()

            assert target.temporal_state == original_target_state
            assert source.temporal_state == original_source_state

            assert db.scalars(
                select(EventRelationship)
            ).all() == []

            return {
                "id": case["id"],
                "language": case["language"],
                "category": case["category"],
                "expected_relationship": (
                    case["expected_relationship"]
                ),
                "predicted_relationship": (
                    predicted_relationship
                ),
                "target_correct": target_correct,
                "target_retrieved": target_retrieved,
                "candidate_count": result.candidate_count,
                "accepted": accepted,
                "requires_review": requires_review,
                "method": (
                    proposal.method.value
                    if proposal is not None
                    else None
                ),
                "disposition": (
                    proposal.disposition.value
                    if proposal is not None
                    else None
                ),
                "confidence": (
                    proposal.confidence
                    if proposal is not None
                    else None
                ),
                "abstention_reasons": (
                    result.abstention_reasons
                ),
                "latency_ms": latency_ms,
            }

    finally:
        engine.dispose()


def run_evaluation(dataset_path, *, enable_llm=False):

    dataset = json.loads(
        dataset_path.read_text(encoding="utf-8-sig")
    )

    cases = dataset["cases"]

    if not cases:
        raise ValueError("Evaluation dataset is empty")

    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Duplicate evaluation case IDs")

    results = []

    for index, case in enumerate(cases, start=1):
        result = evaluate_case(
            case,
            enable_llm=enable_llm,
        )

        results.append(result)

        print(
            f"[{index}/{len(cases)}] "
            f"{case['id']} | "
            f"expected={result['expected_relationship']} | "
            f"predicted={result['predicted_relationship']} | "
            f"accepted={result['accepted']}"
        )

    return {
        "dataset_version": dataset["version"],
        "evaluated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "mode": (
            "hybrid" if enable_llm else "deterministic"
        ),
        "configuration": {
            "deterministic_min_confidence": (
                settings.temporal_deterministic_min_confidence
            ),
            "llm_min_confidence": (
                settings.temporal_inference_min_confidence
            ),
            "llm_state_change_requires_review": (
                settings.temporal_llm_state_change_requires_review
            ),
            "llm_model": (
                settings.temporal_inference_model
                if enable_llm
                else None
            ),
        },
        "overall": calculate_metrics(results),
        "by_language": grouped_metrics(
            results,
            "language",
        ),
        "by_category": grouped_metrics(
            results,
            "category",
        ),
        "by_relationship": grouped_metrics(
            results,
            "expected_relationship",
        ),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "datasets" / "temporal_v1.json",
    )

    parser.add_argument(
        "--mode",
        choices=["deterministic", "hybrid"],
        default="deterministic",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    report = run_evaluation(
        args.dataset,
        enable_llm=args.mode == "hybrid",
    )

    output = args.output or (
        ROOT / "reports" / f"temporal_{args.mode}_v1.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n=== EVALUATION SUMMARY ===")

    print(
        json.dumps(
            report["overall"],
            indent=2,
        )
    )

    print(f"\nReport saved: {output}")


if __name__ == "__main__":
    main()