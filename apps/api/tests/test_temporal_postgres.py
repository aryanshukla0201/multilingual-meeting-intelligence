
from __future__ import annotations

import os

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from sqlalchemy import create_engine, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker

from app.db.base import Base

from app.models.entities import (
    Event,
    EventRelationship,
    EventTemporalState,
    EventRelationshipType,
)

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

from app.settings import settings

from test_temporal_inference_integration import (
    _pair,
    _attach_evidence,
)


@pytest.fixture
def postgres_sessions(monkeypatch):
    url = os.getenv("TEMPORAL_TEST_DATABASE_URL")

    if not url:
        pytest.skip(
            "TEMPORAL_TEST_DATABASE_URL not configured"
        )

    parsed = make_url(url)

    if (
        parsed.get_backend_name() != "postgresql"
        or parsed.database != "meeting_intelligence_test"
    ):
        pytest.fail(
            "Refusing to modify a non-test database"
        )

    monkeypatch.setattr(
        settings,
        "temporal_deterministic_min_confidence",
        0.80,
    )

    engine = create_engine(
        url,
        pool_pre_ping=True,
        connect_args={
            "options": (
                "-c lock_timeout=10000 "
                "-c statement_timeout=30000"
            )
        },
    )

    try:
        with engine.begin() as connection:
            connection.execute(
                text(
                    "CREATE EXTENSION IF NOT EXISTS vector"
                )
            )

        Base.metadata.drop_all(engine)
        Base.metadata.create_all(engine)

        yield sessionmaker(
            bind=engine,
            expire_on_commit=False,
        )

    finally:
        Base.metadata.drop_all(engine)
        engine.dispose()


@pytest.fixture
def postgres_pair(postgres_sessions):
    with postgres_sessions() as db:

        target, source = _pair(db)

        _attach_evidence(db, target)
        _attach_evidence(db, source)

        request = TemporalInferenceRequest(
            meeting_id=source.meeting_id,
            event_id=source.id,
        )

        inference = infer_validated_temporal_relationships(
            db,
            request,
            enable_llm=False,
        )

        assert len(inference.proposals) == 1

        proposal = inference.proposals[0]

        assert (
            proposal.disposition
            == InferenceDisposition.ACCEPTED
        )

        target_id = target.id
        source_id = source.id

        db.commit()

        return (
            target_id,
            source_id,
            request,
            proposal,
        )


def test_postgres_persistence_commit(
    postgres_sessions,
    postgres_pair,
):
    target_id, source_id, request, proposal = postgres_pair

    with postgres_sessions() as db:
        result = persist_temporal_proposal(
            db,
            request,
            proposal,
        )

        assert result.status == PersistenceStatus.CREATED

        relationship_id = result.relationship_id

        db.commit()

    # Verify using an independent database session.
    with postgres_sessions() as db:
        relationship = db.get(
            EventRelationship,
            relationship_id,
        )

        target = db.get(Event, target_id)
        source = db.get(Event, source_id)

        assert relationship is not None

        assert (
            target.temporal_state
            == EventTemporalState.SUPERSEDED
        )

        assert (
            source.temporal_state
            == EventTemporalState.ACTIVE
        )


def test_postgres_outer_rollback(
    postgres_sessions,
    postgres_pair,
):
    target_id, _, request, proposal = postgres_pair

    with postgres_sessions() as db:
        result = persist_temporal_proposal(
            db,
            request,
            proposal,
        )

        assert result.status == PersistenceStatus.CREATED

        db.rollback()

    with postgres_sessions() as db:
        target = db.get(Event, target_id)

        assert (
            target.temporal_state
            == EventTemporalState.ACTIVE
        )

        assert db.scalars(
            select(EventRelationship)
        ).all() == []


def test_postgres_uncommitted_write_isolation(
    postgres_sessions,
    postgres_pair,
):
    target_id, _, request, proposal = postgres_pair

    with postgres_sessions() as writer:
        result = persist_temporal_proposal(
            writer,
            request,
            proposal,
        )

        assert result.status == PersistenceStatus.CREATED

        with postgres_sessions() as reader:

            target = reader.get(Event, target_id)

            assert (
                target.temporal_state
                == EventTemporalState.ACTIVE
            )

            assert reader.scalars(
                select(EventRelationship)
            ).all() == []

        writer.commit()

    with postgres_sessions() as reader:

        target = reader.get(Event, target_id)

        assert (
            target.temporal_state
            == EventTemporalState.SUPERSEDED
        )

        assert len(
            reader.scalars(
                select(EventRelationship)
            ).all()
        ) == 1


def test_postgres_concurrent_duplicate(
    postgres_sessions,
    postgres_pair,
):
    target_id, _, request, proposal = postgres_pair

    barrier = Barrier(2)

    def worker():
        with postgres_sessions() as db:

            local_request = request.model_copy(
                deep=True
            )

            local_proposal = proposal.model_copy(
                deep=True
            )

            barrier.wait(timeout=10)

            result = persist_temporal_proposal(
                db,
                local_request,
                local_proposal,
            )

            db.commit()

            return result

    with ThreadPoolExecutor(max_workers=2) as executor:

        first_future = executor.submit(worker)
        second_future = executor.submit(worker)

        first = first_future.result(timeout=45)
        second = second_future.result(timeout=45)

    assert {
        first.status,
        second.status,
    } == {
        PersistenceStatus.CREATED,
        PersistenceStatus.REUSED,
    }

    assert (
        first.relationship_id
        == second.relationship_id
    )

    with postgres_sessions() as db:

        relationships = db.scalars(
            select(EventRelationship)
        ).all()

        assert len(relationships) == 1

        target = db.get(Event, target_id)

        assert (
            target.temporal_state
            == EventTemporalState.SUPERSEDED
        )


def test_postgres_stale_state_rejected(
    postgres_sessions,
    postgres_pair,
):
    target_id, _, request, proposal = postgres_pair

    with postgres_sessions() as db:

        target = db.get(Event, target_id)

        target.temporal_state = (
            EventTemporalState.CANCELLED
        )

        db.commit()

    with postgres_sessions() as db:

        result = persist_temporal_proposal(
            db,
            request,
            proposal,
        )

        assert result.status == PersistenceStatus.SKIPPED

        assert (
            "INVALID_STATE_TRANSITION"
            in result.reasons
        )

        db.commit()

    with postgres_sessions() as db:

        target = db.get(Event, target_id)

        assert (
            target.temporal_state
            == EventTemporalState.CANCELLED
        )

        assert db.scalars(
            select(EventRelationship)
        ).all() == []


def test_postgres_atomic_failure(
    postgres_sessions,
    postgres_pair,
    monkeypatch,
):
    target_id, _, request, proposal = postgres_pair

    from app.services import temporal_persistence

    original = temporal_persistence.create_event_relationship

    def fail_after_write(*args, **kwargs):
        original(*args, **kwargs)

        raise RuntimeError(
            "Simulated PostgreSQL persistence failure"
        )

    monkeypatch.setattr(
        temporal_persistence,
        "create_event_relationship",
        fail_after_write,
    )

    with postgres_sessions() as db:

        with pytest.raises(
            RuntimeError,
            match="Simulated PostgreSQL",
        ):
            persist_temporal_proposal(
                db,
                request,
                proposal,
            )

        # The savepoint should have recovered the
        # outer transaction.
        assert db.scalar(text("SELECT 1")) == 1

        db.commit()

    with postgres_sessions() as db:

        target = db.get(Event, target_id)

        assert (
            target.temporal_state
            == EventTemporalState.ACTIVE
        )

        assert db.scalars(
            select(EventRelationship)
        ).all() == []
