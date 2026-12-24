
from __future__ import annotations

import json

import httpx
import pytest

from app.models.entities import (
    EventRelationshipType,
    EventTemporalState,
    EventType,
)

from app.schemas.temporal_inference import (
    TemporalCandidate,
    TemporalEventSnapshot,
)

from app.services.temporal_llm import (
    OpenAICompatibleTemporalInferenceProvider,
    TemporalInferenceProviderError,
    create_temporal_inference_provider,
)

from app.settings import settings


def _source():
    return TemporalEventSnapshot(
        event_id="source-event",
        meeting_id="meeting-1",
        event_type=EventType.DECISION,
        temporal_state=EventTemporalState.ACTIVE,
        title="Deployment moved",
        subject="deployment",
        original_text="Deployment अब Monday को होगा।",
        start_time=20,
        end_time=25,
        confidence=0.95,
    )


def _candidate():
    return TemporalCandidate(
        event=TemporalEventSnapshot(
            event_id="target-event",
            meeting_id="meeting-1",
            event_type=EventType.COMMITMENT,
            temporal_state=EventTemporalState.ACTIVE,
            title="Deploy Friday",
            subject="deployment",
            original_text="Deploy application Friday.",
            start_time=0,
            end_time=5,
            confidence=0.95,
        ),
        relevance_score=0.85,
        same_meeting=True,
        retrieval_reasons=[
            "exact_subject_match"
        ],
    )


def _provider(**options):
    return OpenAICompatibleTemporalInferenceProvider(
        model="test-model",
        base_url="http://localhost:11434/v1",
        api_key="",
        **options,
    )


def _valid_payload():
    return {
        "proposal": {
            "target_event_id": "target-event",
            "relationship_type": "SUPERSEDES",
            "confidence": 0.91,
            "rationale": (
                "The deployment date changed "
                "from Friday to Monday."
            ),
        },
        "abstention_reason": None,
    }


def _mock_response(
    monkeypatch,
    payload=None,
    raw_content=None,
    status_code=200,
):
    captured = {}

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)

        content = (
            raw_content
            if raw_content is not None
            else json.dumps(payload)
        )

        return httpx.Response(
            status_code,
            request=httpx.Request(
                "POST", url
            ),
            json={
                "choices": [
                    {
                        "message": {
                            "content": content
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(
        httpx,
        "post",
        fake_post,
    )

    return captured


def test_valid_llm_proposal(monkeypatch):
    _mock_response(
        monkeypatch,
        payload=_valid_payload(),
    )

    result = _provider().infer(
        _source(),
        [_candidate()],
    )

    assert result.proposal is not None

    assert (
        result.proposal.target_event_id
        == "target-event"
    )

    assert (
        result.proposal.relationship_type
        == EventRelationshipType.SUPERSEDES
    )

    assert result.proposal.confidence == 0.91
    assert result.abstention_reason is None


def test_llm_abstention(monkeypatch):
    _mock_response(
        monkeypatch,
        payload={
            "proposal": None,
            "abstention_reason": (
                "Insufficient evidence"
            ),
        },
    )

    result = _provider().infer(
        _source(),
        [_candidate()],
    )

    assert result.proposal is None

    assert (
        result.abstention_reason
        == "Insufficient evidence"
    )


def test_multilingual_payload_preserved(
    monkeypatch,
):
    captured = _mock_response(
        monkeypatch,
        payload=_valid_payload(),
    )

    _provider().infer(
        _source(),
        [_candidate()],
    )

    request_body = captured["json"]

    user_message = request_body[
        "messages"
    ][1]["content"]

    payload = json.loads(user_message)

    assert (
        payload["source_event"]["original_text"]
        == "Deployment अब Monday को होगा।"
    )

    assert (
        payload["historical_candidates"][0]
        ["event"]["event_id"]
        == "target-event"
    )


def test_structured_request_format(monkeypatch):
    captured = _mock_response(
        monkeypatch,
        payload=_valid_payload(),
    )

    _provider().infer(
        _source(),
        [_candidate()],
    )

    assert captured["url"] == (
        "http://localhost:11434/v1/chat/completions"
    )

    assert captured["json"]["model"] == "test-model"

    assert captured["json"]["response_format"] == {
        "type": "json_object"
    }


def test_unknown_candidate_rejected(monkeypatch):
    payload = _valid_payload()

    payload["proposal"]["target_event_id"] = (
        "hallucinated-event"
    )

    _mock_response(
        monkeypatch,
        payload=payload,
    )

    with pytest.raises(
        TemporalInferenceProviderError,
        match="unknown historical candidate",
    ):
        _provider().infer(
            _source(),
            [_candidate()],
        )


def test_self_reference_rejected(monkeypatch):
    payload = _valid_payload()

    payload["proposal"]["target_event_id"] = (
        "source-event"
    )

    _mock_response(
        monkeypatch,
        payload=payload,
    )

    with pytest.raises(
        TemporalInferenceProviderError
    ):
        _provider().infer(
            _source(),
            [_candidate()],
        )


@pytest.mark.parametrize(
    "relationship_type",
    [
        "UNKNOWN",
        "DELETES",
        "EXECUTES",
    ],
)
def test_invalid_relationship_type(
    monkeypatch,
    relationship_type,
):
    payload = _valid_payload()

    payload["proposal"]["relationship_type"] = (
        relationship_type
    )

    _mock_response(
        monkeypatch,
        payload=payload,
    )

    with pytest.raises(
        TemporalInferenceProviderError
    ):
        _provider().infer(
            _source(),
            [_candidate()],
        )


@pytest.mark.parametrize(
    "confidence",
    [-0.1, 1.1, "NaN", "Infinity"],
)
def test_invalid_confidence(
    monkeypatch,
    confidence,
):
    payload = _valid_payload()

    payload["proposal"]["confidence"] = confidence

    _mock_response(
        monkeypatch,
        payload=payload,
    )

    with pytest.raises(
        TemporalInferenceProviderError
    ):
        _provider().infer(
            _source(),
            [_candidate()],
        )


def test_malformed_json(monkeypatch):
    _mock_response(
        monkeypatch,
        raw_content="not valid JSON",
    )

    with pytest.raises(
        TemporalInferenceProviderError
    ):
        _provider().infer(
            _source(),
            [_candidate()],
        )


def test_invented_evidence_ids_rejected(
    monkeypatch,
):
    payload = _valid_payload()

    payload["proposal"]["source_evidence_ids"] = [
        "invented-evidence"
    ]

    _mock_response(
        monkeypatch,
        payload=payload,
    )

    with pytest.raises(
        TemporalInferenceProviderError
    ):
        _provider().infer(
            _source(),
            [_candidate()],
        )


def test_invented_source_id_rejected(
    monkeypatch,
):
    payload = _valid_payload()

    payload["proposal"]["source_event_id"] = (
        "another-event"
    )

    _mock_response(
        monkeypatch,
        payload=payload,
    )

    with pytest.raises(
        TemporalInferenceProviderError
    ):
        _provider().infer(
            _source(),
            [_candidate()],
        )


def test_invalid_abstention(monkeypatch):
    _mock_response(
        monkeypatch,
        payload={
            "proposal": None,
            "abstention_reason": None,
        },
    )

    with pytest.raises(
        TemporalInferenceProviderError
    ):
        _provider().infer(
            _source(),
            [_candidate()],
        )


def test_conflicting_output_rejected(
    monkeypatch,
):
    payload = _valid_payload()

    payload["abstention_reason"] = (
        "Insufficient evidence"
    )

    _mock_response(
        monkeypatch,
        payload=payload,
    )

    with pytest.raises(
        TemporalInferenceProviderError
    ):
        _provider().infer(
            _source(),
            [_candidate()],
        )


def test_http_failure(monkeypatch):
    _mock_response(
        monkeypatch,
        payload={},
        status_code=500,
    )

    with pytest.raises(
        TemporalInferenceProviderError
    ):
        _provider().infer(
            _source(),
            [_candidate()],
        )


def test_timeout(monkeypatch):
    def fake_post(*args, **kwargs):
        raise httpx.ReadTimeout(
            "Provider timeout"
        )

    monkeypatch.setattr(
        httpx,
        "post",
        fake_post,
    )

    with pytest.raises(
        TemporalInferenceProviderError
    ):
        _provider().infer(
            _source(),
            [_candidate()],
        )


def test_missing_model():
    provider = (
        OpenAICompatibleTemporalInferenceProvider(
            model=""
        )
    )

    with pytest.raises(
        TemporalInferenceProviderError,
        match="not configured",
    ):
        provider.infer(
            _source(),
            [_candidate()],
        )


def test_empty_candidates_no_llm_call(
    monkeypatch,
):
    def unexpected_post(*args, **kwargs):
        pytest.fail(
            "LLM should not be called"
        )

    monkeypatch.setattr(
        httpx,
        "post",
        unexpected_post,
    )

    result = _provider().infer(
        _source(),
        [],
    )

    assert result.proposal is None

    assert (
        result.abstention_reason
        == "NO_HISTORICAL_CANDIDATES"
    )


def test_duplicate_candidates_rejected():
    candidate = _candidate()

    with pytest.raises(
        TemporalInferenceProviderError,
        match="Duplicate",
    ):
        _provider().infer(
            _source(),
            [candidate, candidate],
        )


def test_source_in_candidates_rejected():
    candidate = TemporalCandidate(
        event=_source(),
        relevance_score=1.0,
        same_meeting=True,
    )

    with pytest.raises(
        TemporalInferenceProviderError,
        match="Source event",
    ):
        _provider().infer(
            _source(),
            [candidate],
        )


def test_provider_factory(monkeypatch):
    monkeypatch.setattr(
        settings,
        "temporal_inference_provider",
        "openai-compatible",
    )

    provider = create_temporal_inference_provider()

    assert isinstance(
        provider,
        OpenAICompatibleTemporalInferenceProvider,
    )


def test_unsupported_provider(monkeypatch):
    monkeypatch.setattr(
        settings,
        "temporal_inference_provider",
        "unsupported-provider",
    )

    with pytest.raises(
        TemporalInferenceProviderError,
        match="Unsupported",
    ):
        create_temporal_inference_provider()
