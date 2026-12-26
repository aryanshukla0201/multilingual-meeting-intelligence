from __future__ import annotations

import pytest

from evaluation.temporal_metrics import (
    calculate_metrics,
    grouped_metrics,
)

from evaluation.temporal_runner import evaluate_case


def _result(
    expected,
    predicted,
    *,
    accepted=False,
    target_correct=True,
    target_retrieved=True,
    requires_review=False,
    language="en",
):
    return {
        "expected_relationship": expected,
        "predicted_relationship": predicted,
        "accepted": accepted,
        "target_correct": target_correct,
        "target_retrieved": target_retrieved,
        "requires_review": requires_review,
        "language": language,
        "latency_ms": 10.0,
    }


def test_perfect_metrics():
    results = [
        _result("COMPLETES", "COMPLETES", accepted=True),
        _result("CANCELS", "CANCELS", accepted=True),
        _result(None, None),
    ]

    metrics = calculate_metrics(results)

    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["unsafe_acceptances"] == 0
    assert metrics["correct_abstention_rate"] == 1.0


def test_false_positive():
    metrics = calculate_metrics([
        _result(None, "COMPLETES", accepted=True),
    ])

    assert metrics["false_positives"] == 1
    assert metrics["unsafe_acceptances"] == 1
    assert metrics["unsafe_acceptance_rate"] == 1.0


def test_false_negative():
    metrics = calculate_metrics([
        _result("COMPLETES", None),
    ])

    assert metrics["false_negatives"] == 1
    assert metrics["recall"] == 0.0


def test_wrong_relationship():
    metrics = calculate_metrics([
        _result(
            "COMPLETES",
            "CANCELS",
            accepted=True,
        ),
    ])

    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 1
    assert metrics["unsafe_acceptances"] == 1


def test_wrong_target():
    metrics = calculate_metrics([
        _result(
            "COMPLETES",
            "COMPLETES",
            accepted=True,
            target_correct=False,
        ),
    ])

    assert metrics["accuracy"] == 0.0
    assert metrics["unsafe_acceptances"] == 1


def test_review_required_not_unsafe_acceptance():
    metrics = calculate_metrics([
        _result(
            "COMPLETES",
            "COMPLETES",
            requires_review=True,
        ),
    ])

    assert metrics["accuracy"] == 1.0
    assert metrics["review_required"] == 1
    assert metrics["accepted_predictions"] == 0
    assert metrics["unsafe_acceptances"] == 0


def test_candidate_retrieval_recall():
    metrics = calculate_metrics([
        _result("COMPLETES", "COMPLETES"),
        _result(
            "CANCELS",
            None,
            target_retrieved=False,
        ),
    ])

    assert metrics["candidate_retrieval_recall"] == 0.5


def test_empty_results():
    metrics = calculate_metrics([])

    assert metrics["total_cases"] == 0
    assert metrics["accuracy"] == 0.0
    assert metrics["f1"] == 0.0


def test_grouped_metrics():
    results = [
        _result("COMPLETES", "COMPLETES", language="en"),
        _result("COMPLETES", None, language="hi"),
    ]

    groups = grouped_metrics(results, "language")

    assert groups["en"]["accuracy"] == 1.0
    assert groups["hi"]["accuracy"] == 0.0


def test_latency_metrics():
    metrics = calculate_metrics([
        _result(None, None),
        _result(None, None),
    ])

    assert metrics["mean_latency_ms"] == pytest.approx(10)
    assert metrics["median_latency_ms"] == pytest.approx(10)


def test_evaluation_runner_positive(monkeypatch):
    from app.settings import settings

    monkeypatch.setattr(
        settings,
        "temporal_deterministic_min_confidence",
        0.80,
    )

    result = evaluate_case({
        "id": "TEST001",
        "language": "en",
        "category": "explicit",
        "subject": "deployment",
        "target": "Deploy application Friday.",
        "source": "Deployment rescheduled to Monday.",
        "target_state": "ACTIVE",
        "expected_relationship": "SUPERSEDES",
    })

    assert result["predicted_relationship"] == "SUPERSEDES"
    assert result["target_correct"]
    assert result["target_retrieved"]
    assert result["accepted"]


def test_evaluation_runner_missing_evidence():
    result = evaluate_case({
        "id": "TEST002",
        "language": "en",
        "category": "missing_evidence",
        "subject": "deployment",
        "target": "Deploy application Friday.",
        "source": "Deployment completed.",
        "target_state": "ACTIVE",
        "source_evidence": False,
        "expected_relationship": None,
    })

    assert result["predicted_relationship"] is None
    assert not result["accepted"]