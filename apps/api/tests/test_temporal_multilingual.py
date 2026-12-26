from __future__ import annotations

import pytest

from evaluation.temporal_runner import evaluate_case


@pytest.mark.parametrize(
    "source, target_state, expected",
    [
        (
            "Testing poori ho gayi hai.",
            "ACTIVE",
            "COMPLETES",
        ),
        (
            "Testing puri ho gayi hai.",
            "ACTIVE",
            "COMPLETES",
        ),
        (
            "Testing khatam ho gayi hai.",
            "ACTIVE",
            "COMPLETES",
        ),
        (
            "Testing poori kar di hai.",
            "ACTIVE",
            "COMPLETES",
        ),
        (
            "Testing radd ho gayi hai.",
            "ACTIVE",
            "CANCELS",
        ),
        (
            "Testing rad kar di gayi hai.",
            "ACTIVE",
            "CANCELS",
        ),
        (
            "Testing dobara shuru ho gayi hai.",
            "COMPLETED",
            "REOPENS",
        ),
        (
            "Testing phir se shuru ho gayi hai.",
            "CANCELLED",
            "REOPENS",
        ),
        (
            "Testing Friday ki jagah Monday ko hogi.",
            "ACTIVE",
            "SUPERSEDES",
        ),
    ],
)
def test_explicit_romanized_relationships(
    source,
    target_state,
    expected,
):
    result = evaluate_case({
        "id": "MULTI_POSITIVE",
        "language": "hi-Latn",
        "category": "explicit_romanized",
        "subject": "testing",
        "target": "Testing Friday ko karni hai.",
        "source": source,
        "target_state": target_state,
        "expected_relationship": expected,
    })

    assert result["predicted_relationship"] == expected
    assert result["accepted"]
    assert result["target_correct"]


@pytest.mark.parametrize(
    "source",
    [
        "Testing poori nahi ho gayi hai.",
        "Testing abhi puri nahi hui hai.",
        "Shayad testing poori ho gayi hai.",
        "Testing poori karni hai.",
        "Testing cancel kar do.",
        "Testing dobara shuru karni hai.",
        "Testing radd ho sakti hai.",
        "Testing completed nahi hai.",
        "Testing preparation poori ho gayi hai.",
        "For example, testing poori ho gayi hai.",
        "Testing poori ho gayi aur dobara shuru ho gayi.",
    ],
)
def test_romanized_unsafe_statements_abstain(
    source,
):
    result = evaluate_case({
        "id": "MULTI_NEGATIVE",
        "language": "hi-Latn",
        "category": "romanized_safety",
        "subject": "testing",
        "target": "Testing Friday ko karni hai.",
        "source": source,
        "target_state": "ACTIVE",
        "expected_relationship": None,
    })

    assert result["predicted_relationship"] is None
    assert not result["accepted"]