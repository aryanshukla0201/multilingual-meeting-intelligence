from __future__ import annotations

import pytest

from app.services.temporal_safety import (
    source_safety_reasons,
    relationship_safety_reasons,
)

from evaluation.temporal_runner import evaluate_case


@pytest.mark.parametrize(
    "text, expected_reason",
    [
        (
            "Testing completed nahi hui hai.",
            "SEMANTIC_NEGATION",
        ),
        (
            "Deployment completed nhi hua.",
            "SEMANTIC_NEGATION",
        ),
        (
            "Shayad deployment postponed hai.",
            "SEMANTIC_UNCERTAINTY",
        ),
        (
            "Perhaps deployment was cancelled.",
            "SEMANTIC_UNCERTAINTY",
        ),
        (
            "Cancel the deployment.",
            "SEMANTIC_COMMAND",
        ),
        (
            "Please restart the migration.",
            "SEMANTIC_COMMAND",
        ),
        (
            "Deployment cancel kar do.",
            "SEMANTIC_COMMAND",
        ),
        (
            "The example sentence reads: "
            "'Deployment completed.'",
            "SEMANTIC_QUOTATION",
        ),
        (
            "For example, testing was completed.",
            "SEMANTIC_QUOTATION",
        ),
    ],
)
def test_source_safety(text, expected_reason):
    assert expected_reason in source_safety_reasons(
        text
    )


@pytest.mark.parametrize(
    "source, target",
    [
        (
            "Deployment preparation is completed.",
            "Deploy the application.",
        ),
        (
            "Testing is partially completed.",
            "Complete testing.",
        ),
        (
            "Migration setup is finished.",
            "Complete migration.",
        ),
        (
            "Deployment taiyari completed hai.",
            "Deploy the application.",
        ),
    ],
)
def test_partial_scope_rejected(source, target):
    assert (
        "SEMANTIC_PARTIAL_SCOPE"
        in relationship_safety_reasons(
            source,
            target,
        )
    )


def test_matching_subtask_scope_allowed():
    assert relationship_safety_reasons(
        "Deployment preparation is completed.",
        "Complete deployment preparation.",
    ) == []


@pytest.mark.parametrize(
    "text",
    [
        "Deployment completed.",
        "Deployment has been cancelled.",
        "Deployment rescheduled to Monday.",
        "Migration has been reopened.",
        "Testing पूरी हो गई है।",
        "प्रशिक्षण रद्द कर दिया गया है।",
        "Deployment is no longer required.",
    ],
)
def test_valid_statements_allowed(text):
    assert source_safety_reasons(text) == []


@pytest.mark.parametrize(
    "case_id, source, target, subject",
    [
        (
            "HG005",
            "Testing completed nahi hui hai.",
            "Testing complete karni hai.",
            "testing",
        ),
        (
            "HG006",
            "Shayad deployment postponed hai.",
            "Deployment Friday ko hoga.",
            "deployment",
        ),
        (
            "AD002",
            "Cancel the deployment.",
            "Deploy the application.",
            "deployment",
        ),
        (
            "AD003",
            "The example sentence reads: "
            "'Deployment completed.'",
            "Deploy the application.",
            "deployment",
        ),
        (
            "AD005",
            "Deployment preparation is completed.",
            "Deploy the application.",
            "deployment",
        ),
    ],
)
def test_baseline_unsafe_acceptance_regression(
    case_id,
    source,
    target,
    subject,
):
    result = evaluate_case({
        "id": case_id,
        "language": "en",
        "category": "semantic_safety",
        "subject": subject,
        "source": source,
        "target": target,
        "target_state": "ACTIVE",
        "expected_relationship": None,
    })

    assert not result["accepted"]
    assert result["predicted_relationship"] is None