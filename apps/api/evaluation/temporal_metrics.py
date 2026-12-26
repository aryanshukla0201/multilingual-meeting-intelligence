from __future__ import annotations

from collections import defaultdict
from statistics import mean, median
from typing import Any


def _divide(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def calculate_metrics(
    results: list[dict[str, Any]],
) -> dict[str, Any]:

    tp = fp = fn = tn = 0

    correct = 0
    expected_abstentions = 0
    correct_abstentions = 0

    positive_cases = 0
    retrieved_targets = 0

    unsafe_acceptances = 0
    accepted_predictions = 0
    correct_accepted_predictions = 0

    review_required = 0
    latencies = []

    for result in results:
        expected = result["expected_relationship"]
        predicted = result["predicted_relationship"]

        exact_match = (
            expected == predicted
            and (
                expected is None
                or result["target_correct"]
            )
        )

        if exact_match:
            correct += 1

        if expected is not None:
            positive_cases += 1

            if result["target_retrieved"]:
                retrieved_targets += 1

        if expected is None:
            expected_abstentions += 1

            if predicted is None:
                correct_abstentions += 1
                tn += 1
            else:
                fp += 1

        elif predicted is None:
            fn += 1

        elif exact_match:
            tp += 1

        else:
            fp += 1
            fn += 1

        if result["accepted"]:
            accepted_predictions += 1

            if exact_match and expected is not None:
                correct_accepted_predictions += 1
            else:
                unsafe_acceptances += 1

        if result["requires_review"]:
            review_required += 1

        latencies.append(result["latency_ms"])

    precision = _divide(tp, tp + fp)
    recall = _divide(tp, tp + fn)

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "total_cases": len(results),
        "correct_cases": correct,
        "incorrect_cases": len(results) - correct,
        "accuracy": _divide(correct, len(results)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "positive_cases": positive_cases,
        "expected_abstentions": expected_abstentions,
        "correct_abstentions": correct_abstentions,
        "correct_abstention_rate": _divide(
            correct_abstentions,
            expected_abstentions,
        ),
        "candidate_retrieval_recall": _divide(
            retrieved_targets,
            positive_cases,
        ),
        "accepted_predictions": accepted_predictions,
        "correct_accepted_predictions": (
            correct_accepted_predictions
        ),
        "unsafe_acceptances": unsafe_acceptances,
        "unsafe_acceptance_rate": _divide(
            unsafe_acceptances,
            accepted_predictions,
        ),
        "review_required": review_required,
        "mean_latency_ms": (
            mean(latencies) if latencies else 0.0
        ),
        "median_latency_ms": (
            median(latencies) if latencies else 0.0
        ),
        "max_latency_ms": max(latencies, default=0.0),
    }


def grouped_metrics(
    results: list[dict[str, Any]],
    field: str,
) -> dict[str, dict[str, Any]]:

    groups = defaultdict(list)

    for result in results:
        key = result.get(field) or "ABSTAIN"
        groups[key].append(result)

    return {
        key: calculate_metrics(group)
        for key, group in sorted(groups.items())
    }