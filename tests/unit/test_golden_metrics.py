"""Unit tests for free-text golden metrics."""

from __future__ import annotations

from evals.dataset import GoldenCase
from evals.metrics import ContentRecallMetric, SchemaAdherenceMetric, run_all_metrics


def test_schema_and_recall_pass() -> None:
    """Accept a structured Markdown estimation that recalls key phrases.

    :return: None.
    :raises AssertionError: If metrics fail unexpectedly.
    """
    case = GoldenCase(
        id="case-demo",
        transcript="Build a CRM called Nimbus with React.",
        expected_in_text=["CRM", "Nimbus"],
        expected_technologies_any_of=["React"],
    )
    text = "## Estimation: Nimbus CRM\n\n| Phase | Hours |\n|---|---:|\n| Discovery | 16 |\nUses React."
    results = run_all_metrics(case, text, cost_usd=0.01)
    assert all(item.passed for item in results)


def test_content_recall_fails_when_missing() -> None:
    """Fail recall when expected phrases are absent.

    :return: None.
    :raises AssertionError: If the metric unexpectedly passes.
    """
    case = GoldenCase(
        id="case-miss",
        transcript="Build a CRM called Nimbus with React.",
        expected_in_text=["Nimbus"],
    )
    metric = ContentRecallMetric().evaluate(case, "## Estimation: anonymous portal")
    assert metric.passed is False
    structured = (
        "## Estimation: anonymous portal\n\n"
        "| Phase | Hours |\n|---|---:|\n| Discovery | 8 |\n"
    )
    assert SchemaAdherenceMetric().evaluate(case, structured).passed
