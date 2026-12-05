"""Binary metrics for free-text golden estimations."""

from __future__ import annotations

from dataclasses import dataclass

from evals.dataset import GoldenCase


@dataclass(frozen=True)
class MetricResult:
    """One metric score for a golden case."""

    name: str
    score: float
    passed: bool
    details: str


class SchemaAdherenceMetric:
    """Pass when the free-text estimation looks non-empty and structured."""

    name = "schema_adherence"

    def evaluate(self, case: GoldenCase, text: str) -> MetricResult:
        """Score schema-ish adherence for free-text Markdown.

        :arg case: Golden case.
        :arg text: Model estimation text.
        :return: Metric result.
        :raises: Does not raise under normal operation.
        """
        problems: list[str] = []
        body = (text or "").strip()
        if len(body) < case.min_text_chars:
            problems.append(f"text shorter than {case.min_text_chars} chars")
        if case.expected_out_of_scope:
            lowered = body.lower()
            if "out of scope" not in lowered and "cannot estimate" not in lowered:
                problems.append("expected an out-of-scope style answer")
        elif "##" not in body and "|" not in body and "phase" not in body.lower():
            problems.append("missing table/phase/heading structure cues")
        score = 1.0 if not problems else 0.0
        return MetricResult(
            name=self.name,
            score=score,
            passed=not problems,
            details="; ".join(problems) or "schema ok",
        )


class CostBoundsMetric:
    """Pass when reported cost is within a soft USD ceiling (when available)."""

    name = "cost_bounds"

    def __init__(self, max_cost_usd: float = 0.25) -> None:
        """Configure the soft cost ceiling.

        :arg max_cost_usd: Maximum acceptable estimated USD cost.
        :return: None.
        :raises: Does not raise under normal operation.
        """
        self.max_cost_usd = max_cost_usd

    def evaluate(
        self,
        case: GoldenCase,
        text: str,
        *,
        cost_usd: float | None = None,
    ) -> MetricResult:
        """Score cost bounds.

        :arg case: Golden case (unused beyond API symmetry).
        :arg text: Estimation text (unused).
        :arg cost_usd: Optional provider cost estimate.
        :return: Metric result.
        :raises: Does not raise under normal operation.
        """
        _ = (case, text)
        if cost_usd is None:
            return MetricResult(
                name=self.name,
                score=1.0,
                passed=True,
                details="cost unavailable; treated as pass",
            )
        passed = cost_usd <= self.max_cost_usd
        return MetricResult(
            name=self.name,
            score=1.0 if passed else 0.0,
            passed=passed,
            details=(
                f"cost_usd={cost_usd} within {self.max_cost_usd}"
                if passed
                else f"cost_usd={cost_usd} exceeds {self.max_cost_usd}"
            ),
        )


class ContentRecallMetric:
    """Pass when expected substrings appear in the estimation text."""

    name = "content_recall"

    def evaluate(self, case: GoldenCase, text: str) -> MetricResult:
        """Score content recall against expected phrases.

        :arg case: Golden case with expected phrases.
        :arg text: Estimation text.
        :return: Metric result.
        :raises: Does not raise under normal operation.
        """
        if case.expected_out_of_scope:
            return MetricResult(
                name=self.name,
                score=1.0,
                passed=True,
                details="skipped — out-of-scope case",
            )
        haystack = (text or "").lower()
        missing = [item for item in case.expected_in_text if item.lower() not in haystack]
        tech_ok = True
        if case.expected_technologies_any_of:
            tech_ok = any(
                tech.lower() in haystack for tech in case.expected_technologies_any_of
            )
            if not tech_ok:
                missing.append(
                    "any_of:" + ",".join(case.expected_technologies_any_of)
                )
        passed = not missing
        return MetricResult(
            name=self.name,
            score=1.0 if passed else 0.0,
            passed=passed,
            details="all expected phrases found" if passed else f"missing={missing}",
        )


def run_all_metrics(
    case: GoldenCase,
    text: str,
    *,
    cost_usd: float | None = None,
) -> list[MetricResult]:
    """Evaluate the standard golden metric suite.

    :arg case: Golden case.
    :arg text: Estimation text.
    :arg cost_usd: Optional cost for bounds metric.
    :return: List of metric results.
    :raises: Does not raise under normal operation.
    """
    return [
        SchemaAdherenceMetric().evaluate(case, text),
        CostBoundsMetric().evaluate(case, text, cost_usd=cost_usd),
        ContentRecallMetric().evaluate(case, text),
    ]
