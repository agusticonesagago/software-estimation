"""Boss orchestrator — coordinates Actor and Critic for free-text estimates."""

from __future__ import annotations

from collections.abc import Callable

import structlog

from app.domain.schemas.acb import ACBIteration, BossDecision, BossTrace
from app.domain.schemas.critic import CriticFeedback

log = structlog.get_logger()

ActorCallable = Callable[[CriticFeedback | None], str]
CriticCallable = Callable[[str], CriticFeedback]


class Boss:
    """Tiny state machine over Actor and Critic callables."""

    def __init__(self, *, max_iterations: int = 2) -> None:
        """Configure iteration budget.

        :arg max_iterations: Maximum Actor→Critic cycles (>= 1).
        :return: None.
        :raises ValueError: If ``max_iterations`` is less than 1.
        """
        if max_iterations < 1:
            raise ValueError("max_iterations must be >= 1")
        self.max_iterations = max_iterations

    def run(
        self,
        *,
        actor: ActorCallable,
        critic: CriticCallable,
    ) -> tuple[str, BossTrace]:
        """Run the ACB loop and return final text plus audit trace.

        :arg actor: Callable ``feedback -> estimation_text``.
        :arg critic: Callable ``estimation_text -> CriticFeedback``.
        :return: Final estimation text and ``BossTrace``.
        :raises: Does not raise under normal operation.
        """
        trace = BossTrace(final_decision="accept", iterations_run=0)
        feedback: CriticFeedback | None = None
        current: str | None = None

        for iteration in range(self.max_iterations):
            current = actor(feedback)
            review = critic(current)
            decision = self._decide(
                review,
                iterations_left=(self.max_iterations - iteration - 1),
            )
            trace.iterations.append(
                ACBIteration(
                    iteration=iteration,
                    decision_after=decision,
                    critic_verdict=review.verdict,
                    critic_confidence=review.confidence_in_review,
                    issue_summary=[
                        f"[{issue.severity}] {issue.category} @ {issue.field_path}"
                        for issue in review.issues[:5]
                    ],
                )
            )
            trace.iterations_run = iteration + 1
            log.info(
                "boss_iteration",
                iteration=iteration,
                decision=decision,
                verdict=review.verdict,
                issues=len(review.issues),
            )
            if decision == "accept":
                trace.final_decision = "accept"
                return current, trace
            if decision == "synthesize":
                trace.final_decision = "synthesize"
                return self._synthesize_fallback(current, review), trace
            feedback = review

        trace.final_decision = "synthesize"
        assert current is not None
        return self._synthesize_fallback(current, feedback), trace

    @staticmethod
    def _decide(review: CriticFeedback, *, iterations_left: int) -> BossDecision:
        """Map critic verdict + remaining budget to a Boss decision.

        :arg review: Latest critic feedback.
        :arg iterations_left: Remaining Actor retries.
        :return: Boss decision.
        :raises: Does not raise under normal operation.
        """
        if review.verdict == "accept":
            return "accept"
        if review.verdict == "reject":
            return "synthesize"
        if iterations_left > 0:
            return "iterate"
        return "synthesize"

    @staticmethod
    def _synthesize_fallback(
        last_result: str,
        last_feedback: CriticFeedback | None,
    ) -> str:
        """Annotate the last draft with open critic caveats.

        :arg last_result: Last actor estimation text.
        :arg last_feedback: Latest critic feedback, if any.
        :return: Annotated estimation text.
        :raises: Does not raise under normal operation.
        """
        if last_feedback is None or not last_feedback.issues:
            return (
                "⚠ Open caveats from independent review: (no detail available)\n\n"
                + last_result
            )
        issue_lines = [
            f"- [{issue.severity}] {issue.category} ({issue.field_path}): "
            f"{issue.description}"
            for issue in last_feedback.issues
        ]
        caveats = (
            "⚠ Open caveats from independent review "
            "(loop did not fully converge):\n"
            + "\n".join(issue_lines)
            + "\n\n"
        )
        return caveats + last_result
