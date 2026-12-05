"""Unit tests for the Actor-Critic-Boss orchestrator."""

from __future__ import annotations

from app.domain.schemas.critic import CriticFeedback, CriticIssue
from app.generation.agentic.boss import Boss


def test_boss_accepts_on_first_pass() -> None:
    """Return the actor draft when the critic accepts.

    :return: None.
    :raises AssertionError: If the boss loops unnecessarily.
    """
    boss = Boss(max_iterations=2)

    def actor(_feedback: CriticFeedback | None) -> str:
        return "## Estimation: Demo"

    def critic(_text: str) -> CriticFeedback:
        return CriticFeedback(verdict="accept", issues=[], confidence_in_review=90)

    text, trace = boss.run(actor=actor, critic=critic)
    assert text.startswith("## Estimation")
    assert trace.final_decision == "accept"
    assert trace.iterations_run == 1


def test_boss_synthesizes_when_reject() -> None:
    """Annotate the draft when the critic rejects.

    :return: None.
    :raises AssertionError: If caveats are missing.
    """
    boss = Boss(max_iterations=1)

    def actor(_feedback: CriticFeedback | None) -> str:
        return "## Estimation: Demo"

    def critic(_text: str) -> CriticFeedback:
        return CriticFeedback(
            verdict="reject",
            confidence_in_review=80,
            issues=[
                CriticIssue(
                    severity="critical",
                    category="hallucination",
                    field_path="text",
                    description="Invented a stack not in the transcript",
                )
            ],
        )

    text, trace = boss.run(actor=actor, critic=critic)
    assert "Open caveats" in text
    assert trace.final_decision == "synthesize"
