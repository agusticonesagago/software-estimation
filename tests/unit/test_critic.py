"""Unit tests for Critic JSON parsing and degraded review."""

from __future__ import annotations

from unittest.mock import MagicMock

from app.schemas.llm import LLMResult
from app.services.critic import Critic, _parse_feedback
from app.sessions.models import ProjectMetadata
from app.sessions.tier_resolver import Tier


def test_parse_feedback_from_fenced_json() -> None:
    """Accept JSON wrapped in a markdown fence.

    :return: None.
    :raises AssertionError: If parsing fails.
    """
    raw = """```json
{"verdict":"accept","confidence_in_review":88,"issues":[]}
```"""
    feedback = _parse_feedback(raw)
    assert feedback.verdict == "accept"
    assert feedback.confidence_in_review == 88


def test_critic_review_falls_back_on_llm_error() -> None:
    """Degrade to accept when the LLM call fails.

    :return: None.
    :raises AssertionError: If fallback is not used.
    """
    llm = MagicMock()
    llm.generate.side_effect = RuntimeError("boom")
    critic = Critic(llm_service=llm)
    feedback = critic.review(
        transcript="Build a portal with alerts for retailers.",
        metadata=ProjectMetadata(),
        tier=Tier.DEFAULT,
        estimation_text="## Estimation: Demo",
    )
    assert feedback.verdict == "accept"
    assert feedback.confidence_in_review == 0


def test_critic_review_parses_success() -> None:
    """Parse a successful critic completion.

    :return: None.
    :raises AssertionError: If verdict is wrong.
    """
    llm = MagicMock()
    llm.generate.return_value = LLMResult(
        estimation='{"verdict":"needs_iteration","confidence_in_review":70,'
        '"issues":[{"severity":"major","category":"scope_mismatch",'
        '"field_path":"text","description":"Missing CSV export"}]}',
        provider="openai",
        model="gpt-4o-mini",
    )
    critic = Critic(llm_service=llm)
    feedback = critic.review(
        transcript="Build a portal with CSV export.",
        metadata=ProjectMetadata(project_name="Portal"),
        tier=Tier.PM,
        estimation_text="## Estimation: Portal",
    )
    assert feedback.verdict == "needs_iteration"
    assert feedback.issues[0].category == "scope_mismatch"
