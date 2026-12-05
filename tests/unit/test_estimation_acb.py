"""Unit tests for Actor-Critic-Boss estimation wiring."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from app.domain.schemas.critic import CriticFeedback
from app.domain.schemas.llm import LLMResult
from app.generation.cag.cache import EstimationCache
from app.generation.cag.estimation import EstimationService
from app.generation.conversation import SessionStore


def test_estimate_with_acb_persists_final_turn() -> None:
    """ACB appends one history turn with the Boss-approved text.

    :return: None.
    :raises AssertionError: If history/trace shape is wrong.
    """
    fake = LLMResult(
        estimation="## Estimation: Acme",
        provider="openai",
        model="gpt-4o-mini",
        prompt_tokens=3,
        completion_tokens=4,
        latency_ms=2.0,
        cost_usd=0.0,
    )
    llm = MagicMock()
    llm.generate_from_messages.return_value = fake
    service = EstimationService(
        llm_service=llm,
        exact_cache=EstimationCache(),
        use_llm_summarizer=False,
    )
    session = SessionStore().create(max_turns=4)
    with (
        patch(
            "app.generation.cag.estimation.render_estimation_prompt",
            return_value=("sys", "usr"),
        ),
        patch(
            "app.generation.cag.estimation.Critic.review",
            return_value=CriticFeedback(
                verdict="accept",
                issues=[],
                confidence_in_review=95,
            ),
        ),
    ):
        text, result, observation, trace = service.estimate_with_acb(
            session,
            transcript="Build a portal called Acme with FastAPI alerts.",
            prompt_version="v1",
        )
    assert text.startswith("## Estimation")
    assert result == fake
    assert observation.turn_index == 1
    assert trace.final_decision == "accept"
    assert session.history.turn_count == 1
