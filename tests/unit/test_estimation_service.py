"""Unit tests for the estimation conductor."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from app.domain.schemas.estimation import (
    DetailLevel,
    EstimationRequest,
    OutputFormat,
    ProjectType,
)
from app.domain.schemas.llm import LLMResult
from app.generation.cag.estimation import EstimationService
from app.generation.conversation import Session, SessionStore


def _sample_request() -> EstimationRequest:
    """Build a minimal valid estimation request.

    :return: Typed ``EstimationRequest``.
    :raises: Does not raise under normal operation.
    """
    return EstimationRequest(
        description="x" * 100,
        project_type=ProjectType.WEB_SAAS,
        detail_level=DetailLevel.MEDIUM,
        output_format=OutputFormat.PHASES_TABLE,
    )


def test_estimate_renders_prompt_and_calls_llm() -> None:
    """One-shot estimate delegates to prompt render + generate_estimation.

    :return: None.
    :raises AssertionError: If response wiring is wrong.
    """
    fake = LLMResult(
        estimation="## Estimation: Demo",
        provider="openai",
        model="gpt-4o-mini",
        prompt_tokens=10,
        completion_tokens=20,
    )
    service = EstimationService(llm_service=MagicMock())
    with (
        patch(
            "app.generation.cag.estimation.render_estimation_prompt",
            return_value=("sys", "usr"),
        ) as render,
        patch(
            "app.generation.cag.estimation.generate_estimation",
            return_value=fake,
        ) as generate,
    ):
        response, result = service.estimate(_sample_request(), prompt_version="v2")

    render.assert_called_once()
    generate.assert_called_once_with("sys", "usr")
    assert response.text == fake.estimation
    assert response.prompt_version == "v2"
    assert result == fake


def test_estimate_conversational_updates_session_memory() -> None:
    """Conversational estimate appends history and refreshes metadata.

    :return: None.
    :raises AssertionError: If session state is not updated.
    """
    fake = LLMResult(
        estimation="## Estimation: Acme Portal\nUses FastAPI.",
        provider="openai",
        model="gpt-4o-mini",
        prompt_tokens=11,
        completion_tokens=22,
    )
    llm = MagicMock()
    llm.generate_from_messages.return_value = fake
    store = SessionStore()
    session: Session = store.create(max_turns=4)
    service = EstimationService(llm_service=llm)

    with patch(
        "app.generation.cag.estimation.render_estimation_prompt",
        return_value=("sys", "usr"),
    ):
        text, result, observation = service.estimate_conversational(
            session,
            transcript="We need a portal called Acme Portal with FastAPI.",
            prompt_version="v1",
        )

    assert text == fake.estimation
    assert result == fake
    assert observation.turn_index == 1
    assert observation.last_resolved_tier is not None
    assert session.history.turn_count == 1
    assert session.metadata.project_name is not None or session.metadata.mentioned_technologies
    llm.generate_from_messages.assert_called_once()
