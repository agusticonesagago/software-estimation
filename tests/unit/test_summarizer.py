"""Unit tests for cumulative summarizer fallbacks."""

from __future__ import annotations

from unittest.mock import MagicMock

from app.domain.schemas.llm import LLMResult
from app.generation.conversation.compression.summarizer import CumulativeSummarizer
from app.generation.conversation.models import ChatMessage


def test_summarizer_extractive_mode() -> None:
    """Join previous summary and evicted turns without an LLM call.

    :return: None.
    :raises AssertionError: If extractive text is incomplete.
    """
    summarizer = CumulativeSummarizer(use_llm=False)
    text = summarizer.summarize(
        previous_summary="Project Nimbus started.",
        evicted=[ChatMessage(role="user", content="Add SSO login")],
    )
    assert "Project Nimbus started." in text
    assert "Add SSO login" in text


def test_summarizer_uses_llm_when_enabled() -> None:
    """Prefer the LLM summary text when generation succeeds.

    :return: None.
    :raises AssertionError: If LLM output is ignored.
    """
    llm = MagicMock()
    llm.generate.return_value = LLMResult(
        estimation="Nimbus now includes SSO.",
        provider="openai",
        model="gpt-4o-mini",
        latency_ms=1.0,
    )
    summarizer = CumulativeSummarizer(llm_service=llm, use_llm=True)
    text = summarizer.summarize(
        previous_summary=None,
        evicted=[ChatMessage(role="user", content="Add SSO login")],
    )
    assert text == "Nimbus now includes SSO."
    llm.generate.assert_called_once()


def test_summarizer_falls_back_when_llm_fails() -> None:
    """Keep extractive text when the LLM raises.

    :return: None.
    :raises AssertionError: If fallback is empty.
    """
    llm = MagicMock()
    llm.generate.side_effect = RuntimeError("no credits")
    summarizer = CumulativeSummarizer(llm_service=llm, use_llm=True)
    text = summarizer.summarize(
        previous_summary=None,
        evicted=[ChatMessage(role="assistant", content="Noted SSO")],
    )
    assert "Noted SSO" in text
