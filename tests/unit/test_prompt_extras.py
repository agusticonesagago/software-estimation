"""Unit tests for summary/critic prompt rendering."""

from __future__ import annotations

from app.foundation.prompts.loader import render_conversation_summary_prompt, render_critic_prompt
from app.generation.conversation.models import ChatMessage, ProjectMetadata


def test_render_conversation_summary_prompt() -> None:
    """Render summary templates with previous text and evicted turns.

    :return: None.
    :raises AssertionError: If markers are missing.
    """
    system, user = render_conversation_summary_prompt(
        previous_summary="Prior facts about Nimbus.",
        evicted=[ChatMessage(role="user", content="Add SSO")],
    )
    assert "summarizer" in system.lower() or "summary" in system.lower()
    assert "Prior facts about Nimbus." in user
    assert "Add SSO" in user


def test_render_critic_prompt() -> None:
    """Render critic templates with metadata and estimation text.

    :return: None.
    :raises AssertionError: If context is missing.
    """
    system, user = render_critic_prompt(
        transcript="Build a CRM called Nimbus.",
        metadata=ProjectMetadata(project_name="Nimbus"),
        tier="executive",
        estimation_text="## Estimation: Nimbus",
    )
    assert "auditor" in system.lower() or "JSON" in system
    assert "Nimbus" in user
    assert "executive" in user
