"""Unit tests for summary/critic/RAG prompt rendering."""

from __future__ import annotations

from app.foundation.prompts.loader import (
    render_conversation_summary_prompt,
    render_critic_prompt,
    render_rag_estimate_prompt,
    render_rag_reformulation_fallback_prompt,
    render_rag_reformulation_prompt,
)
from app.generation.conversation.models import ChatMessage, ProjectMetadata
from app.generation.rag.schemas import EstimationQuery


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


def test_render_rag_estimate_prompt() -> None:
    """Render grounded estimate Jinja prompts with brief and sources.

    :return: None.
    :raises AssertionError: If grounding rules or brief are missing.
    """
    system, user = render_rag_estimate_prompt(
        context_block='<source id="42">oauth</source>',
        structured_query=EstimationQuery(function="mobile banking", scale="medium"),
    )
    assert "Never invent source ids" in system
    assert "mobile banking" in user
    assert 'id="42"' in user


def test_render_rag_reformulation_prompts() -> None:
    """Render structured and fallback reformulation Jinja prompts.

    :return: None.
    :raises AssertionError: If transcript or schema markers are missing.
    """
    transcript = "Queremos una app de citas con FHIR."
    system, user = render_rag_reformulation_prompt(transcript=transcript)
    assert "structured project brief" in system
    assert '"function": str' in system
    assert transcript in user

    fallback_system, fallback_user = render_rag_reformulation_fallback_prompt(
        transcript=transcript
    )
    assert "plain text only" in fallback_system.lower()
    assert transcript in fallback_user
