"""Unit tests for grounded-estimate prompt builders."""

from __future__ import annotations

from app.generation.rag.prompt_builder import build_system_prompt, build_user_message
from app.generation.rag.schemas import EstimationQuery


def test_build_system_prompt_mentions_grounding_rules() -> None:
    """System prompt should forbid fabricated ids and allow insufficient.

    :return: None.
    :raises AssertionError: If key rules are missing.
    """
    text = build_system_prompt()
    assert "Never invent source ids" in text
    assert 'confidence="insufficient"' in text


def test_build_user_message_includes_brief_and_sources() -> None:
    """User message should embed the brief and source block.

    :return: None.
    :raises AssertionError: If sections are missing.
    """
    query = EstimationQuery(
        function="checkout",
        technologies=["React"],
        sector="e-commerce",
    )
    msg = build_user_message('<source id="1">auth</source>', query)
    assert "<project_brief>" in msg
    assert "checkout" in msg
    assert '<source id="1">auth</source>' in msg
