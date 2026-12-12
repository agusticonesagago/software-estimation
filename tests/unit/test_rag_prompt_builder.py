"""Unit tests for grounded-estimate prompt builders."""

from __future__ import annotations

from app.generation.rag.prompt_builder import (
    build_estimate_prompts,
    build_system_prompt,
    build_user_message,
)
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
    assert "React" in msg
    assert '<source id="1">auth</source>' in msg


def test_build_estimate_prompts_returns_pair() -> None:
    """One-shot render should return both system and user Jinja prompts.

    :return: None.
    :raises AssertionError: If either side is incomplete.
    """
    query = EstimationQuery(function="ledger", regulations=["PSD2"])
    system, user = build_estimate_prompts('<source id="9">x</source>', query)
    assert "Never invent source ids" in system
    assert "PSD2" in user
    assert '<source id="9">x</source>' in user
