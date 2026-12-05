"""Unit tests for heuristic anchors and compression policy."""

from __future__ import annotations

from app.generation.conversation.compression import AnchorDetector, apply_compression
from app.generation.conversation.models import ChatMessage, ConversationHistory


def test_anchor_detector_flags_budget_lock() -> None:
    """Promote locked-budget phrasing to an anchor.

    :return: None.
    :raises AssertionError: If the detector misses the phrase.
    """
    match = AnchorDetector().detect(
        ChatMessage(role="user", content="The budget is locked at 30000 EUR.")
    )
    assert match.is_anchor is True
    assert "budget_locked" in match.matched_rules


def test_compression_promotes_anchor_and_summarizes_rest() -> None:
    """Over-capacity history keeps anchors and extractive summary.

    :return: None.
    :raises AssertionError: If anchors/summary/window shape is wrong.
    """
    history = ConversationHistory(max_turns=1)
    history.append_turn(
        "The budget is locked at 30000 EUR for LedgerLite.",
        "Noted the locked budget.",
    )
    history.append_turn(
        "Also add a simple CSV export screen.",
        "Added CSV export to the plan.",
    )
    apply_compression(history, use_llm_summarizer=False)

    assert len(history.messages) == 2
    assert len(history.anchors) == 2
    assert history.summary is None or "CSV" in (history.summary or "")
    # First pair was the budget lock → anchors; second pair stays in window.
    assert "budget is locked" in history.anchors[0].content.lower()
