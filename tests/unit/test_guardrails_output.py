"""Unit tests for free-text output guardrails."""

from __future__ import annotations

import pytest

from app.foundation.guardrails.output import OutputGuardrailViolation, enforce_estimation_text


def test_enforce_estimation_text_strips_and_returns() -> None:
    """Non-empty text should be stripped and returned.

    :return: None.
    :raises AssertionError: If stripping is wrong.
    """
    assert enforce_estimation_text("  hello estimate  ") == "hello estimate"


def test_enforce_estimation_text_rejects_blank() -> None:
    """Whitespace-only text should raise.

    :return: None.
    :raises AssertionError: If blank text is accepted.
    """
    with pytest.raises(OutputGuardrailViolation):
        enforce_estimation_text("   \n\t  ")
