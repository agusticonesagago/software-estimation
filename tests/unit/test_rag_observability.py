"""Unit tests for per-stage RAG logging helpers."""

from __future__ import annotations

import pytest

from app.generation.rag.observability import log_stage


def test_log_stage_rethrows_and_logs_failure() -> None:
    """Failures inside the stage context should propagate.

    :return: None.
    :raises AssertionError: If the exception is swallowed.
    """
    with pytest.raises(RuntimeError, match="boom"):
        with log_stage("reformulation", "req-1"):
            raise RuntimeError("boom")
