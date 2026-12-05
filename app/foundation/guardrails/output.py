"""Output guardrails for free-text estimation responses.

Unlike the course Instructor path (structured ``EstimationResult``), this
project returns Markdown text. The check is intentionally light: reject empty
or whitespace-only model output so callers never ship a blank estimate.
"""

from __future__ import annotations

import structlog

log = structlog.get_logger()


class OutputGuardrailViolation(Exception):
    """Raised when model output fails a hard output guardrail."""

    def __init__(self, message: str) -> None:
        """Store a user-facing failure message.

        :arg message: Explanation suitable for logs / HTTP ``detail``.
        :return: None.
        :raises: Does not raise under normal operation.
        """
        super().__init__(message)
        self.message = message


def enforce_estimation_text(text: str) -> str:
    """Ensure the estimation body is non-empty after stripping.

    :arg text: Raw model (or cache) estimation text.
    :return: Stripped estimation text.
    :raises OutputGuardrailViolation: When the text is empty or whitespace-only.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        log.warning("output_guardrail_empty_estimation")
        raise OutputGuardrailViolation(
            "Model returned an empty estimation; refusing to return blank text."
        )
    return cleaned
