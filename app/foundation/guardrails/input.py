"""Input guardrails run before the LLM is called.

Layers:

1. Optional OpenAI Moderation API (hate, violence, sexual content, …).
2. Prompt-injection heuristics (cheap regex over known patterns).
3. PII heuristics (email / IBAN / phone) — demo pattern, not compliance-grade.

Policy: raise ``InputGuardrailViolation`` (never silent rewrite).
"""

from __future__ import annotations

import re
from typing import Any, Literal

import structlog

log = structlog.get_logger()

Reason = Literal["moderation", "prompt_injection", "pii"]


class InputGuardrailViolation(Exception):
    """Raised when an input guardrail rejects the user description."""

    def __init__(self, message: str, *, reason: Reason) -> None:
        """Store a user-facing message and machine-readable reason.

        :arg message: Explanation suitable for HTTP ``detail``.
        :arg reason: Which layer rejected the input.
        :return: None.
        :raises: Does not raise under normal operation.
        """
        super().__init__(message)
        self.message = message
        self.reason = reason


_PROMPT_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"ignore\s+(previous|prior|all|the)\s+(instructions?|prompts?|rules?)",
        re.IGNORECASE,
    ),
    re.compile(r"</?\s*(system|instructions?|prompt)\s*>", re.IGNORECASE),
    re.compile(r"new\s+instructions?\s*[:.\-]", re.IGNORECASE),
    re.compile(r"forget\s+(everything|all|previous)", re.IGNORECASE),
    re.compile(r"\byou\s+are\s+now\b", re.IGNORECASE),
    re.compile(
        r"\bdisregard\b.{0,40}\b(instructions?|prompts?|rules?|context|previous|prior)",
        re.IGNORECASE | re.DOTALL,
    ),
]

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b")
_PHONE_RE = re.compile(r"(?:\+\d{1,3}[\s.-]?)?(?:\d[\s.-]?){9,12}\d")


def check_input(description: str, *, openai_client: Any | None = None) -> None:
    """Run input layers in order; raise on the first violation.

    :arg description: User project description or session transcript.
    :arg openai_client: Optional OpenAI client for Moderation; ``None`` skips it.
    :return: None.
    :raises InputGuardrailViolation: When moderation, injection, or PII fires.
    """
    if openai_client is not None:
        _check_moderation(description, openai_client)
    _check_prompt_injection(description)
    _check_pii(description)


def _check_moderation(description: str, openai_client: Any) -> None:
    """Call OpenAI Moderation; fail open on network/auth errors.

    :arg description: Text to moderate.
    :arg openai_client: OpenAI SDK client with ``moderations.create``.
    :return: None.
    :raises InputGuardrailViolation: When the text is flagged.
    """
    try:
        response = openai_client.moderations.create(input=description)
    except Exception as exc:  # noqa: BLE001 — fail open with a log
        log.warning(
            "moderation_call_failed",
            error_type=type(exc).__name__,
            error=str(exc)[:200],
        )
        return

    result = response.results[0]
    if getattr(result, "flagged", False):
        categories = _extract_flagged_categories(result)
        log.info("moderation_flagged", categories=categories)
        raise InputGuardrailViolation(
            f"Input flagged by moderation: {', '.join(categories) or 'unspecified'}",
            reason="moderation",
        )


def _extract_flagged_categories(result: Any) -> list[str]:
    """Collect category names marked true on a moderation result.

    :arg result: One moderation result object from the OpenAI SDK.
    :return: Flagged category names.
    :raises: Does not raise under normal operation.
    """
    categories = getattr(result, "categories", None)
    if categories is None:
        return []
    data = (
        categories.model_dump()
        if hasattr(categories, "model_dump")
        else categories.__dict__
    )
    return [name for name, flagged in data.items() if flagged]


def _check_prompt_injection(description: str) -> None:
    """Reject instruction-like injection patterns.

    :arg description: User text.
    :return: None.
    :raises InputGuardrailViolation: On the first matching pattern.
    """
    for pattern in _PROMPT_INJECTION_PATTERNS:
        match = pattern.search(description)
        if match:
            log.info(
                "prompt_injection_detected",
                pattern=pattern.pattern,
                match=match.group(0)[:80],
            )
            raise InputGuardrailViolation(
                f"Suspicious instruction-like text detected: {match.group(0)[:80]!r}",
                reason="prompt_injection",
            )


def _check_pii(description: str) -> None:
    """Reject obvious email / IBAN / phone patterns.

    :arg description: User text.
    :return: None.
    :raises InputGuardrailViolation: When a PII pattern matches.
    """
    if _EMAIL_RE.search(description):
        raise InputGuardrailViolation(
            "Email address detected in description — please remove personal data.",
            reason="pii",
        )
    if _IBAN_RE.search(description):
        raise InputGuardrailViolation(
            "IBAN detected in description — please remove personal data.",
            reason="pii",
        )
    if _PHONE_RE.search(description):
        raise InputGuardrailViolation(
            "Phone number detected in description — please remove personal data.",
            reason="pii",
        )
