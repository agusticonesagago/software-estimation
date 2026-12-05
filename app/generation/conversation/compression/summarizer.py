"""Cumulative summarizer for evicted conversation turns.

Invoked by ``CompressionPolicy`` when non-anchor pairs fall off the sliding
window. Uses the estimation LLM for a free-text summary; on failure keeps the
previous summary or builds a short extractive fallback.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import structlog

from app.foundation.prompts.loader import render_conversation_summary_prompt
from app.generation.conversation.models import ChatMessage

if TYPE_CHECKING:
    from app.foundation.llm.service import LLMService

log = structlog.get_logger()


class CumulativeSummarizer:
    """Fold evicted turns into a single rolling summary string.

    :ivar llm_service: Provider wrapper used for the summary call.
    :ivar use_llm: When ``False``, only the extractive fallback runs (tests).
    """

    def __init__(
        self,
        *,
        llm_service: LLMService | None = None,
        use_llm: bool = True,
    ) -> None:
        """Create a summarizer.

        :arg llm_service: Optional LLM wrapper; created lazily when needed.
        :arg use_llm: Disable LLM calls for deterministic unit tests.
        :return: None.
        :raises: Does not raise under normal operation.
        """
        self.llm_service = llm_service
        self.use_llm = use_llm

    def summarize(
        self,
        *,
        previous_summary: str | None,
        evicted: list[ChatMessage],
    ) -> str:
        """Return the updated cumulative summary.

        :arg previous_summary: Prior rolling summary, if any.
        :arg evicted: Messages peeled from the sliding window.
        :return: New summary text (may be empty).
        :raises: Does not raise under normal operation (LLM errors are swallowed).
        """
        if not evicted:
            return previous_summary or ""

        if not self.use_llm:
            return self._extractive(previous_summary, evicted)

        system_prompt, user_message = render_conversation_summary_prompt(
            previous_summary=previous_summary,
            evicted=evicted,
        )
        try:
            if self.llm_service is None:
                from app.foundation.llm.service import LLMService

                service = LLMService()
            else:
                service = self.llm_service
            result = service.generate(system_prompt, user_message)
        except Exception as exc:  # noqa: BLE001 - keep session alive on summary failure
            log.warning(
                "summarizer_failed",
                error_type=type(exc).__name__,
                error=str(exc)[:200],
            )
            return previous_summary or self._extractive(None, evicted)

        log.info(
            "summarizer_completed",
            evicted_count=len(evicted),
            previous_chars=len(previous_summary or ""),
            new_chars=len(result.estimation),
            model=result.model,
            latency_ms=result.latency_ms,
        )
        return result.estimation.strip() or self._extractive(previous_summary, evicted)

    @staticmethod
    def _extractive(
        previous_summary: str | None,
        evicted: list[ChatMessage],
    ) -> str:
        """Build a short fallback summary without an LLM call.

        :arg previous_summary: Prior rolling summary, if any.
        :arg evicted: Messages peeled from the sliding window.
        :return: Concatenated truncated text.
        :raises: Does not raise under normal operation.
        """
        parts: list[str] = []
        if previous_summary:
            parts.append(previous_summary.strip())
        for message in evicted:
            snippet = " ".join(message.content.split())
            if len(snippet) > 240:
                snippet = snippet[:237] + "..."
            parts.append(f"{message.role}: {snippet}")
        return "\n".join(parts)[:4000]
