"""Critic service — independent audit of a free-text estimation."""

from __future__ import annotations

import json
import re

import structlog

from app.foundation.prompts.loader import render_critic_prompt
from app.domain.schemas.critic import CriticFeedback
from app.foundation.llm.service import LLMService
from app.generation.conversation.models import ProjectMetadata
from app.generation.conversation.tier_resolver import Tier

log = structlog.get_logger()


class Critic:
    """Stateless free-text estimation reviewer."""

    def __init__(self, *, llm_service: LLMService) -> None:
        """Wire the LLM wrapper.

        :arg llm_service: Provider wrapper used for the review call.
        :return: None.
        :raises: Does not raise under normal operation.
        """
        self.llm_service = llm_service

    def review(
        self,
        *,
        transcript: str,
        metadata: ProjectMetadata,
        tier: Tier,
        estimation_text: str,
    ) -> CriticFeedback:
        """Review an estimation and return structured feedback.

        On LLM/parse failure returns a degraded ``accept`` so the Boss can
        pass the actor draft through.

        :arg transcript: User transcript for this turn.
        :arg metadata: Durable project metadata.
        :arg tier: Resolved audience tier.
        :arg estimation_text: Actor free-text estimation.
        :return: Critic feedback.
        :raises: Does not raise under normal operation.
        """
        system_prompt, user_message = render_critic_prompt(
            transcript=transcript,
            metadata=metadata,
            tier=tier.value,
            estimation_text=estimation_text,
        )
        try:
            result = self.llm_service.generate(system_prompt, user_message)
            feedback = _parse_feedback(result.estimation)
        except Exception as exc:  # noqa: BLE001 - degrade gracefully
            log.warning(
                "critic_failed_fallback_accept",
                error_type=type(exc).__name__,
                error=str(exc)[:200],
            )
            return CriticFeedback(verdict="accept", issues=[], confidence_in_review=0)

        log.info(
            "critic_completed",
            verdict=feedback.verdict,
            issue_count=len(feedback.issues),
            confidence=feedback.confidence_in_review,
        )
        return feedback


def _parse_feedback(raw: str) -> CriticFeedback:
    """Parse Critic JSON from model text (tolerates fenced blocks).

    :arg raw: Model output text.
    :return: Validated ``CriticFeedback``.
    :raises ValueError: If JSON cannot be parsed into the schema.
    """
    text = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            text = text[start : end + 1]
    payload = json.loads(text)
    return CriticFeedback.model_validate(payload)
