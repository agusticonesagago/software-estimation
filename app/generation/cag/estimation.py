"""Pipeline orchestrator for one-shot and conversational estimates."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from app.foundation.attachments.extractor import UploadedAttachment
from app.generation.cag.semantic import EstimationSemanticCache
from app.config import get_settings
from app.foundation.guardrails.input import check_input
from app.foundation.guardrails.output import enforce_estimation_text
from app.logging_config import get_tracer_logger
from app.foundation.prompts.loader import render_estimation_prompt
from app.domain.schemas.acb import BossTrace
from app.domain.schemas.critic import CriticFeedback
from app.domain.schemas.estimation import (
    DetailLevel,
    EstimationRequest,
    EstimationResponse,
    OutputFormat,
    ProjectType,
)
from app.domain.schemas.llm import LLMResult
from app.domain.schemas.session import TurnObserved
from app.generation.agentic.boss import Boss
from app.generation.cag.cache import EstimationCache
from app.generation.agentic.critic import Critic
from app.foundation.llm.service import LLMService, generate_estimation
from app.generation.conversation.compression import apply_compression
from app.generation.conversation.metadata_extractor import merge_project_metadata
from app.generation.conversation.models import ProjectMetadata, Session
from app.generation.conversation.tier_resolver import Tier, resolve_tier

_trace = get_tracer_logger()


class EstimationService:
    """Compose prompts + LLM (+ caches / compression / optional ACB)."""

    def __init__(
        self,
        *,
        llm_service: LLMService | None = None,
        exact_cache: EstimationCache | None = None,
        semantic_cache: EstimationSemanticCache | None = None,
        openai_client: Any | None = None,
        default_prompt_version: str = "v1",
        use_llm_summarizer: bool | None = None,
    ) -> None:
        """Wire collaborators for estimation pipelines.

        :arg llm_service: Optional pre-built LLM wrapper.
        :arg exact_cache: Exact-match cache (defaults to in-memory).
        :arg semantic_cache: Optional semantic cache.
        :arg openai_client: Optional OpenAI client for moderation guardrails.
        :arg default_prompt_version: Fallback Jinja template version.
        :arg use_llm_summarizer: Override summarizer LLM usage.
        :return: None.
        :raises: Does not raise under normal operation.
        """
        settings = get_settings()
        self.llm_service = llm_service or LLMService()
        self.exact_cache = exact_cache or EstimationCache()
        self.semantic_cache = semantic_cache
        self.openai_client = openai_client
        self.default_prompt_version = default_prompt_version
        self.use_llm_summarizer = (
            settings.compression_use_llm_summarizer
            if use_llm_summarizer is None
            else use_llm_summarizer
        )
        self.anchor_detection_mode = settings.anchor_detection_mode
        self.boss_max_iterations = settings.boss_max_iterations
        self.input_guardrails_enabled = settings.input_guardrails_enabled
        self.output_guardrails_enabled = settings.output_guardrails_enabled

    def estimate(
        self,
        request: EstimationRequest,
        *,
        prompt_version: str | None = None,
    ) -> tuple[EstimationResponse, LLMResult]:
        """Run the one-shot estimation pipeline with exact then semantic cache.

        :arg request: Typed estimation request.
        :arg prompt_version: Jinja template version.
        :return: API response plus raw LLM result (synthetic on cache hit).
        :raises InputGuardrailViolation: When input guardrails reject the text.
        :raises OutputGuardrailViolation: When the model returns empty text.
        :raises Exception: Propagates prompt or provider failures.
        """
        self._run_input_guardrails(request.description)
        version = prompt_version or self.default_prompt_version
        system, user = render_estimation_prompt(request, version=version)
        settings = get_settings()
        model = settings.resolved_model
        cache_key = EstimationCache.make_key(
            system_prompt=system,
            user_message=user,
            model=model,
            prompt_version=version,
        )
        cached = self.exact_cache.get(cache_key)
        if cached and isinstance(cached.get("text"), str):
            text = self._run_output_guardrails(cached["text"])
            result = LLMResult(
                estimation=text,
                provider=str(cached.get("provider", "cache")),
                model=str(cached.get("model", model)),
                prompt_tokens=0,
                completion_tokens=0,
                latency_ms=0.0,
                cost_usd=0.0,
            )
            response = EstimationResponse(
                text=text,
                prompt_version=version,
                cached=True,
                cache_hit_kind="exact",
            )
            return response, result

        if self.semantic_cache is not None:
            semantic_text = self.semantic_cache.lookup(request, version)
            if semantic_text is not None:
                text = self._run_output_guardrails(semantic_text)
                result = LLMResult(
                    estimation=text,
                    provider="cache",
                    model=model,
                    prompt_tokens=0,
                    completion_tokens=0,
                    latency_ms=0.0,
                    cost_usd=0.0,
                )
                response = EstimationResponse(
                    text=text,
                    prompt_version=version,
                    cached=True,
                    cache_hit_kind="semantic",
                )
                return response, result

        result = generate_estimation(system, user)
        text = self._run_output_guardrails(result.estimation)
        result = replace(result, estimation=text)
        self.exact_cache.set(
            cache_key,
            {
                "text": text,
                "provider": result.provider,
                "model": result.model,
            },
        )
        if self.semantic_cache is not None:
            self.semantic_cache.store(request, text, version)
        response = EstimationResponse(
            text=text,
            prompt_version=version,
            cached=False,
            cache_hit_kind="none",
        )
        return response, result

    def estimate_conversational(
        self,
        session: Session,
        *,
        transcript: str,
        prompt_version: str | None = None,
        attachments: list[UploadedAttachment] | None = None,
        attachment_bytes: int = 0,
        tier: Tier | None = None,
    ) -> tuple[str, LLMResult, TurnObserved]:
        """Run one multi-turn estimate (no exact/semantic cache by design).

        :arg session: Mutable conversation session.
        :arg transcript: User transcript (may already include Path B text).
        :arg prompt_version: Jinja template version.
        :arg attachments: Optional Path-A uploads (usually empty on Path B).
        :arg attachment_bytes: Sum of raw attachment sizes / extracted chars.
        :arg tier: Optional explicit tier override.
        :return: Estimation text, LLM result, and ``TurnObserved``.
        :raises InputGuardrailViolation: When input guardrails reject the text.
        :raises OutputGuardrailViolation: When the model returns empty text.
        :raises Exception: Propagates prompt or provider failures.
        """
        self._run_input_guardrails(transcript)
        version = prompt_version or self.default_prompt_version
        uploaded = attachments or []
        resolved_tier, rule = resolve_tier(
            transcript=transcript,
            metadata=session.metadata,
            override=tier,
        )
        session.last_resolved_tier = resolved_tier.value
        session.last_tier_rule = rule

        request = EstimationRequest(
            description=_clip_description(transcript),
            project_type=ProjectType.WEB_SAAS,
            detail_level=DetailLevel.MEDIUM,
            output_format=OutputFormat.PHASES_TABLE,
        )

        def _render_system(metadata: ProjectMetadata) -> str:
            """Rebuild system prompt from metadata plus audience tier.

            :arg metadata: Session project metadata.
            :return: System prompt text.
            :raises ValueError: If templates are invalid.
            """
            system_text, _user_text = render_estimation_prompt(
                request,
                version=version,
                project_metadata=metadata,
            )
            return (
                system_text
                + "\n\n<audience>\n"
                + f"Resolved tier: {resolved_tier.value} (rule: {rule}).\n"
                + "Frame the estimate for this audience.\n"
                + "</audience>"
            )

        _system, user = render_estimation_prompt(
            request,
            version=version,
            project_metadata=session.metadata,
        )
        messages = session.history.to_messages_list(
            session.metadata,
            render_system=_render_system,
        )
        messages.append(
            {
                "role": "user",
                "content": f"<full_transcript>\n{transcript}\n</full_transcript>\n\n{user}",
            }
        )
        result = self.llm_service.generate_from_messages(
            messages,
            attachments=uploaded,
        )
        result = replace(
            result,
            estimation=self._run_output_guardrails(result.estimation),
        )
        session.metadata = merge_project_metadata(
            session.metadata,
            transcript=transcript,
            estimation=result.estimation,
        )
        session.history.append_turn(user=transcript, assistant=result.estimation)
        logical_turn = max(1, session.turn_index + 1)
        apply_compression(
            session.history,
            llm_service=self.llm_service,
            anchor_detection_mode=self.anchor_detection_mode,  # type: ignore[arg-type]
            use_llm_summarizer=self.use_llm_summarizer,
        )
        observation = TurnObserved(
            turn_index=logical_turn,
            session_id=session.session_id,
            enriched_transcript_chars=len(transcript) + max(0, attachment_bytes),
            attachments_total_chars=attachment_bytes,
            messages_in_window=len(session.history.to_messages_list()),
            anchors_count=len(session.history.anchors),
            summary_chars=len(session.history.summary or ""),
            tokens_in=result.prompt_tokens,
            tokens_out=result.completion_tokens,
            cost_usd=result.cost_usd,
            latency_ms=result.latency_ms,
            cache_hit_kind="none",
            last_resolved_tier=session.last_resolved_tier,
        )
        session.turn_index = logical_turn
        session.last_turn_observed = observation.model_dump()
        _trace.info("turn_observed", **observation.model_dump())
        return result.estimation, result, observation

    def estimate_with_acb(
        self,
        session: Session,
        *,
        transcript: str,
        prompt_version: str | None = None,
        attachment_bytes: int = 0,
        tier: Tier | None = None,
    ) -> tuple[str, LLMResult, TurnObserved, BossTrace]:
        """Conversational estimate through Actor-Critic-Boss.

        :arg session: Mutable conversation session.
        :arg transcript: Enriched user transcript.
        :arg prompt_version: Jinja template version.
        :arg attachment_bytes: Attachment char/byte accounting for observation.
        :arg tier: Optional tier override.
        :return: Final text, last LLM result, observation, boss trace.
        :raises InputGuardrailViolation: When input guardrails reject the text.
        :raises OutputGuardrailViolation: When a draft/final text is empty.
        :raises Exception: Propagates actor failures.
        """
        self._run_input_guardrails(transcript)
        critic = Critic(llm_service=self.llm_service)
        boss = Boss(max_iterations=self.boss_max_iterations)
        last_result: LLMResult | None = None

        def actor(feedback: CriticFeedback | None) -> str:
            """Produce (or revise) an actor draft.

            :arg feedback: Prior critic feedback when iterating.
            :return: Free-text estimation.
            :raises Exception: Propagates LLM failures.
            """
            nonlocal last_result
            draft_transcript = transcript
            if feedback is not None and feedback.issues:
                notes = "; ".join(
                    f"{issue.category}: {issue.description}" for issue in feedback.issues[:5]
                )
                draft_transcript = (
                    f"{transcript}\n\n[Critic feedback to address: {notes}]"
                )
            # Reuse conversational pipeline pieces without double-appending:
            # call LLM + metadata only; history append happens once after Boss.
            text, result, _obs = self._actor_draft(
                session,
                transcript=draft_transcript,
                prompt_version=prompt_version,
                tier=tier,
            )
            last_result = result
            return text

        def critic_fn(estimation_text: str) -> CriticFeedback:
            """Review an actor draft.

            :arg estimation_text: Draft estimation.
            :return: Critic feedback.
            :raises: Does not raise under normal operation.
            """
            resolved = Tier(session.last_resolved_tier or Tier.DEFAULT.value)
            return critic.review(
                transcript=transcript,
                metadata=session.metadata,
                tier=resolved,
                estimation_text=estimation_text,
            )

        final_text, trace = boss.run(actor=actor, critic=critic_fn)
        assert last_result is not None
        final_text = self._run_output_guardrails(final_text)
        last_result = replace(last_result, estimation=final_text)
        # Persist a single turn with the Boss-approved text.
        session.metadata = merge_project_metadata(
            session.metadata,
            transcript=transcript,
            estimation=final_text,
        )
        session.history.append_turn(user=transcript, assistant=final_text)
        logical_turn = max(1, session.turn_index + 1)
        apply_compression(
            session.history,
            llm_service=self.llm_service,
            anchor_detection_mode=self.anchor_detection_mode,  # type: ignore[arg-type]
            use_llm_summarizer=self.use_llm_summarizer,
        )
        observation = TurnObserved(
            turn_index=logical_turn,
            session_id=session.session_id,
            enriched_transcript_chars=len(transcript) + max(0, attachment_bytes),
            attachments_total_chars=attachment_bytes,
            messages_in_window=len(session.history.to_messages_list()),
            anchors_count=len(session.history.anchors),
            summary_chars=len(session.history.summary or ""),
            tokens_in=last_result.prompt_tokens,
            tokens_out=last_result.completion_tokens,
            cost_usd=last_result.cost_usd,
            latency_ms=last_result.latency_ms,
            cache_hit_kind="none",
            last_resolved_tier=session.last_resolved_tier,
        )
        session.turn_index = logical_turn
        session.last_turn_observed = observation.model_dump()
        _trace.info("turn_observed", **observation.model_dump())
        return final_text, last_result, observation, trace

    def _actor_draft(
        self,
        session: Session,
        *,
        transcript: str,
        prompt_version: str | None,
        tier: Tier | None,
    ) -> tuple[str, LLMResult, None]:
        """Generate an actor draft without mutating history.

        :arg session: Active session (metadata/tier may update).
        :arg transcript: Transcript for this actor call.
        :arg prompt_version: Prompt version.
        :arg tier: Optional tier override.
        :return: Draft text, LLM result, unused placeholder.
        :raises Exception: Propagates LLM failures.
        """
        version = prompt_version or self.default_prompt_version
        resolved_tier, rule = resolve_tier(
            transcript=transcript,
            metadata=session.metadata,
            override=tier,
        )
        session.last_resolved_tier = resolved_tier.value
        session.last_tier_rule = rule
        request = EstimationRequest(
            description=_clip_description(transcript),
            project_type=ProjectType.WEB_SAAS,
            detail_level=DetailLevel.MEDIUM,
            output_format=OutputFormat.PHASES_TABLE,
        )

        def _render_system(metadata: ProjectMetadata) -> str:
            """Build system prompt for the actor draft.

            :arg metadata: Project metadata.
            :return: System prompt.
            :raises ValueError: If templates are invalid.
            """
            system_text, _ = render_estimation_prompt(
                request,
                version=version,
                project_metadata=metadata,
            )
            return (
                system_text
                + "\n\n<audience>\n"
                + f"Resolved tier: {resolved_tier.value} (rule: {rule}).\n"
                + "</audience>"
            )

        _system, user = render_estimation_prompt(
            request,
            version=version,
            project_metadata=session.metadata,
        )
        messages = session.history.to_messages_list(
            session.metadata,
            render_system=_render_system,
        )
        messages.append(
            {
                "role": "user",
                "content": f"<full_transcript>\n{transcript}\n</full_transcript>\n\n{user}",
            }
        )
        result = self.llm_service.generate_from_messages(messages)
        text = self._run_output_guardrails(result.estimation)
        result = replace(result, estimation=text)
        return text, result, None

    def _run_input_guardrails(self, text: str) -> None:
        """Apply configured input guardrails to user text.

        :arg text: Description or transcript.
        :return: None.
        :raises InputGuardrailViolation: When a layer rejects the text.
        """
        if not self.input_guardrails_enabled:
            return
        check_input(text, openai_client=self.openai_client)

    def _run_output_guardrails(self, text: str) -> str:
        """Apply configured output guardrails to model text.

        :arg text: Estimation body.
        :return: Cleaned estimation text (or original when disabled).
        :raises OutputGuardrailViolation: When the text is empty.
        """
        if not self.output_guardrails_enabled:
            return text
        return enforce_estimation_text(text)


def _clip_description(transcript: str) -> str:
    """Fit a possibly long Path-B transcript into ``EstimationRequest`` bounds.

    :arg transcript: Full transcript text.
    :return: Clipped description for schema validation.
    :raises: Does not raise under normal operation.
    """
    text = transcript.strip()
    if len(text) < 20:
        text = (text + " " + "x" * 20).strip()
    return text[:2000]
