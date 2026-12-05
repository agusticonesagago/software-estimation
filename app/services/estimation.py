"""Pipeline orchestrator for one-shot and conversational estimates.

Routers stay thin: HTTP validation, logging, and error mapping. Prompt
render + LLM (+ session memory updates) live here.
"""

from __future__ import annotations

from app.attachments.extractor import UploadedAttachment
from app.prompts.loader import render_estimation_prompt
from app.schemas.estimation import (
    DetailLevel,
    EstimationRequest,
    EstimationResponse,
    OutputFormat,
    ProjectType,
)
from app.schemas.llm import LLMResult
from app.services.llm_service import LLMService, generate_estimation
from app.sessions.metadata_extractor import merge_project_metadata
from app.sessions.models import ProjectMetadata, Session


class EstimationService:
    """Compose prompts + LLM (+ conversation) for estimation use cases.

    :ivar llm_service: Provider wrapper used for message-based calls.
    :ivar default_prompt_version: Fallback Jinja template version.
    """

    def __init__(
        self,
        *,
        llm_service: LLMService | None = None,
        default_prompt_version: str = "v1",
    ) -> None:
        """Wire collaborators for one-shot and conversational estimates.

        :arg llm_service: Optional pre-built LLM wrapper (tests / DI).
        :arg default_prompt_version: Prompt directory used when callers omit one.
        :return: None.
        :raises: Does not raise under normal operation.
        """
        self.llm_service = llm_service or LLMService()
        self.default_prompt_version = default_prompt_version

    def estimate(
        self,
        request: EstimationRequest,
        *,
        prompt_version: str | None = None,
    ) -> tuple[EstimationResponse, LLMResult]:
        """Run the one-shot estimation pipeline.

        :arg request: Typed estimation request.
        :arg prompt_version: Jinja template version (``v1`` / ``v2``).
        :return: API response plus raw LLM result (tokens / cost).
        :raises Exception: Propagates prompt or provider failures to the caller.
        """
        version = prompt_version or self.default_prompt_version
        system, user = render_estimation_prompt(request, version=version)
        result = generate_estimation(system, user)
        response = EstimationResponse(text=result.estimation, prompt_version=version)
        return response, result

    def estimate_conversational(
        self,
        session: Session,
        *,
        transcript: str,
        prompt_version: str | None = None,
        attachments: list[UploadedAttachment] | None = None,
    ) -> tuple[str, LLMResult]:
        """Run one multi-turn estimate against an in-memory session.

        Updates ``session.metadata`` and appends the turn to the sliding
        history. Callers (HTTP layer) own logging and ``turn_observed``.

        :arg session: Mutable conversation session.
        :arg transcript: User transcript for this turn.
        :arg prompt_version: Jinja template version.
        :arg attachments: Optional Path-A uploads already validated.
        :return: Assistant estimation text and raw LLM result.
        :raises Exception: Propagates prompt or provider failures to the caller.
        """
        version = prompt_version or self.default_prompt_version
        uploaded = attachments or []
        request = EstimationRequest(
            description=transcript,
            project_type=ProjectType.WEB_SAAS,
            detail_level=DetailLevel.MEDIUM,
            output_format=OutputFormat.PHASES_TABLE,
        )

        def _render_system(metadata: ProjectMetadata) -> str:
            """Rebuild the system prompt from current durable metadata.

            :arg metadata: Session ``ProjectMetadata`` for ``<project_metadata>``.
            :return: Rendered system prompt text.
            :raises ValueError: If the prompt version/templates are invalid.
            """
            system_text, _user_text = render_estimation_prompt(
                request,
                version=version,
                project_metadata=metadata,
            )
            return system_text

        _system, user = render_estimation_prompt(
            request,
            version=version,
            project_metadata=session.metadata,
        )
        messages = session.history.to_messages_list(
            session.metadata,
            render_system=_render_system,
        )
        messages.append({"role": "user", "content": user})
        result = self.llm_service.generate_from_messages(
            messages,
            attachments=uploaded,
        )
        session.metadata = merge_project_metadata(
            session.metadata,
            transcript=transcript,
            estimation=result.estimation,
        )
        session.history.append_turn(user=transcript, assistant=result.estimation)
        return result.estimation, result
