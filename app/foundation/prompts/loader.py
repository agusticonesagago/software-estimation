"""Jinja2 loader for versioned estimation prompts."""

from __future__ import annotations

import hashlib
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined, TemplateNotFound

from app.logging_config import get_tracer_logger
from app.domain.schemas.estimation import EstimationRequest
from app.generation.conversation.models import ProjectMetadata

_PROMPTS_ROOT = Path(__file__).resolve().parent
_trace = get_tracer_logger()


def hash_rendered_prompt(system: str, user: str) -> str:
    """Compute a stable SHA-256 hex digest of the rendered prompt pair.

    :arg system: Rendered system prompt.
    :arg user: Rendered user prompt.
    :return: Full SHA-256 hex digest of ``system`` + delimiter + ``user``.
    :raises: Does not raise under normal operation.
    """
    payload = f"{system}\n<<<PROMPT_SPLIT>>>\n{user}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def render_estimation_prompt(
    request: EstimationRequest,
    version: str = "v1",
    project_metadata: ProjectMetadata | None = None,
) -> tuple[str, str]:
    """Render system and user prompts for an estimation request.

    Templates live under ``app/foundation/prompts/estimation/<version>/``. Changing
    ``version`` switches the template set without touching call sites.
    Each successful render logs ``prompt.rendered`` with version and content hash
    via structlog. ``project_metadata`` is injected into the system prompt as
    ``<project_metadata>`` (empty on the first session turn).

    :arg request: Validated typed estimation request.
    :arg version: Prompt template version directory name (for example ``v1``).
    :arg project_metadata: Durable session facts; defaults to an empty model.
    :return: ``(system_prompt, user_prompt)`` ready for the LLM.
    :raises ValueError: If ``version`` is unknown or a required template is missing.
    :raises jinja2.UndefinedError: If a template references an unknown variable.
    """
    version_dir = _PROMPTS_ROOT / "estimation" / version
    if not version_dir.is_dir():
        raise ValueError(f"Unknown prompt version: {version}")

    env = Environment(
        loader=FileSystemLoader(str(version_dir)),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        autoescape=False,
    )
    metadata = project_metadata or ProjectMetadata()
    context = {
        "description": request.description,
        "project_type": request.project_type.value,
        "detail_level": request.detail_level.value,
        "output_format": request.output_format.value,
        "reference_projects": (
            [project.model_dump() for project in request.reference_projects]
            if request.reference_projects
            else None
        ),
        "project_metadata": metadata,
    }
    try:
        system = env.get_template("system.j2").render(**context).strip()
        user = env.get_template("user.j2").render(**context).strip()
    except TemplateNotFound as exc:
        raise ValueError(
            f"Missing prompt template for version {version}: {exc.name}"
        ) from exc

    prompt_hash = hash_rendered_prompt(system, user)
    _trace.info(
        "prompt.rendered",
        prompt_version=version,
        prompt_hash=prompt_hash,
        system_chars=len(system),
        user_chars=len(user),
    )

    return system, user


def render_conversation_summary_prompt(
    *,
    previous_summary: str | None,
    evicted: list[object],
    version: str = "v1",
) -> tuple[str, str]:
    """Render prompts used by the cumulative conversation summarizer.

    :arg previous_summary: Prior rolling summary text, if any.
    :arg evicted: Message-like objects with ``role`` and ``content``.
    :arg version: Template directory under ``conversation_summary/``.
    :return: ``(system_prompt, user_prompt)``.
    :raises ValueError: If the version directory or templates are missing.
    """
    version_dir = _PROMPTS_ROOT / "conversation_summary" / version
    if not version_dir.is_dir():
        raise ValueError(f"Unknown conversation_summary version: {version}")

    env = Environment(
        loader=FileSystemLoader(str(version_dir)),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        autoescape=False,
    )
    context = {
        "previous_summary": previous_summary or "",
        "evicted": evicted,
    }
    try:
        system = env.get_template("system.j2").render(**context).strip()
        user = env.get_template("user.j2").render(**context).strip()
    except TemplateNotFound as exc:
        raise ValueError(
            f"Missing conversation_summary template for version {version}: {exc.name}"
        ) from exc
    return system, user


def render_critic_prompt(
    *,
    transcript: str,
    metadata: ProjectMetadata,
    tier: str,
    estimation_text: str,
    version: str = "v1",
) -> tuple[str, str]:
    """Render Critic system/user prompts for free-text audit.

    :arg transcript: Original user transcript.
    :arg metadata: Durable project metadata.
    :arg tier: Resolved audience tier value.
    :arg estimation_text: Actor estimation under review.
    :arg version: Critic template version directory.
    :return: ``(system_prompt, user_prompt)``.
    :raises ValueError: If templates are missing.
    """
    version_dir = _PROMPTS_ROOT / "critic" / version
    if not version_dir.is_dir():
        raise ValueError(f"Unknown critic prompt version: {version}")
    env = Environment(
        loader=FileSystemLoader(str(version_dir)),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        autoescape=False,
    )
    context = {
        "transcript": transcript,
        "metadata": metadata,
        "tier": tier,
        "estimation_text": estimation_text,
    }
    try:
        system = env.get_template("system.j2").render(**context).strip()
        user = env.get_template("user.j2").render(**context).strip()
    except TemplateNotFound as exc:
        raise ValueError(
            f"Missing critic template for version {version}: {exc.name}"
        ) from exc
    return system, user


def _jinja_env(use_case: str, version: str) -> Environment:
    """Build a StrictUndefined Jinja environment for a prompt use-case version.

    :arg use_case: Directory under ``app/foundation/prompts/``.
    :arg version: Version subdirectory (for example ``v1``).
    :return: Configured Jinja ``Environment``.
    :raises ValueError: If the version directory does not exist.
    """
    version_dir = _PROMPTS_ROOT / use_case / version
    if not version_dir.is_dir():
        raise ValueError(f"Unknown {use_case} prompt version: {version}")
    return Environment(
        loader=FileSystemLoader(str(version_dir)),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        autoescape=False,
    )


def render_rag_estimate_prompt(
    *,
    context_block: str,
    structured_query: object,
    version: str = "v1",
) -> tuple[str, str]:
    """Render grounded RAG estimate system/user prompts.

    Templates live under ``app/foundation/prompts/rag_estimate/<version>/``.

    :arg context_block: Assembled ``<source>`` XML block from retrieval.
    :arg structured_query: Reformulated :class:`~app.generation.rag.schemas.EstimationQuery`.
    :arg version: Template directory name.
    :return: ``(system_prompt, user_prompt)``.
    :raises ValueError: If the version or templates are missing.
    """
    env = _jinja_env("rag_estimate", version)
    context = {
        "context_block": context_block,
        "structured_query": structured_query,
    }
    try:
        system = env.get_template("system.j2").render(**context).strip()
        user = env.get_template("user.j2").render(**context).strip()
    except TemplateNotFound as exc:
        raise ValueError(
            f"Missing rag_estimate template for version {version}: {exc.name}"
        ) from exc

    prompt_hash = hash_rendered_prompt(system, user)
    _trace.info(
        "prompt.rendered",
        prompt_version=f"rag_estimate/{version}",
        prompt_hash=prompt_hash,
        system_chars=len(system),
        user_chars=len(user),
    )
    return system, user


def render_rag_reformulation_prompt(
    *,
    transcript: str,
    version: str = "v1",
) -> tuple[str, str]:
    """Render structured query-reformulation prompts.

    :arg transcript: Raw client meeting transcript.
    :arg version: Template directory under ``rag_reformulation/``.
    :return: ``(system_prompt, user_prompt)``.
    :raises ValueError: If the version or templates are missing.
    """
    env = _jinja_env("rag_reformulation", version)
    context = {"transcript": transcript}
    try:
        system = env.get_template("system.j2").render(**context).strip()
        user = env.get_template("user.j2").render(**context).strip()
    except TemplateNotFound as exc:
        raise ValueError(
            f"Missing rag_reformulation template for version {version}: {exc.name}"
        ) from exc
    return system, user


def render_rag_reformulation_fallback_prompt(
    *,
    transcript: str,
    version: str = "v1",
) -> tuple[str, str]:
    """Render the plain-text fallback reformulation prompts.

    :arg transcript: Raw client meeting transcript.
    :arg version: Template directory under ``rag_reformulation/``.
    :return: ``(system_prompt, user_prompt)``.
    :raises ValueError: If the version or templates are missing.
    """
    env = _jinja_env("rag_reformulation", version)
    context = {"transcript": transcript}
    try:
        system = env.get_template("fallback_system.j2").render(**context).strip()
        user = env.get_template("user.j2").render(**context).strip()
    except TemplateNotFound as exc:
        raise ValueError(
            f"Missing rag_reformulation fallback template for version {version}: "
            f"{exc.name}"
        ) from exc
    return system, user
