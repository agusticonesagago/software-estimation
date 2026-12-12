"""Prompt construction for grounded estimate generation."""

from __future__ import annotations

from app.foundation.prompts.loader import render_rag_estimate_prompt
from app.generation.rag.schemas import EstimationQuery


def build_system_prompt(*, version: str = "v1") -> str:
    """Return the grounding system prompt for the generator.

    :arg version: Jinja template version under ``rag_estimate/``.
    :return: System instructions including citation and insufficient-context rules.
    :raises ValueError: If the prompt version or templates are missing.
    """
    system, _user = render_rag_estimate_prompt(
        context_block="",
        structured_query=EstimationQuery(function=""),
        version=version,
    )
    return system


def build_user_message(
    context_block: str,
    structured_query: EstimationQuery,
    *,
    version: str = "v1",
) -> str:
    """Assemble the user turn: the structured brief plus the retrieved sources.

    :arg context_block: Assembled ``<source>`` XML block.
    :arg structured_query: Reformulated project brief.
    :arg version: Jinja template version under ``rag_estimate/``.
    :return: User message string for the generator.
    :raises ValueError: If the prompt version or templates are missing.
    """
    _system, user = render_rag_estimate_prompt(
        context_block=context_block,
        structured_query=structured_query,
        version=version,
    )
    return user


def build_estimate_prompts(
    context_block: str,
    structured_query: EstimationQuery,
    *,
    version: str = "v1",
) -> tuple[str, str]:
    """Render system and user prompts for a grounded estimate in one pass.

    Prefer this over calling :func:`build_system_prompt` and
    :func:`build_user_message` separately (avoids a double Jinja render).

    :arg context_block: Assembled ``<source>`` XML block.
    :arg structured_query: Reformulated project brief.
    :arg version: Jinja template version under ``rag_estimate/``.
    :return: ``(system_prompt, user_prompt)``.
    :raises ValueError: If the prompt version or templates are missing.
    """
    return render_rag_estimate_prompt(
        context_block=context_block,
        structured_query=structured_query,
        version=version,
    )
