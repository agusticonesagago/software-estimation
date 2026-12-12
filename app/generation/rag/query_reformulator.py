"""Query understanding: turn a raw meeting transcript into a structured brief."""

from __future__ import annotations

import asyncio

import structlog

from app.config import get_settings
from app.foundation.llm.service import LLMService
from app.generation.rag.errors import ReformulationError
from app.generation.rag.json_parse import parse_model_json
from app.generation.rag.schemas import EstimationQuery

log = structlog.get_logger()

_SYSTEM_PROMPT = (
    "You are a software-delivery analyst. Extract a structured project brief from "
    "a raw, messy client meeting transcript. Capture ONLY what the client wants to "
    "build and the constraints that bound it; ignore small talk, anecdotes and "
    "digressions. Normalise everything to concise technical English regardless of "
    "the transcript language. Leave a field empty/unknown when the transcript gives "
    "no evidence for it — never invent technologies, sectors or regulations.\n"
    "Respond with a single JSON object matching this schema:\n"
    '{"function": str, "technologies": [str], "sector": str|null, '
    '"scale": "small"|"medium"|"large"|"unknown", "country": str|null, '
    '"regulations": [str], "constraints": [str]}'
)

_FALLBACK_SYSTEM_PROMPT = (
    "Rewrite the following client meeting transcript as a single short technical "
    "search query in English describing the software to build. One sentence, no "
    "preamble. Reply with plain text only."
)


async def reformulate_query(
    transcript: str,
    *,
    llm_service: LLMService | None = None,
) -> EstimationQuery:
    """Distill a transcript into a structured :class:`EstimationQuery`.

    :arg transcript: Raw free-text transcript of a client meeting.
    :arg llm_service: Optional injectible LLM wrapper (tests).
    :return: Structured brief (fallback path may only set ``function``).
    :raises ReformulationError: If both structured extraction and fallback fail.
    """
    from app.dependencies import get_llm_service

    settings = get_settings()
    service = llm_service or get_llm_service()
    model_override = settings.reformulation_model

    try:
        result = await asyncio.to_thread(
            service.generate,
            _SYSTEM_PROMPT,
            transcript,
            model_override=model_override,
        )
        return parse_model_json(result.estimation, EstimationQuery)
    except Exception as exc:  # noqa: BLE001 — degrade to a simpler rewrite.
        log.warning(
            "reformulation_fallback",
            reason="structured_extraction_failed",
            error_type=type(exc).__name__,
            error=str(exc)[:200],
        )

    try:
        result = await asyncio.to_thread(
            service.generate,
            _FALLBACK_SYSTEM_PROMPT,
            transcript,
            model_override=model_override,
        )
        rewritten = (result.estimation or "").strip()
        if not rewritten:
            raise ReformulationError("Fallback rewrite returned an empty query.")
        return EstimationQuery(function=rewritten)
    except ReformulationError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ReformulationError("Query reformulation failed.") from exc


def compose_search_text(query: EstimationQuery) -> str:
    """Compose the short technical string to embed from an :class:`EstimationQuery`.

    :arg query: Structured brief from reformulation.
    :return: Corpus-aligned search phrase with empty fields dropped.
    :raises: Does not raise under normal operation.
    """
    parts: list[str] = [query.function.strip()] if query.function.strip() else []

    if query.technologies:
        parts.append("with " + ", ".join(query.technologies))
    if query.sector:
        parts.append(f"for {query.sector}")
    if query.country:
        parts.append(f"in {query.country}")
    if query.regulations:
        parts.append(", ".join(query.regulations) + "-compliant")

    return " ".join(parts).strip()
