"""End-to-end RAG estimation orchestrator (Session 09 prerequisite)."""

from __future__ import annotations

import asyncio
from typing import Literal
from uuid import uuid4

import structlog
import tiktoken

from app.config import get_settings
from app.foundation.llm.service import LLMService
from app.foundation.persistence.session import get_session_factory
from app.generation.rag.context_assembler import (
    build_context_block,
    truncate_to_token_budget,
)
from app.generation.rag.errors import GenerationError, MalformedEstimateError
from app.generation.rag.idempotency import IdempotencyStore
from app.generation.rag.json_parse import parse_model_json
from app.generation.rag.observability import log_stage
from app.generation.rag.prompt_builder import build_estimate_prompts
from app.generation.rag.query_reformulator import compose_search_text, reformulate_query
from app.generation.rag.retrieval.pipeline import retrieve
from app.generation.rag.schemas import ClientSector, Estimate, EstimationQuery
from app.generation.rag.validation import check_coherence, validate_citations

log = structlog.get_logger()

_KNOWN_SECTORS = {sector.value for sector in ClientSector}
_SECTOR_ALIASES = {
    "ecommerce": "e-commerce",
    "e commerce": "e-commerce",
    "e-commerce": "e-commerce",
}


def _normalize_sector(raw: str | None) -> str | None:
    """Map a free-text sector to a known ``ClientSector`` value when possible.

    :arg raw: Sector string from reformulation.
    :return: Canonical sector value or ``None`` when unknown.
    :raises: Does not raise under normal operation.
    """
    if not raw:
        return None
    key = raw.lower().strip()
    aliased = _SECTOR_ALIASES.get(key, key)
    return aliased if aliased in _KNOWN_SECTORS else None


def _insufficient(explanation: str) -> Estimate:
    """Build the canonical insufficient-context estimate (no numbers).

    :arg explanation: Human-readable reason for soft-fail.
    :return: Estimate with ``confidence='insufficient'``.
    :raises: Does not raise under normal operation.
    """
    return Estimate(
        total_engineer_days=None,
        duration_weeks=None,
        confidence="insufficient",
        reasoning="Retrieval did not surface enough relevant historical budgets.",
        insufficient_context_explanation=explanation,
    )


def _current_request_id() -> str:
    """Reuse the HTTP request id bound by middleware, or mint one.

    :return: Request correlation id.
    :raises: Does not raise under normal operation.
    """
    bound = structlog.contextvars.get_contextvars().get("request_id")
    return bound or str(uuid4())


def get_token_encoder():
    """Return the ``cl100k_base`` tiktoken encoder for context budgeting.

    :return: Tiktoken encoding instance.
    :raises: Propagates tiktoken load errors.
    """
    return tiktoken.get_encoding("cl100k_base")


async def generate_estimate(
    context_block: str,
    structured_query: EstimationQuery,
    *,
    llm_service: LLMService | None = None,
    feedback: str | None = None,
) -> Estimate:
    """Generate a grounded :class:`Estimate` from an assembled context block.

    :arg context_block: The ``<source>`` XML block from the context assembler.
    :arg structured_query: The reformulated project brief.
    :arg llm_service: Optional injectible LLM wrapper (tests).
    :arg feedback: Optional correction note appended for retries.
    :return: Validated estimate as returned by the model.
    :raises GenerationError: If the LLM call fails irrecoverably.
    """
    from app.dependencies import get_llm_service

    settings = get_settings()
    service = llm_service or get_llm_service()
    system_prompt, user_message = build_estimate_prompts(
        context_block, structured_query
    )
    if feedback:
        user_message += f"\n\n<correction>\n{feedback}\n</correction>"

    try:
        result = await asyncio.to_thread(
            service.generate,
            system_prompt,
            user_message,
            model_override=settings.rag_generation_model,
        )
        return parse_model_json(result.estimation, Estimate)
    except Exception as exc:  # noqa: BLE001
        raise GenerationError("Grounded estimate generation failed.") from exc


async def estimate_from_transcript(
    transcript: str,
    *,
    idempotency_key: str | None = None,
    search_mode: Literal["vector", "hybrid"] | None = None,
    rerank: bool | None = None,
    llm_service: LLMService | None = None,
    idempotency_store: IdempotencyStore | None = None,
) -> Estimate:
    """Run the full transcript → grounded estimate pipeline.

    Steps: optional idempotency lookup → reformulate → embed → filtered
    retrieval (soft-fail short-circuits) → token-budget truncation → context
    assembly → generation → citation validation → coherence check.

    :arg transcript: Raw client meeting transcript.
    :arg idempotency_key: When set, repeated calls reuse the cached estimate.
    :arg search_mode: Override ``settings.retrieval_search_mode``.
    :arg rerank: Override ``settings.reranker_enabled`` for this request.
    :arg llm_service: Optional injectible LLM wrapper (tests).
    :arg idempotency_store: Optional injectible store (tests).
    :return: Grounded estimate (possibly ``confidence='insufficient'``).
    :raises ReformulationError: When query understanding fails.
    :raises RetrievalError: When the vector store cannot be queried.
    :raises GenerationError: When generation fails.
    :raises MalformedEstimateError: When coherence cannot be repaired.
    """
    from app.dependencies import get_embedder, get_idempotency_store

    settings = get_settings()
    request_id = _current_request_id()
    store = idempotency_store or get_idempotency_store()

    if idempotency_key:
        cached = await asyncio.to_thread(store.get, idempotency_key)
        if cached is not None:
            log.info(
                "idempotency_hit",
                request_id=request_id,
                idempotency_key=idempotency_key,
            )
            return cached

    with log_stage("reformulation", request_id):
        query = await reformulate_query(transcript, llm_service=llm_service)

    with log_stage("embedding", request_id):
        search_text = compose_search_text(query)
        embedder = get_embedder()
        if embedder is None:
            raise GenerationError("Embedding service is not available (no OpenAI key).")
        query_embedding = await asyncio.to_thread(embedder.embed_one, search_text)

    resolved_mode = search_mode or settings.retrieval_search_mode
    use_rerank = settings.reranker_enabled if rerank is None else rerank
    sector = _normalize_sector(query.sector)
    sectors = [sector] if sector else None
    with log_stage(
        "retrieval",
        request_id,
        sectors=sectors,
        search_mode=resolved_mode,
        rerank=use_rerank,
    ):
        session_factory = get_session_factory()
        async with session_factory() as session:
            retrieval = await retrieve(
                session,
                query_embedding,
                query_text=search_text,
                search_mode=resolved_mode,
                sectors=sectors,
                rerank=use_rerank,
                settings=settings,
            )

    if retrieval.low_confidence:
        log.info(
            "retrieval_soft_fail",
            request_id=request_id,
            candidates=retrieval.candidates_evaluated,
        )
        estimate = _insufficient(
            "No historical budgets crossed the relevance threshold for this project."
        )
        if idempotency_key:
            await asyncio.to_thread(store.set, idempotency_key, estimate)
        return estimate

    encoder = get_token_encoder()
    kept = truncate_to_token_budget(
        retrieval.chunks, settings.max_context_tokens, encoder
    )
    context_block = build_context_block(kept)

    with log_stage("generation", request_id, sources=len(kept)):
        estimate = await generate_estimate(
            context_block,
            structured_query=query,
            llm_service=llm_service,
        )

    fabricated = validate_citations(estimate, kept)
    if fabricated:
        feedback = (
            f"your previous response cited invalid source ids: {fabricated}. "
            "Only cite ids that appear in the <sources> block."
        )
        with log_stage("citation_retry", request_id, fabricated=fabricated):
            estimate = await generate_estimate(
                context_block,
                structured_query=query,
                llm_service=llm_service,
                feedback=feedback,
            )
        if validate_citations(estimate, kept):
            log.warning("citations_unrepaired", request_id=request_id)
            estimate = estimate.model_copy(update={"confidence": "low"})

    if not check_coherence(estimate):
        feedback = (
            'when confidence is "insufficient", total_engineer_days and '
            "duration_weeks must be null, modules must be empty and "
            "insufficient_context_explanation must be filled; otherwise provide "
            "the modules, tasks and numbers."
        )
        with log_stage("coherence_repair", request_id):
            estimate = await generate_estimate(
                context_block,
                structured_query=query,
                llm_service=llm_service,
                feedback=feedback,
            )
        if not check_coherence(estimate):
            raise MalformedEstimateError(
                "Estimate violates the insufficient-context coherence rule."
            )

    if idempotency_key:
        await asyncio.to_thread(store.set, idempotency_key, estimate)

    return estimate
