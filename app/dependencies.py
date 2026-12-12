"""FastAPI dependency factories for shared singletons."""

from __future__ import annotations

from functools import lru_cache

import structlog
from openai import OpenAI

from app.generation.cag.semantic import EstimationSemanticCache
from app.config import get_settings
from app.generation.rag.chunker import JSONStructuralChunker
from app.generation.rag.embedder import OpenAIEmbedder
from app.generation.rag.idempotency import IdempotencyStore
from app.generation.rag.retrieval.reranker import CrossEncoderReranker
from app.generation.cag.cache import EstimationCache
from app.generation.cag.estimation import EstimationService
from app.foundation.llm.service import LLMService
from app.generation.conversation.store import SessionStore, session_store

log = structlog.get_logger()


@lru_cache
def get_llm_service() -> LLMService:
    """Return the process-wide LLM wrapper.

    :return: Configured ``LLMService``.
    :raises: Does not raise under normal operation.
    """
    return LLMService(get_settings())


@lru_cache
def get_exact_cache() -> EstimationCache:
    """Return the exact-match estimation cache.

    :return: Redis-backed or in-memory ``EstimationCache``.
    :raises: Does not raise under normal operation.
    """
    settings = get_settings()
    return EstimationCache.from_url(settings.redis_url, ttl=settings.cache_ttl)


@lru_cache
def get_openai_client() -> OpenAI | None:
    """Return an OpenAI client for embeddings when a key is configured.

    :return: ``OpenAI`` client or ``None``.
    :raises: Does not raise under normal operation.
    """
    settings = get_settings()
    if not settings.openai_api_key:
        return None
    return OpenAI(api_key=settings.openai_api_key)


@lru_cache
def get_semantic_cache() -> EstimationSemanticCache | None:
    """Return the semantic cache when OpenAI embeddings are available.

    :return: Semantic cache or ``None`` when disabled.
    :raises: Does not raise under normal operation.
    """
    settings = get_settings()
    if settings.app_env == "test":
        log.info("semantic_cache_disabled", reason="test_env")
        return None
    client = get_openai_client()
    if client is None:
        log.warning("semantic_cache_disabled", reason="no_openai_key")
        return None
    return EstimationSemanticCache(
        openai_client=client,
        embedding_model=settings.embedding_model,
        threshold=settings.semantic_cache_threshold,
        log_only=settings.semantic_cache_log_only,
    )


@lru_cache
def get_chunker() -> JSONStructuralChunker:
    """Return the structural JSON budget chunker.

    :return: Stateless ``JSONStructuralChunker``.
    :raises: Does not raise under normal operation.
    """
    return JSONStructuralChunker()


@lru_cache
def get_embedder() -> OpenAIEmbedder | None:
    """Return the OpenAI embedder when an API key is configured.

    :return: ``OpenAIEmbedder`` or ``None`` when no OpenAI key is set.
    :raises: Does not raise under normal operation.
    """
    settings = get_settings()
    if not settings.openai_api_key:
        log.warning("embedder_disabled", reason="no_openai_key")
        return None
    return OpenAIEmbedder(
        api_key=settings.openai_api_key,
        model=settings.embedding_model,
    )


@lru_cache
def get_estimation_service() -> EstimationService:
    """Return the estimation conductor.

    :return: ``EstimationService`` wired with LLM + caches.
    :raises: Does not raise under normal operation.
    """
    settings = get_settings()
    # Skip live Moderation API in tests (placeholder key); regex layers still run.
    openai_client = None if settings.app_env == "test" else get_openai_client()
    return EstimationService(
        llm_service=get_llm_service(),
        exact_cache=get_exact_cache(),
        semantic_cache=get_semantic_cache(),
        openai_client=openai_client,
    )


def get_session_store() -> SessionStore:
    """Return the in-process conversational session store.

    :return: Shared ``SessionStore`` singleton.
    :raises: Does not raise under normal operation.
    """
    return session_store


@lru_cache
def get_idempotency_store() -> IdempotencyStore:
    """Return the estimate idempotency cache (Redis or in-memory).

    :return: Process-wide ``IdempotencyStore``.
    :raises: Does not raise under normal operation.
    """
    return IdempotencyStore.from_settings(get_settings())


@lru_cache
def get_reranker() -> CrossEncoderReranker:
    """Return the lazily-loaded cross-encoder reranker singleton.

    :return: ``CrossEncoderReranker`` bound to ``Settings.reranker_model``.
    :raises: Does not raise under normal operation (weights load on first use).
    """
    return CrossEncoderReranker.from_settings()
