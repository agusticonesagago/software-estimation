"""Recall-then-rerank retrieval pipeline (Session 10).

Four measurable configurations behind ``search_mode`` × ``rerank``:

* A — ``vector`` / no rerank
* B — ``hybrid`` / no rerank (dense + lexical fused with RRF)
* C — ``vector`` / rerank (recall ``recall_k`` → cross-encoder → ``rerank_top_n``)
* D — ``hybrid`` / rerank

Hybrid fusion uses positions only (RRF), never raw cosine vs BM25 scores.
"""

from __future__ import annotations

import asyncio
import time
from typing import Literal

import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.generation.rag.errors import RetrievalError
from app.generation.rag.retrieval.fusion import reciprocal_rank_fusion
from app.generation.rag.retrieval.reranker import CrossEncoderReranker
from app.generation.rag.retriever import search_filtered, search_lexical
from app.generation.rag.schemas import RetrievalResult, RetrievedChunk

log = structlog.get_logger()

SearchMode = Literal["vector", "hybrid"]


async def retrieve(
    session: AsyncSession,
    query_embedding: list[float],
    *,
    query_text: str,
    search_mode: SearchMode = "vector",
    rerank: bool = False,
    top_k: int | None = None,
    distance_threshold: float | None = None,
    sectors: list[str] | None = None,
    project_year_min: int | None = None,
    project_year_max: int | None = None,
    chunk_types: list[str] | None = None,
    recall_k: int | None = None,
    rerank_top_n: int | None = None,
    rrf_k: int | None = None,
    settings: Settings | None = None,
    reranker: CrossEncoderReranker | None = None,
) -> RetrievalResult:
    """Run vector or hybrid retrieval with optional cross-encoder rerank.

    :arg session: Async SQLAlchemy session.
    :arg query_embedding: Dense query vector.
    :arg query_text: Text for lexical branch and/or cross-encoder.
    :arg search_mode: ``vector`` or ``hybrid``.
    :arg rerank: When true, recall wide then keep ``rerank_top_n``.
    :arg top_k: Final size when not reranking.
    :arg distance_threshold: Vector relevance floor.
    :arg sectors: Optional sector filters.
    :arg project_year_min: Optional year lower bound.
    :arg project_year_max: Optional year upper bound.
    :arg chunk_types: Optional chunk type filters.
    :arg recall_k: Wide recall size (hybrid and/or rerank).
    :arg rerank_top_n: Keep this many after cross-encoder.
    :arg rrf_k: RRF smoothing constant.
    :arg settings: Optional settings override.
    :arg reranker: Optional injectible reranker (tests).
    :return: Ranked ``RetrievalResult`` (soft-fail when empty).
    :raises RetrievalError: If the vector/lexical store cannot be queried.
    :raises ValueError: If ``search_mode`` is not ``vector`` or ``hybrid``.
    """
    if search_mode not in ("vector", "hybrid"):
        raise ValueError(f"Unsupported search_mode: {search_mode!r}")

    cfg = settings or get_settings()
    resolved_top_k = top_k if top_k is not None else cfg.retrieval_top_k
    resolved_threshold = (
        distance_threshold
        if distance_threshold is not None
        else cfg.retrieval_distance_threshold
    )
    resolved_recall = recall_k if recall_k is not None else cfg.retrieval_recall_top_k
    resolved_rerank_n = (
        rerank_top_n if rerank_top_n is not None else cfg.rerank_top_n
    )
    resolved_rrf_k = rrf_k if rrf_k is not None else cfg.rrf_k

    wide = rerank or search_mode == "hybrid"
    vector_limit = resolved_recall if wide else resolved_top_k
    started = time.perf_counter()

    try:
        vector_chunks, candidates_evaluated = await search_filtered(
            session,
            query_embedding,
            top_k=vector_limit,
            distance_threshold=resolved_threshold,
            sectors=sectors,
            project_year_min=project_year_min,
            project_year_max=project_year_max,
            chunk_types=chunk_types,
        )
        lexical_chunks: list[RetrievedChunk] = []
        if search_mode == "hybrid":
            lexical_chunks = await search_lexical(
                session,
                query_text=query_text,
                top_k=resolved_recall,
                sectors=sectors,
                project_year_min=project_year_min,
                project_year_max=project_year_max,
                chunk_types=chunk_types,
            )
    except Exception as exc:  # noqa: BLE001 — DB/connection failure.
        log.error(
            "rag_hybrid_search_failed",
            error_type=type(exc).__name__,
            error=str(exc)[:200],
        )
        raise RetrievalError("Vector store query failed.") from exc

    candidates: dict[int, RetrievedChunk] = {}
    for chunk in vector_chunks:
        candidates[chunk.id] = chunk
    for chunk in lexical_chunks:
        candidates.setdefault(chunk.id, chunk)

    if search_mode == "hybrid":
        fused = reciprocal_rank_fusion(
            [
                [chunk.id for chunk in vector_chunks],
                [chunk.id for chunk in lexical_chunks],
            ],
            k=resolved_rrf_k,
        )
        ordered = [candidates[cid] for cid, _score in fused if cid in candidates]
    else:
        ordered = [candidates[chunk.id] for chunk in vector_chunks]

    if rerank and ordered:
        if reranker is None:
            from app.dependencies import get_reranker

            active = get_reranker()
        else:
            active = reranker
        recall_pool = ordered[:resolved_recall]
        final = await asyncio.to_thread(
            active.rerank,
            query_text,
            recall_pool,
            top_n=resolved_rerank_n,
        )
    else:
        final = ordered[:resolved_top_k]

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    log.info(
        "rag_retrieve_done",
        search_mode=search_mode,
        rerank=rerank,
        vector_hits=len(vector_chunks),
        lexical_hits=len(lexical_chunks),
        results=len(final),
        candidates_evaluated=candidates_evaluated,
        search_time_ms=elapsed_ms,
    )
    return RetrievalResult(
        chunks=final,
        low_confidence=not final,
        candidates_evaluated=candidates_evaluated,
    )
