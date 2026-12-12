"""Metadata-filtered vector retrieval with optional cross-encoder rerank."""

from __future__ import annotations

import time

import structlog
from sqlalchemy import Integer, cast, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.foundation.persistence.models import ChunkRow
from app.generation.rag.errors import RetrievalError
from app.generation.rag.retrieval.reranker import CrossEncoderReranker
from app.generation.rag.schemas import RetrievalResult, RetrievedChunk

log = structlog.get_logger()


def _row_to_chunk(row) -> RetrievedChunk:
    """Map a SQLAlchemy search row to :class:`RetrievedChunk`.

    :arg row: Row with id/content/chunk_type/chunk_metadata/distance.
    :return: Schema chunk for the pipeline.
    :raises: Does not raise under normal operation.
    """
    meta = dict(row.chunk_metadata or {})
    year_raw = meta.get("year", 0)
    try:
        project_year = int(year_raw)
    except (TypeError, ValueError):
        project_year = 0
    budget_id = meta.get("budget_id")
    return RetrievedChunk(
        id=int(row.id),
        content=row.content,
        sector=str(meta.get("client_sector", "unknown")),
        project_year=project_year,
        chunk_type=row.chunk_type,
        distance=float(row.distance),
        budget_id=str(budget_id) if budget_id is not None else None,
    )


async def search_filtered(
    session: AsyncSession,
    query_embedding: list[float],
    *,
    top_k: int = 10,
    distance_threshold: float = 0.6,
    sectors: list[str] | None = None,
    project_year_min: int | None = None,
    project_year_max: int | None = None,
    chunk_types: list[str] | None = None,
    recall_k: int | None = None,
) -> tuple[list[RetrievedChunk], int]:
    """Run filtered k-NN over ``chunks`` and return thresholded hits.

    Fetches up to ``recall_k or top_k`` nearest neighbours (after filters),
    then keeps those with ``distance <= distance_threshold``, truncated to
    ``top_k``.

    :arg session: Async SQLAlchemy session.
    :arg query_embedding: Dense query vector (same model as ingest).
    :arg top_k: Max chunks to keep after the distance threshold.
    :arg distance_threshold: Cosine distance ceiling (lower = closer).
    :arg sectors: Optional ``client_sector`` allowlist.
    :arg project_year_min: Inclusive year lower bound from chunk metadata.
    :arg project_year_max: Inclusive year upper bound from chunk metadata.
    :arg chunk_types: Optional ``chunk_type`` allowlist.
    :arg recall_k: Optional wider recall before threshold / rerank.
    :return: ``(chunks ascending by distance, candidates_evaluated)``.
    :raises Exception: Propagates database errors to the caller.
    """
    fetch_k = max(top_k, recall_k or top_k)
    distance_expr = ChunkRow.embedding.cosine_distance(query_embedding)
    stmt = (
        select(
            ChunkRow.id,
            ChunkRow.content,
            ChunkRow.chunk_type,
            ChunkRow.chunk_metadata,
            distance_expr.label("distance"),
        )
        .where(ChunkRow.embedding.is_not(None))
    )
    if sectors:
        stmt = stmt.where(
            ChunkRow.chunk_metadata["client_sector"].astext.in_(sectors)
        )
    if chunk_types:
        stmt = stmt.where(ChunkRow.chunk_type.in_(chunk_types))
    if project_year_min is not None:
        stmt = stmt.where(
            cast(ChunkRow.chunk_metadata["year"].astext, Integer) >= project_year_min
        )
    if project_year_max is not None:
        stmt = stmt.where(
            cast(ChunkRow.chunk_metadata["year"].astext, Integer) <= project_year_max
        )
    stmt = stmt.order_by(distance_expr).limit(fetch_k)

    result = await session.execute(stmt)
    rows = result.all()
    candidates_evaluated = len(rows)
    chunks = [
        _row_to_chunk(row)
        for row in rows
        if float(row.distance) <= distance_threshold
    ]
    return chunks[:top_k], candidates_evaluated


async def retrieve(
    session: AsyncSession,
    query_embedding: list[float],
    *,
    query_text: str,
    top_k: int | None = None,
    distance_threshold: float | None = None,
    sectors: list[str] | None = None,
    project_year_min: int | None = None,
    project_year_max: int | None = None,
    chunk_types: list[str] | None = None,
    rerank: bool = False,
    recall_k: int | None = None,
    rerank_top_n: int | None = None,
    settings: Settings | None = None,
    reranker: CrossEncoderReranker | None = None,
) -> RetrievalResult:
    """Vector retrieve with soft-fail threshold and optional cross-encoder rerank.

    Hybrid / RRF fusion is intentionally not implemented here (Session 10 exercise).

    :arg session: Async SQLAlchemy session.
    :arg query_embedding: Dense query vector.
    :arg query_text: Text used by the cross-encoder when ``rerank`` is true.
    :arg top_k: Final result size when not reranking (defaults from settings).
    :arg distance_threshold: Relevance floor (defaults from settings).
    :arg sectors: Optional sector filters.
    :arg project_year_min: Optional year lower bound.
    :arg project_year_max: Optional year upper bound.
    :arg chunk_types: Optional chunk type filters.
    :arg rerank: When true, recall wider then rescore with the cross-encoder.
    :arg recall_k: Candidate pool size when reranking.
    :arg rerank_top_n: Keep this many after rerank.
    :arg settings: Optional settings override.
    :arg reranker: Optional injectible reranker (tests).
    :return: ``RetrievalResult`` (``low_confidence`` when nothing crosses threshold).
    :raises RetrievalError: If the vector store cannot be queried.
    """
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

    fetch_top_k = resolved_recall if rerank else resolved_top_k
    started = time.perf_counter()
    try:
        chunks, candidates_evaluated = await search_filtered(
            session,
            query_embedding,
            top_k=fetch_top_k,
            distance_threshold=resolved_threshold,
            sectors=sectors,
            project_year_min=project_year_min,
            project_year_max=project_year_max,
            chunk_types=chunk_types,
            recall_k=resolved_recall if rerank else None,
        )
    except Exception as exc:  # noqa: BLE001 — DB/connection failure.
        log.error(
            "rag_filtered_search_failed",
            error_type=type(exc).__name__,
            error=str(exc)[:200],
        )
        raise RetrievalError("Vector store query failed.") from exc

    if rerank and chunks:
        active = reranker or CrossEncoderReranker.from_settings()
        chunks = active.rerank(
            query_text,
            chunks,
            top_n=min(resolved_rerank_n, resolved_top_k),
        )

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    log.info(
        "rag_filtered_search_done",
        results=len(chunks),
        candidates_evaluated=candidates_evaluated,
        top_k=resolved_top_k,
        distance_threshold=resolved_threshold,
        rerank=rerank,
        search_time_ms=elapsed_ms,
    )
    return RetrievalResult(
        chunks=chunks,
        low_confidence=not chunks,
        candidates_evaluated=candidates_evaluated,
    )
