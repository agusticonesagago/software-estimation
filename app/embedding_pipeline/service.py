"""Ingest and semantic search orchestration against Postgres + pgvector."""

from __future__ import annotations

import time

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.persistence.models import ChunkRow, DocumentRow
from app.embedding_pipeline.chunker import JSONStructuralChunker
from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.embedding_pipeline.schemas import (
    CHUNK_TYPE_BUDGET_COMPONENT,
    EMBEDDING_DIMENSIONS,
    IngestRequest,
    IngestResponse,
    SearchHit,
    SearchRequest,
    SearchResponse,
)
from app.logging_config import get_tracer_logger

_trace = get_tracer_logger()


class DuplicateDocumentError(Exception):
    """Raised when ``source_path`` already exists in ``documents``."""

    def __init__(self, document_id: int, source_path: str) -> None:
        """Store the conflicting document identity.

        :arg document_id: Existing ``documents.id``.
        :arg source_path: Conflicting source path key.
        :return: None.
        :raises: Does not raise under normal operation.
        """
        self.document_id = document_id
        self.source_path = source_path
        super().__init__(f"Document already ingested: {source_path}")


async def ingest_budget_document(
    session: AsyncSession,
    body: IngestRequest,
    settings: Settings,
    *,
    embedder: OpenAIEmbedder | None = None,
) -> IngestResponse:
    """Chunk, embed, and persist one budget document atomically.

    :arg session: Async SQLAlchemy session (caller commits / rolls back).
    :arg body: Ingest request with ``source_path`` and budget ``content``.
    :arg settings: App settings (OpenAI key for the embedder).
    :arg embedder: Optional injectible embedder (tests).
    :return: Persist metrics without returning embedding vectors.
    :raises DuplicateDocumentError: If ``source_path`` already exists.
    :raises Exception: Propagates embedder / database errors to the caller.
    """
    started = time.perf_counter()
    existing = await session.scalar(
        select(DocumentRow).where(DocumentRow.source_path == body.source_path)
    )
    if existing is not None:
        raise DuplicateDocumentError(
            document_id=existing.id,
            source_path=body.source_path,
        )

    budget = body.content
    document = DocumentRow(
        source_path=body.source_path,
        document_type=body.document_type,
        doc_metadata={
            "budget_id": budget.budget_id,
            "client_name": budget.client_metadata.name,
            "client_sector": budget.client_metadata.sector.value,
            "country": budget.client_metadata.country,
            "main_technology": budget.main_technology,
            "year": budget.year,
            "total_estimated_hours": budget.total_estimated_hours,
        },
    )
    session.add(document)
    await session.flush()

    chunker = JSONStructuralChunker()
    chunks = chunker.chunk([budget])
    active_embedder = embedder or OpenAIEmbedder(api_key=settings.openai_api_key)
    embedded = active_embedder.embed_many(chunks)

    rows = [
        ChunkRow(
            document_id=document.id,
            chunk_type=CHUNK_TYPE_BUDGET_COMPONENT,
            content=item.text,
            embedding=item.embedding,
            chunk_metadata={
                **item.metadata.model_dump(mode="json"),
                "logical_chunk_id": item.chunk_id,
                "token_count": item.token_count,
            },
        )
        for item in embedded
    ]
    session.add_all(rows)
    await session.commit()
    await session.refresh(document)

    ingestion_time_ms = (time.perf_counter() - started) * 1000.0
    _trace.info(
        "embedding.ingest.persisted",
        document_id=document.id,
        source_path=body.source_path,
        chunks_created=len(rows),
        total_tokens=active_embedder.last_total_tokens,
        ingestion_time_ms=round(ingestion_time_ms, 2),
    )
    return IngestResponse(
        document_id=document.id,
        chunks_created=len(rows),
        embedding_dimension=EMBEDDING_DIMENSIONS,
        ingestion_time_ms=round(ingestion_time_ms, 2),
    )


async def search_chunks(
    session: AsyncSession,
    body: SearchRequest,
    settings: Settings,
    *,
    embedder: OpenAIEmbedder | None = None,
) -> SearchResponse:
    """Embed the query and return the ``k`` nearest chunks by cosine distance.

    :arg session: Async SQLAlchemy session.
    :arg body: Search request with ``query`` and ``k``.
    :arg settings: App settings for the OpenAI embedder.
    :arg embedder: Optional injectible embedder (tests).
    :return: Ranked search hits (sequential scan; no vector index yet).
    :raises Exception: Propagates embedder / database errors to the caller.
    """
    started = time.perf_counter()
    active_embedder = embedder or OpenAIEmbedder(api_key=settings.openai_api_key)
    query_vector = active_embedder.embed_one(body.query)

    distance_expr = ChunkRow.embedding.cosine_distance(query_vector)
    stmt = (
        select(
            ChunkRow.id,
            ChunkRow.document_id,
            ChunkRow.chunk_type,
            ChunkRow.content,
            ChunkRow.chunk_metadata,
            distance_expr.label("distance"),
        )
        .where(ChunkRow.embedding.is_not(None))
        .order_by(distance_expr)
        .limit(body.k)
    )
    result = await session.execute(stmt)
    hits = [
        SearchHit(
            chunk_id=row.id,
            document_id=row.document_id,
            chunk_type=row.chunk_type,
            content=row.content,
            distance=float(row.distance),
            metadata=dict(row.chunk_metadata or {}),
        )
        for row in result.all()
    ]
    search_time_ms = (time.perf_counter() - started) * 1000.0
    _trace.info(
        "embedding.search.completed",
        query_chars=len(body.query),
        k=body.k,
        result_count=len(hits),
        search_time_ms=round(search_time_ms, 2),
    )
    return SearchResponse(
        query=body.query,
        k=body.k,
        search_time_ms=round(search_time_ms, 2),
        results=hits,
    )
