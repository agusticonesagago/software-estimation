"""Vector and lexical search helpers over the chunks table."""

from __future__ import annotations

from sqlalchemy import Integer, cast, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.foundation.persistence.models import ChunkRow
from app.generation.rag.schemas import RetrievedChunk

# Must match migration 0002 / ChunkRow.content_tsv Computed expression.
FTS_CONFIG = "spanish"


def row_to_chunk(row, *, distance: float) -> RetrievedChunk:
    """Map a SQLAlchemy search row to :class:`RetrievedChunk`.

    :arg row: Row with id/content/chunk_type/chunk_metadata.
    :arg distance: Cosine distance or lexical sentinel.
    :return: Schema chunk for the pipeline.
    :raises: Does not raise under normal operation.
    """
    meta = dict(getattr(row, "chunk_metadata", None) or {})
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
        distance=float(distance),
        budget_id=str(budget_id) if budget_id is not None else None,
    )


def _structural_filters(
    *,
    sectors: list[str] | None,
    project_year_min: int | None,
    project_year_max: int | None,
    chunk_types: list[str] | None,
) -> list:
    """Build optional structural predicates for vector and lexical search.

    :arg sectors: Optional ``client_sector`` allowlist.
    :arg project_year_min: Inclusive year lower bound.
    :arg project_year_max: Inclusive year upper bound.
    :arg chunk_types: Optional ``chunk_type`` allowlist.
    :return: List of SQLAlchemy boolean clauses (possibly empty).
    :raises: Does not raise under normal operation.
    """
    filters: list = []
    if sectors:
        filters.append(ChunkRow.chunk_metadata["client_sector"].astext.in_(sectors))
    if chunk_types:
        filters.append(ChunkRow.chunk_type.in_(chunk_types))
    if project_year_min is not None:
        filters.append(
            cast(ChunkRow.chunk_metadata["year"].astext, Integer) >= project_year_min
        )
    if project_year_max is not None:
        filters.append(
            cast(ChunkRow.chunk_metadata["year"].astext, Integer) <= project_year_max
        )
    return filters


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
) -> tuple[list[RetrievedChunk], int]:
    """Run k-NN over ``chunks`` and return thresholded hits (ascending distance).

    :arg session: Async SQLAlchemy session.
    :arg query_embedding: Dense query vector (same model as ingest).
    :arg top_k: Max chunks to keep after the distance threshold.
    :arg distance_threshold: Cosine distance ceiling (lower = closer).
    :arg sectors: Optional ``client_sector`` allowlist.
    :arg project_year_min: Inclusive year lower bound from chunk metadata.
    :arg project_year_max: Inclusive year upper bound from chunk metadata.
    :arg chunk_types: Optional ``chunk_type`` allowlist.
    :return: ``(chunks ascending by distance, candidates_evaluated)``.
    :raises Exception: Propagates database errors to the caller.
    """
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
    for clause in _structural_filters(
        sectors=sectors,
        project_year_min=project_year_min,
        project_year_max=project_year_max,
        chunk_types=chunk_types,
    ):
        stmt = stmt.where(clause)
    stmt = stmt.order_by(distance_expr).limit(top_k)

    result = await session.execute(stmt)
    rows = result.all()
    candidates_evaluated = len(rows)
    chunks = [
        row_to_chunk(row, distance=float(row.distance))
        for row in rows
        if float(row.distance) <= distance_threshold
    ]
    return chunks, candidates_evaluated


async def search_lexical(
    session: AsyncSession,
    *,
    query_text: str,
    top_k: int = 50,
    sectors: list[str] | None = None,
    project_year_min: int | None = None,
    project_year_max: int | None = None,
    chunk_types: list[str] | None = None,
) -> list[RetrievedChunk]:
    """Rank chunks by full-text relevance over ``content_tsv``.

    Uses ``plainto_tsquery`` + ``ts_rank_cd`` with the ``spanish`` regconfig
    (must match the generated column). Returns most-relevant first. Distance
    is a display sentinel (1.0) because lexical hits have no cosine distance.

    :arg session: Async SQLAlchemy session.
    :arg query_text: Natural-language query for the tsquery.
    :arg top_k: Maximum lexical hits to return.
    :arg sectors: Optional ``client_sector`` allowlist.
    :arg project_year_min: Inclusive year lower bound.
    :arg project_year_max: Inclusive year upper bound.
    :arg chunk_types: Optional ``chunk_type`` allowlist.
    :return: Chunks ordered by descending ``ts_rank_cd``.
    :raises Exception: Propagates database errors to the caller.
    """
    tsquery = func.plainto_tsquery(FTS_CONFIG, query_text)
    rank = func.ts_rank_cd(ChunkRow.content_tsv, tsquery)
    stmt = (
        select(
            ChunkRow.id,
            ChunkRow.content,
            ChunkRow.chunk_type,
            ChunkRow.chunk_metadata,
            rank.label("rank"),
        )
        .where(ChunkRow.content_tsv.op("@@")(tsquery))
    )
    for clause in _structural_filters(
        sectors=sectors,
        project_year_min=project_year_min,
        project_year_max=project_year_max,
        chunk_types=chunk_types,
    ):
        stmt = stmt.where(clause)
    stmt = stmt.order_by(rank.desc()).limit(top_k)

    result = await session.execute(stmt)
    return [row_to_chunk(row, distance=1.0) for row in result.all()]
