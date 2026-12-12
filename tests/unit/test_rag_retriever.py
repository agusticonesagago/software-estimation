"""Unit tests for filtered retrieval and optional rerank."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.config import Settings
from app.generation.rag.retriever import retrieve, search_filtered
from app.generation.rag.schemas import RetrievedChunk


def _row(
    *,
    chunk_id: int,
    distance: float,
    sector: str = "finance",
    year: int = 2024,
) -> SimpleNamespace:
    """Build a fake SQLAlchemy row for search_filtered.

    :arg chunk_id: Chunk primary key.
    :arg distance: Cosine distance.
    :arg sector: Metadata sector.
    :arg year: Metadata year.
    :return: SimpleNamespace row.
    :raises: Does not raise under normal operation.
    """
    return SimpleNamespace(
        id=chunk_id,
        content=f"content-{chunk_id}",
        chunk_type="budget_component",
        chunk_metadata={
            "client_sector": sector,
            "year": year,
            "budget_id": f"B-{chunk_id}",
        },
        distance=distance,
    )


@pytest.mark.asyncio
async def test_search_filtered_applies_distance_threshold() -> None:
    """Chunks above the distance threshold should be dropped.

    :return: None.
    :raises AssertionError: If thresholding is wrong.
    """
    session = AsyncMock()
    result = MagicMock()
    result.all.return_value = [
        _row(chunk_id=1, distance=0.2),
        _row(chunk_id=2, distance=0.9),
    ]
    session.execute = AsyncMock(return_value=result)

    chunks, candidates = await search_filtered(
        session,
        [0.0] * 8,
        top_k=10,
        distance_threshold=0.6,
    )
    assert candidates == 2
    assert [c.id for c in chunks] == [1]
    assert chunks[0].budget_id == "B-1"


@pytest.mark.asyncio
async def test_retrieve_reranks_when_enabled() -> None:
    """When rerank is true, the injectible reranker should reorder chunks.

    :return: None.
    :raises AssertionError: If rerank is not applied.
    """
    session = AsyncMock()
    result = MagicMock()
    result.all.return_value = [
        _row(chunk_id=1, distance=0.1),
        _row(chunk_id=2, distance=0.2),
    ]
    session.execute = AsyncMock(return_value=result)

    reranker = MagicMock()
    reranker.rerank.side_effect = lambda _q, candidates, top_n: list(
        reversed(candidates)
    )[:top_n]

    settings = Settings(
        openai_api_key="sk-test",
        retrieval_top_k=10,
        retrieval_recall_top_k=50,
        rerank_top_n=2,
        retrieval_distance_threshold=0.6,
    )
    out = await retrieve(
        session,
        [0.0] * 8,
        query_text="payments",
        rerank=True,
        settings=settings,
        reranker=reranker,
    )
    assert [c.id for c in out.chunks] == [2, 1]
    assert out.low_confidence is False
    reranker.rerank.assert_called_once()


@pytest.mark.asyncio
async def test_retrieve_soft_fail_when_empty() -> None:
    """No threshold survivors should set ``low_confidence``.

    :return: None.
    :raises AssertionError: If soft-fail flag is wrong.
    """
    session = AsyncMock()
    result = MagicMock()
    result.all.return_value = [_row(chunk_id=1, distance=1.5)]
    session.execute = AsyncMock(return_value=result)

    out = await retrieve(
        session,
        [0.0] * 8,
        query_text="unrelated",
        distance_threshold=0.3,
        settings=Settings(openai_api_key="sk-test"),
    )
    assert out.chunks == []
    assert out.low_confidence is True


@pytest.mark.asyncio
async def test_search_filtered_applies_metadata_filters() -> None:
    """Sector / year / chunk_type filters should still return rows.

    :return: None.
    :raises AssertionError: If execute is not awaited.
    """
    session = AsyncMock()
    result = MagicMock()
    result.all.return_value = [_row(chunk_id=3, distance=0.1)]
    session.execute = AsyncMock(return_value=result)

    chunks, _ = await search_filtered(
        session,
        [0.0] * 8,
        sectors=["finance"],
        project_year_min=2020,
        project_year_max=2025,
        chunk_types=["budget_component"],
    )
    assert chunks[0].id == 3
    session.execute.assert_awaited()


@pytest.mark.asyncio
async def test_retrieve_raises_retrieval_error_on_db_failure() -> None:
    """Database failures should become RetrievalError.

    :return: None.
    :raises AssertionError: If the wrong exception is raised.
    """
    from app.generation.rag.errors import RetrievalError

    session = AsyncMock()
    session.execute = AsyncMock(side_effect=RuntimeError("db down"))
    with pytest.raises(RetrievalError):
        await retrieve(
            session,
            [0.0] * 8,
            query_text="payments platform",
            settings=Settings(openai_api_key="sk-test"),
        )
