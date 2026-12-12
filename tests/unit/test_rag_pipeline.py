"""Unit tests for the Session 10 retrieval pipeline (A/B/C/D knobs)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.config import Settings
from app.generation.rag.retrieval.pipeline import retrieve
from app.generation.rag.schemas import RetrievedChunk


def _chunk(chunk_id: int, *, distance: float = 0.1) -> RetrievedChunk:
    """Build a retrieved chunk for pipeline tests.

    :arg chunk_id: Chunk id.
    :arg distance: Cosine or sentinel distance.
    :return: ``RetrievedChunk``.
    :raises: Does not raise under normal operation.
    """
    return RetrievedChunk(
        id=chunk_id,
        content=f"c-{chunk_id}",
        sector="finance",
        project_year=2024,
        chunk_type="budget_component",
        distance=distance,
        budget_id=f"BUD-{chunk_id}",
    )


@pytest.mark.asyncio
async def test_pipeline_vector_no_rerank() -> None:
    """Config A: vector-only keeps distance order truncated to top_k.

    :return: None.
    :raises AssertionError: If order/size is wrong.
    """
    session = AsyncMock()
    with (
        patch(
            "app.generation.rag.retrieval.pipeline.search_filtered",
            new=AsyncMock(
                return_value=([_chunk(1, distance=0.1), _chunk(2, distance=0.2)], 2)
            ),
        ),
        patch(
            "app.generation.rag.retrieval.pipeline.search_lexical",
            new=AsyncMock(return_value=[]),
        ),
    ):
        out = await retrieve(
            session,
            [0.0] * 8,
            query_text="oauth",
            search_mode="vector",
            rerank=False,
            top_k=1,
            settings=Settings(openai_api_key="sk-test"),
        )
    assert [c.id for c in out.chunks] == [1]
    assert out.low_confidence is False


@pytest.mark.asyncio
async def test_pipeline_hybrid_uses_rrf_order() -> None:
    """Config B: hybrid should fuse vector + lexical by RRF positions.

    :return: None.
    :raises AssertionError: If RRF winner is wrong.
    """
    session = AsyncMock()
    with (
        patch(
            "app.generation.rag.retrieval.pipeline.search_filtered",
            new=AsyncMock(
                return_value=([_chunk(1, distance=0.1), _chunk(2, distance=0.2)], 2)
            ),
        ),
        patch(
            "app.generation.rag.retrieval.pipeline.search_lexical",
            new=AsyncMock(
                return_value=[_chunk(2, distance=1.0), _chunk(3, distance=1.0)]
            ),
        ),
    ):
        out = await retrieve(
            session,
            [0.0] * 8,
            query_text="oauth banking",
            search_mode="hybrid",
            rerank=False,
            top_k=2,
            rrf_k=60,
            settings=Settings(openai_api_key="sk-test"),
        )
    # Chunk 2 appears in both branches → highest RRF score.
    assert out.chunks[0].id == 2


@pytest.mark.asyncio
async def test_pipeline_rerank_uses_wide_recall() -> None:
    """Config C/D: rerank should rescore the recall pool down to top_n.

    :return: None.
    :raises AssertionError: If reranker is not applied.
    """
    session = AsyncMock()
    reranker = MagicMock()
    reranker.rerank.side_effect = lambda _q, candidates, top_n: list(
        reversed(candidates)
    )[:top_n]

    with patch(
        "app.generation.rag.retrieval.pipeline.search_filtered",
        new=AsyncMock(return_value=([_chunk(1), _chunk(2), _chunk(3)], 3)),
    ):
        out = await retrieve(
            session,
            [0.0] * 8,
            query_text="oauth",
            search_mode="vector",
            rerank=True,
            recall_k=50,
            rerank_top_n=2,
            settings=Settings(openai_api_key="sk-test"),
            reranker=reranker,
        )
    assert [c.id for c in out.chunks] == [3, 2]
    reranker.rerank.assert_called_once()


@pytest.mark.asyncio
async def test_pipeline_raises_on_db_failure() -> None:
    """Store failures should become RetrievalError.

    :return: None.
    :raises AssertionError: If the wrong exception is raised.
    """
    from app.generation.rag.errors import RetrievalError

    session = AsyncMock()
    with patch(
        "app.generation.rag.retrieval.pipeline.search_filtered",
        new=AsyncMock(side_effect=RuntimeError("db down")),
    ):
        with pytest.raises(RetrievalError):
            await retrieve(
                session,
                [0.0] * 8,
                query_text="oauth banking",
                settings=Settings(openai_api_key="sk-test"),
            )
