"""Unit tests for vector and lexical search helpers."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.generation.rag.retriever import _or_tsquery, search_filtered, search_lexical


def _row(
    *,
    chunk_id: int,
    distance: float | None = None,
    sector: str = "finance",
    year: int = 2024,
) -> SimpleNamespace:
    """Build a fake SQLAlchemy row.

    :arg chunk_id: Chunk primary key.
    :arg distance: Optional cosine distance.
    :arg sector: Metadata sector.
    :arg year: Metadata year.
    :return: SimpleNamespace row.
    :raises: Does not raise under normal operation.
    """
    row = SimpleNamespace(
        id=chunk_id,
        content=f"content-{chunk_id}",
        chunk_type="budget_component",
        chunk_metadata={
            "client_sector": sector,
            "year": year,
            "budget_id": f"B-{chunk_id}",
        },
    )
    if distance is not None:
        row.distance = distance
    return row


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
async def test_search_filtered_applies_metadata_filters() -> None:
    """Sector / year / chunk_type filters should still execute.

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


def test_or_tsquery_builds_to_tsquery_expression() -> None:
    """OR tsquery helper should compile to a ``to_tsquery`` call.

    :return: None.
    :raises AssertionError: If the expression name is unexpected.
    """
    expr = _or_tsquery("banca móvil OAuth")
    assert expr.name == "to_tsquery"


@pytest.mark.asyncio
async def test_search_lexical_orders_by_rank() -> None:
    """Lexical search should map rows with sentinel distance.

    :return: None.
    :raises AssertionError: If mapping is wrong.
    """
    session = AsyncMock()
    result = MagicMock()
    result.all.return_value = [_row(chunk_id=9)]
    session.execute = AsyncMock(return_value=result)

    chunks = await search_lexical(session, query_text="oauth banking", top_k=5)
    assert chunks[0].id == 9
    assert chunks[0].distance == 1.0
