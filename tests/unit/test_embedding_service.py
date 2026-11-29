"""Unit tests for ingest/search service helpers (DB + embedder mocked)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.config import Settings
from app.embedding_pipeline.schemas import (
    Budget,
    BudgetComponent,
    ClientMetadata,
    EMBEDDING_DIMENSIONS,
    EmbeddedChunk,
    ChunkMetadata,
    IngestRequest,
    SearchRequest,
)
from app.embedding_pipeline.service import (
    DuplicateDocumentError,
    ingest_budget_document,
    search_chunks,
)


def _budget() -> Budget:
    """Build a one-component budget for service tests.

    :return: Valid ``Budget`` instance.
    :raises: Does not raise under normal operation.
    """
    return Budget(
        budget_id="BUD-1",
        client_metadata=ClientMetadata(
            name="FintechCorp",
            sector="finance",
            country="ES",
        ),
        project_summary="Mobile banking API",
        main_technology="python",
        year=2024,
        total_estimated_hours=10,
        components=[
            BudgetComponent(
                component_id="AUTH-001",
                name="Auth",
                description="JWT auth",
                tech_stack=["python"],
                estimated_hours=10,
                complexity="low",
                dependencies=[],
            )
        ],
    )


@pytest.mark.asyncio
async def test_ingest_raises_on_duplicate_source_path() -> None:
    """Existing ``source_path`` should raise ``DuplicateDocumentError``.

    :return: None.
    :raises AssertionError: If the wrong exception / id is raised.
    """
    session = AsyncMock()
    session.scalar = AsyncMock(return_value=SimpleNamespace(id=99))
    body = IngestRequest(
        source_path="data/budgets/a.json",
        document_type="historical_budget",
        content=_budget(),
    )
    with pytest.raises(DuplicateDocumentError) as exc_info:
        await ingest_budget_document(session, body, Settings())
    assert exc_info.value.document_id == 99
    session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_ingest_persists_document_and_chunks() -> None:
    """Happy-path ingest should add document + chunk rows then commit.

    :return: None.
    :raises AssertionError: If persistence wiring is wrong.
    """
    session = MagicMock()
    session.scalar = AsyncMock(return_value=None)

    def _assign_id(obj: object) -> None:
        if getattr(obj, "id", None) is None:
            obj.id = 7  # type: ignore[attr-defined]

    session.add.side_effect = _assign_id
    session.add_all = MagicMock()
    session.flush = AsyncMock()
    session.commit = AsyncMock()
    session.refresh = AsyncMock()

    fake_vector = [0.01] * EMBEDDING_DIMENSIONS
    embedder = MagicMock()
    embedder.embed_many.return_value = [
        EmbeddedChunk(
            chunk_id="BUD-1::AUTH-001",
            text="chunk text",
            metadata=ChunkMetadata(
                budget_id="BUD-1",
                component_id="AUTH-001",
                client_sector="finance",
                main_technology="python",
                year=2024,
                complexity="low",
                estimated_hours=10,
            ),
            token_count=4,
            embedding=fake_vector,
        )
    ]
    embedder.last_total_tokens = 4

    body = IngestRequest(
        source_path="data/budgets/a.json",
        document_type="historical_budget",
        content=_budget(),
    )
    result = await ingest_budget_document(
        session,
        body,
        Settings(),
        embedder=embedder,
    )
    assert result.document_id == 7
    assert result.chunks_created == 1
    assert result.embedding_dimension == EMBEDDING_DIMENSIONS
    session.add_all.assert_called_once()
    session.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_search_maps_rows_to_hits() -> None:
    """Search should map executed rows into ``SearchHit`` models.

    :return: None.
    :raises AssertionError: If hit mapping is wrong.
    """
    session = AsyncMock()
    row = SimpleNamespace(
        id=3,
        document_id=1,
        chunk_type="budget_component",
        content="JWT auth for fintech",
        chunk_metadata={"client_sector": "finance"},
        distance=0.25,
    )
    result = MagicMock()
    result.all.return_value = [row]
    session.execute = AsyncMock(return_value=result)

    embedder = MagicMock()
    embedder.embed_one.return_value = [0.02] * EMBEDDING_DIMENSIONS

    response = await search_chunks(
        session,
        SearchRequest(query="JWT auth", k=5),
        Settings(),
        embedder=embedder,
    )

    assert response.k == 5
    assert len(response.results) == 1
    assert response.results[0].chunk_id == 3
    assert response.results[0].distance == pytest.approx(0.25)
    session.execute.assert_awaited_once()
