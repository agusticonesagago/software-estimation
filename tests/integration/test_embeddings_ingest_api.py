"""Integration tests for POST /embeddings/ingest and POST /search."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app.embedding_pipeline.schemas import (
    EMBEDDING_DIMENSIONS,
    IngestResponse,
    SearchHit,
    SearchResponse,
)
from app.embedding_pipeline.service import DuplicateDocumentError


def _budget_content() -> dict[str, object]:
    """Minimal budget JSON for ingest tests.

    :return: Budget dict matching the ``Budget`` schema.
    :raises: Does not raise under normal operation.
    """
    return {
        "budget_id": "BUD-2024-014",
        "client_metadata": {
            "name": "FintechCorp",
            "sector": "finance",
            "country": "ES",
        },
        "project_summary": "Mobile banking API with OAuth 2.0",
        "main_technology": "ruby_on_rails",
        "year": 2024,
        "total_estimated_hours": 120,
        "components": [
            {
                "component_id": "AUTH-001",
                "name": "OAuth 2.0 authentication backend",
                "description": "OAuth flows with JWT session management.",
                "tech_stack": ["ruby_on_rails", "postgresql"],
                "estimated_hours": 120,
                "complexity": "high",
                "dependencies": [],
            }
        ],
    }


def _ingest_payload() -> dict[str, object]:
    """Build a persisted-ingest request body.

    :return: JSON-serialisable ingest payload.
    :raises: Does not raise under normal operation.
    """
    return {
        "source_path": "data/budgets/budget_2024_q1_fintech.json",
        "document_type": "historical_budget",
        "content": _budget_content(),
    }


def test_ingest_embeddings_happy_path(client: TestClient) -> None:
    """Ingest should persist via the service and return metrics only.

    :arg client: FastAPI test client.
    :return: None.
    :raises AssertionError: If response shape or status is wrong.
    """
    fake = IngestResponse(
        document_id=42,
        chunks_created=1,
        embedding_dimension=EMBEDDING_DIMENSIONS,
        ingestion_time_ms=12.5,
    )
    with patch(
        "app.embedding_pipeline.router.ingest_budget_document",
        new=AsyncMock(return_value=fake),
    ):
        response = client.post("/embeddings/ingest", json=_ingest_payload())

    assert response.status_code == 200
    body = response.json()
    assert body["document_id"] == 42
    assert body["chunks_created"] == 1
    assert body["embedding_dimension"] == EMBEDDING_DIMENSIONS
    assert "chunks" not in body


def test_ingest_duplicate_returns_409(client: TestClient) -> None:
    """Duplicate ``source_path`` should return the exercise conflict body.

    :arg client: FastAPI test client.
    :return: None.
    :raises AssertionError: If status / body are wrong.
    """
    with patch(
        "app.embedding_pipeline.router.ingest_budget_document",
        new=AsyncMock(
            side_effect=DuplicateDocumentError(
                document_id=42,
                source_path="data/budgets/budget_2024_q1_fintech.json",
            )
        ),
    ):
        response = client.post("/embeddings/ingest", json=_ingest_payload())

    assert response.status_code == 409
    body = response.json()
    assert body["detail"] == "Document already ingested"
    assert body["document_id"] == 42


def test_ingest_embeddings_provider_error_returns_500(client: TestClient) -> None:
    """Unexpected provider failures should become a generic 500.

    :arg client: FastAPI test client.
    :return: None.
    :raises AssertionError: If status / detail are wrong.
    """
    with patch(
        "app.embedding_pipeline.router.ingest_budget_document",
        new=AsyncMock(side_effect=RuntimeError("boom")),
    ):
        response = client.post("/embeddings/ingest", json=_ingest_payload())

    assert response.status_code == 500
    assert response.json()["detail"] == "Embedding provider error"


def test_search_happy_path(client: TestClient) -> None:
    """Search should return ranked hits from the service layer.

    :arg client: FastAPI test client.
    :return: None.
    :raises AssertionError: If response shape or status is wrong.
    """
    fake = SearchResponse(
        query="JWT auth fintech",
        k=2,
        search_time_ms=9.1,
        results=[
            SearchHit(
                chunk_id=7,
                document_id=3,
                chunk_type="budget_component",
                content="OAuth backend…",
                distance=0.21,
                metadata={"client_sector": "finance"},
            )
        ],
    )
    with patch(
        "app.embedding_pipeline.router.search_chunks",
        new=AsyncMock(return_value=fake),
    ):
        response = client.post(
            "/search",
            json={"query": "JWT auth fintech", "k": 2},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["k"] == 2
    assert body["results"][0]["chunk_id"] == 7
    assert body["results"][0]["distance"] == 0.21


def test_search_provider_error_returns_500(client: TestClient) -> None:
    """Unexpected search failures should become a generic 500.

    :arg client: FastAPI test client.
    :return: None.
    :raises AssertionError: If status / detail are wrong.
    """
    with patch(
        "app.embedding_pipeline.router.search_chunks",
        new=AsyncMock(side_effect=RuntimeError("boom")),
    ):
        response = client.post("/search", json={"query": "JWT", "k": 3})

    assert response.status_code == 500
    assert response.json()["detail"] == "Search provider error"


def test_embeddings_routes_listed_in_openapi(client: TestClient) -> None:
    """Swagger schema must advertise ingest and search paths.

    :arg client: FastAPI test client.
    :return: None.
    :raises AssertionError: If paths are missing from OpenAPI.
    """
    schema = client.get("/openapi.json").json()
    assert "/embeddings/ingest" in schema["paths"]
    assert "/search" in schema["paths"]
    assert "post" in schema["paths"]["/embeddings/ingest"]
    assert "post" in schema["paths"]["/search"]
