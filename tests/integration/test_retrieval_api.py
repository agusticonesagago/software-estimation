"""Integration tests for ``POST /v1/retrieval/search``."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from app.generation.rag.schemas import RetrievedChunk, RetrievalResult
from app.main import app


def test_retrieval_search_happy_path(client: TestClient) -> None:
    """Endpoint should return RetrievalResult from the retrieve helper.

    :arg client: Shared FastAPI test client.
    :return: None.
    :raises AssertionError: If status or body is wrong.
    """
    fake = RetrievalResult(
        chunks=[
            RetrievedChunk(
                id=1,
                content="auth jwt",
                sector="finance",
                project_year=2024,
                chunk_type="budget_component",
                distance=0.2,
            )
        ],
        low_confidence=False,
        candidates_evaluated=1,
    )
    embedder = MagicMock()
    embedder.embed_one.return_value = [0.0] * 8
    with (
        patch("app.api.retrieval.get_embedder", return_value=embedder),
        patch("app.api.retrieval.retrieve", new=AsyncMock(return_value=fake)),
    ):
        response = client.post(
            "/v1/retrieval/search",
            json={
                "query_text": "finance authentication platform",
                "top_k": 5,
                "distance_threshold": 0.6,
                "search_mode": "hybrid",
                "rerank": False,
            },
        )
    assert response.status_code == 200
    body = response.json()
    assert body["low_confidence"] is False
    assert body["chunks"][0]["id"] == 1


def test_retrieval_search_missing_embedder(client: TestClient) -> None:
    """Missing embedder should yield HTTP 500.

    :arg client: Shared FastAPI test client.
    :return: None.
    :raises AssertionError: If status is not 500.
    """
    with patch("app.api.retrieval.get_embedder", return_value=None):
        response = client.post(
            "/v1/retrieval/search",
            json={"query_text": "finance authentication platform"},
        )
    assert response.status_code == 500


def test_retrieval_search_retrieval_error(client: TestClient) -> None:
    """RetrievalError should map to HTTP 502.

    :arg client: Shared FastAPI test client.
    :return: None.
    :raises AssertionError: If status is not 502.
    """
    from app.generation.rag.errors import RetrievalError

    embedder = MagicMock()
    embedder.embed_one.return_value = [0.0] * 8
    with (
        patch("app.api.retrieval.get_embedder", return_value=embedder),
        patch(
            "app.api.retrieval.retrieve",
            new=AsyncMock(side_effect=RetrievalError("db")),
        ),
    ):
        response = client.post(
            "/v1/retrieval/search",
            json={"query_text": "finance authentication platform"},
        )
    assert response.status_code == 502


def test_retrieval_search_unexpected_error(client: TestClient) -> None:
    """Unexpected exceptions should map to HTTP 502.

    :arg client: Shared FastAPI test client.
    :return: None.
    :raises AssertionError: If status is not 502.
    """
    embedder = MagicMock()
    embedder.embed_one.side_effect = RuntimeError("embed fail")
    with patch("app.api.retrieval.get_embedder", return_value=embedder):
        response = client.post(
            "/v1/retrieval/search",
            json={"query_text": "finance authentication platform"},
        )
    assert response.status_code == 502
