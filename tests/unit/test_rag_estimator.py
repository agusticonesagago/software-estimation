"""Unit tests for the grounded estimate orchestrator."""

from __future__ import annotations

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.generation.rag.estimator import estimate_from_transcript
from app.generation.rag.idempotency import IdempotencyStore
from app.generation.rag.schemas import Estimate, EstimationQuery, RetrievalResult


@pytest.mark.asyncio
async def test_estimate_soft_fail_when_retrieval_empty() -> None:
    """Low-confidence retrieval should return an insufficient estimate.

    :return: None.
    :raises AssertionError: If confidence is not insufficient.
    """
    llm = MagicMock()
    store = IdempotencyStore(redis_client=None, ttl=60)
    embedder = MagicMock()
    embedder.embed_one.return_value = [0.0] * 8

    @asynccontextmanager
    async def _session_cm():
        """Yield a fake async session.

        :return: Async context manager yielding ``MagicMock``.
        :raises: Does not raise under normal operation.
        """
        yield MagicMock()

    factory = MagicMock(return_value=_session_cm())

    with (
        patch(
            "app.generation.rag.estimator.reformulate_query",
            new=AsyncMock(
                return_value=EstimationQuery(function="payments platform")
            ),
        ),
        patch(
            "app.dependencies.get_embedder",
            return_value=embedder,
        ),
        patch(
            "app.generation.rag.estimator.get_session_factory",
            return_value=factory,
        ),
        patch(
            "app.generation.rag.estimator.retrieve",
            new=AsyncMock(
                return_value=RetrievalResult(
                    chunks=[],
                    low_confidence=True,
                    candidates_evaluated=3,
                )
            ),
        ),
    ):
        estimate = await estimate_from_transcript(
            "x" * 120,
            llm_service=llm,
            idempotency_store=store,
        )

    assert estimate.confidence == "insufficient"
    assert estimate.total_engineer_days is None


@pytest.mark.asyncio
async def test_estimate_raises_when_embedder_missing() -> None:
    """Missing OpenAI embedder should raise GenerationError.

    :return: None.
    :raises AssertionError: If the wrong exception is raised.
    """
    from app.generation.rag.errors import GenerationError

    with (
        patch(
            "app.generation.rag.estimator.reformulate_query",
            new=AsyncMock(
                return_value=EstimationQuery(function="payments platform")
            ),
        ),
        patch("app.dependencies.get_embedder", return_value=None),
        pytest.raises(GenerationError),
    ):
        await estimate_from_transcript(
            "x" * 120,
            llm_service=MagicMock(),
            idempotency_store=IdempotencyStore(ttl=60),
        )


@pytest.mark.asyncio
async def test_estimate_idempotency_hit() -> None:
    """Matching idempotency key should skip the pipeline.

    :return: None.
    :raises AssertionError: If cached estimate is not returned.
    """
    cached = Estimate(
        confidence="high",
        reasoning="cached",
        total_engineer_days=12,
    )
    store = IdempotencyStore(redis_client=None, ttl=60)
    store.set("k1", cached)
    llm = MagicMock()

    estimate = await estimate_from_transcript(
        "x" * 120,
        idempotency_key="k1",
        llm_service=llm,
        idempotency_store=store,
    )
    assert estimate.total_engineer_days == 12
    llm.generate.assert_not_called()
