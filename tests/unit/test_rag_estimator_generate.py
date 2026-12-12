"""Unit tests for grounded generation and happy-path orchestration."""

from __future__ import annotations

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.domain.schemas.llm import LLMResult
from app.generation.rag.errors import GenerationError, MalformedEstimateError
from app.generation.rag.estimator import estimate_from_transcript, generate_estimate
from app.generation.rag.idempotency import IdempotencyStore
from app.generation.rag.schemas import (
    Estimate,
    EstimationQuery,
    RetrievedChunk,
    RetrievalResult,
    SourceCitation,
    TaskItem,
    WorkModule,
)


def _llm(text: str) -> LLMResult:
    """Build an ``LLMResult`` with ``text``.

    :arg text: Model output.
    :return: ``LLMResult``.
    :raises: Does not raise under normal operation.
    """
    return LLMResult(
        estimation=text,
        model="gpt-4o-mini",
        provider="openai",
        prompt_tokens=1,
        completion_tokens=1,
        latency_ms=1.0,
        cost_usd=0.0,
    )


def _chunk(chunk_id: int = 1) -> RetrievedChunk:
    """Minimal retrieved chunk.

    :arg chunk_id: Chunk id.
    :return: ``RetrievedChunk``.
    :raises: Does not raise under normal operation.
    """
    return RetrievedChunk(
        id=chunk_id,
        content="auth jwt",
        sector="finance",
        project_year=2024,
        chunk_type="budget_component",
        distance=0.1,
    )


@pytest.mark.asyncio
async def test_generate_estimate_parses_json() -> None:
    """Generator should parse Estimate JSON from the LLM.

    :return: None.
    :raises AssertionError: If parsed estimate is wrong.
    """
    llm = MagicMock()
    llm.generate.return_value = _llm(
        '{"total_engineer_days": 5, "modules": [], "duration_weeks": 1, '
        '"sources": [], "assumptions": [], "confidence": "medium", '
        '"reasoning": "ok", "insufficient_context_explanation": null}'
    )
    estimate = await generate_estimate(
        "<source id='1'>x</source>",
        EstimationQuery(function="auth"),
        llm_service=llm,
    )
    assert estimate.total_engineer_days == 5
    assert estimate.confidence == "medium"


@pytest.mark.asyncio
async def test_generate_estimate_raises_on_llm_failure() -> None:
    """LLM failures should become GenerationError.

    :return: None.
    :raises AssertionError: If the wrong exception is raised.
    """
    llm = MagicMock()
    llm.generate.side_effect = RuntimeError("down")
    with pytest.raises(GenerationError):
        await generate_estimate(
            "ctx",
            EstimationQuery(function="auth"),
            llm_service=llm,
        )


@pytest.mark.asyncio
async def test_estimate_happy_path_with_citation_retry() -> None:
    """Orchestrator should retry once on fabricated citations then succeed.

    :return: None.
    :raises AssertionError: If final estimate is wrong.
    """
    llm = MagicMock()
    store = IdempotencyStore(redis_client=None, ttl=60)
    embedder = MagicMock()
    embedder.embed_one.return_value = [0.0] * 8

    bad = Estimate(
        confidence="medium",
        reasoning="draft",
        total_engineer_days=3,
        sources=[SourceCitation(source_id=99, relevance="primary", used_for="x")],
        modules=[
            WorkModule(
                name="Auth",
                tasks=[TaskItem(name="JWT", engineer_days=3, sources=[99])],
            )
        ],
    )
    good = Estimate(
        confidence="medium",
        reasoning="fixed",
        total_engineer_days=3,
        sources=[SourceCitation(source_id=1, relevance="primary", used_for="auth")],
        modules=[
            WorkModule(
                name="Auth",
                tasks=[TaskItem(name="JWT", engineer_days=3, sources=[1])],
            )
        ],
    )

    @asynccontextmanager
    async def _session_cm():
        """Yield a fake session.

        :return: Async context manager.
        :raises: Does not raise under normal operation.
        """
        yield MagicMock()

    with (
        patch(
            "app.generation.rag.estimator.reformulate_query",
            new=AsyncMock(return_value=EstimationQuery(function="auth", sector="finance")),
        ),
        patch("app.dependencies.get_embedder", return_value=embedder),
        patch(
            "app.generation.rag.estimator.get_session_factory",
            return_value=MagicMock(return_value=_session_cm()),
        ),
        patch(
            "app.generation.rag.estimator.retrieve",
            new=AsyncMock(
                return_value=RetrievalResult(
                    chunks=[_chunk(1)],
                    low_confidence=False,
                    candidates_evaluated=1,
                )
            ),
        ),
        patch(
            "app.generation.rag.estimator.generate_estimate",
            new=AsyncMock(side_effect=[bad, good]),
        ),
        patch(
            "app.generation.rag.estimator.get_token_encoder",
            return_value=MagicMock(encode=lambda text: [1]),
        ),
    ):
        estimate = await estimate_from_transcript(
            "x" * 120,
            idempotency_key="k-happy",
            llm_service=llm,
            idempotency_store=store,
        )

    assert estimate.confidence == "medium"
    assert estimate.sources[0].source_id == 1
    assert store.get("k-happy") is not None


@pytest.mark.asyncio
async def test_estimate_raises_on_unrepaired_coherence() -> None:
    """Coherence repair failure should raise MalformedEstimateError.

    :return: None.
    :raises AssertionError: If the wrong exception is raised.
    """
    llm = MagicMock()
    embedder = MagicMock()
    embedder.embed_one.return_value = [0.0] * 8
    bad = Estimate(
        confidence="insufficient",
        reasoning="x",
        total_engineer_days=10,
        insufficient_context_explanation="missing",
    )

    @asynccontextmanager
    async def _session_cm():
        """Yield a fake session.

        :return: Async context manager.
        :raises: Does not raise under normal operation.
        """
        yield MagicMock()

    with (
        patch(
            "app.generation.rag.estimator.reformulate_query",
            new=AsyncMock(return_value=EstimationQuery(function="auth")),
        ),
        patch("app.dependencies.get_embedder", return_value=embedder),
        patch(
            "app.generation.rag.estimator.get_session_factory",
            return_value=MagicMock(return_value=_session_cm()),
        ),
        patch(
            "app.generation.rag.estimator.retrieve",
            new=AsyncMock(
                return_value=RetrievalResult(
                    chunks=[_chunk(1)],
                    low_confidence=False,
                    candidates_evaluated=1,
                )
            ),
        ),
        patch(
            "app.generation.rag.estimator.generate_estimate",
            new=AsyncMock(return_value=bad),
        ),
        patch(
            "app.generation.rag.estimator.get_token_encoder",
            return_value=MagicMock(encode=lambda text: [1]),
        ),
    ):
        with pytest.raises(MalformedEstimateError):
            await estimate_from_transcript(
                "x" * 120,
                llm_service=llm,
                idempotency_store=IdempotencyStore(ttl=60),
            )
