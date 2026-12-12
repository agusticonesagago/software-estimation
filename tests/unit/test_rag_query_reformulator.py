"""Unit tests for query reformulation helpers."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from app.domain.schemas.llm import LLMResult
from app.generation.rag.errors import ReformulationError
from app.generation.rag.query_reformulator import compose_search_text, reformulate_query
from app.generation.rag.schemas import EstimationQuery


def _llm_result(text: str) -> LLMResult:
    """Build a minimal ``LLMResult``.

    :arg text: Model output text.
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


def test_compose_search_text_joins_grounded_fields() -> None:
    """Composed search text should include function, tech, sector, and country.

    :return: None.
    :raises AssertionError: If composed string is incomplete.
    """
    query = EstimationQuery(
        function="payments marketplace",
        technologies=["Stripe"],
        sector="finance",
        country="DE",
        regulations=["BaFin"],
    )
    text = compose_search_text(query)
    assert "payments marketplace" in text
    assert "Stripe" in text
    assert "finance" in text
    assert "DE" in text
    assert "BaFin" in text


@pytest.mark.asyncio
async def test_reformulate_query_parses_structured_json() -> None:
    """Primary path should parse EstimationQuery JSON from the LLM.

    :return: None.
    :raises AssertionError: If parsed fields are wrong.
    """
    llm = MagicMock()
    llm.generate.return_value = _llm_result(
        '{"function": "checkout", "technologies": ["React"], '
        '"sector": "e-commerce", "scale": "medium", "country": null, '
        '"regulations": [], "constraints": []}'
    )
    query = await reformulate_query("x" * 120, llm_service=llm)
    assert query.function == "checkout"
    assert query.technologies == ["React"]
    assert query.sector == "e-commerce"


@pytest.mark.asyncio
async def test_reformulate_query_fallback_on_bad_json() -> None:
    """Fallback rewrite should populate only ``function``.

    :return: None.
    :raises AssertionError: If fallback is not used.
    """
    llm = MagicMock()
    llm.generate.side_effect = [
        _llm_result("not-json"),
        _llm_result("e-commerce checkout platform"),
    ]
    query = await reformulate_query("x" * 120, llm_service=llm)
    assert query.function == "e-commerce checkout platform"
    assert query.technologies == []


@pytest.mark.asyncio
async def test_reformulate_query_raises_when_both_paths_fail() -> None:
    """Both structured and fallback failures should raise ReformulationError.

    :return: None.
    :raises AssertionError: If the wrong exception is raised.
    """
    llm = MagicMock()
    llm.generate.side_effect = [
        _llm_result("{"),
        _llm_result(""),
    ]
    with pytest.raises(ReformulationError):
        await reformulate_query("x" * 120, llm_service=llm)
