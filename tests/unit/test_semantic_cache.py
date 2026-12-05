"""Unit tests for in-process semantic cache."""

from __future__ import annotations

from unittest.mock import MagicMock

from app.generation.cag.semantic import EstimationSemanticCache, _cosine
from app.domain.schemas.estimation import (
    DetailLevel,
    EstimationRequest,
    OutputFormat,
    ProjectType,
)


def _request(description: str = "x" * 80) -> EstimationRequest:
    """Build a typed request for semantic cache tests.

    :arg description: Description text.
    :return: Estimation request.
    :raises: Does not raise under normal operation.
    """
    return EstimationRequest(
        description=description,
        project_type=ProjectType.WEB_SAAS,
        detail_level=DetailLevel.MEDIUM,
        output_format=OutputFormat.PHASES_TABLE,
    )


def test_cosine_identical_vectors() -> None:
    """Identical vectors score 1.0.

    :return: None.
    :raises AssertionError: If similarity is wrong.
    """
    assert abs(_cosine([1.0, 0.0], [1.0, 0.0]) - 1.0) < 1e-9


def test_semantic_cache_hit_with_mock_embeddings() -> None:
    """Return stored text when cosine similarity clears the threshold.

    :return: None.
    :raises AssertionError: If lookup misses.
    """
    client = MagicMock()
    embedding = MagicMock()
    embedding.embedding = [1.0, 0.0, 0.0]
    client.embeddings.create.return_value = MagicMock(data=[embedding])
    cache = EstimationSemanticCache(
        openai_client=client,
        threshold=0.9,
        log_only=False,
    )
    req = _request("Build a SaaS inventory tool for retailers with alerts.")
    cache.store(req, "## Estimation: Inventory", "v1")
    hit = cache.lookup(req, "v1")
    assert hit == "## Estimation: Inventory"


def test_semantic_cache_log_only_never_returns() -> None:
    """Score but do not return hits when log_only is enabled.

    :return: None.
    :raises AssertionError: If a hit leaks through.
    """
    client = MagicMock()
    embedding = MagicMock()
    embedding.embedding = [1.0, 0.0]
    client.embeddings.create.return_value = MagicMock(data=[embedding])
    cache = EstimationSemanticCache(
        openai_client=client,
        threshold=0.5,
        log_only=True,
    )
    req = _request("Build a SaaS inventory tool for retailers with alerts.")
    cache.store(req, "## Estimation: Inventory", "v1")
    assert cache.lookup(req, "v1") is None
