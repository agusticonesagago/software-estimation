"""Unit tests for embedding DI factories."""

from __future__ import annotations

from unittest.mock import patch

from app.dependencies import get_chunker, get_embedder
from app.embedding_pipeline.chunker import JSONStructuralChunker


def test_get_chunker_returns_structural_chunker() -> None:
    """``get_chunker`` should return a ``JSONStructuralChunker``.

    :return: None.
    :raises AssertionError: If the factory type is wrong.
    """
    get_chunker.cache_clear()
    assert isinstance(get_chunker(), JSONStructuralChunker)
    get_chunker.cache_clear()


def test_get_embedder_none_without_openai_key() -> None:
    """``get_embedder`` should return ``None`` when no OpenAI key is set.

    :return: None.
    :raises AssertionError: If embedder is unexpectedly created.
    """
    get_embedder.cache_clear()
    with patch("app.dependencies.get_settings") as settings_factory:
        settings_factory.return_value.openai_api_key = None
        assert get_embedder() is None
    get_embedder.cache_clear()
