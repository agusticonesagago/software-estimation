"""Unit tests for exact-match estimation cache."""

from __future__ import annotations

from app.generation.cag.cache import EstimationCache


def test_exact_cache_roundtrip_memory() -> None:
    """Store and load a payload from the in-memory backend.

    :return: None.
    :raises AssertionError: If hit/miss behavior is wrong.
    """
    cache = EstimationCache()
    key = EstimationCache.make_key(
        system_prompt="sys",
        user_message="usr",
        model="gpt-4o-mini",
        prompt_version="v1",
    )
    assert cache.get(key) is None
    cache.set(key, {"text": "hello", "provider": "openai", "model": "gpt-4o-mini"})
    hit = cache.get(key)
    assert hit is not None
    assert hit["text"] == "hello"
