"""Exact cache Redis optional wiring."""

from __future__ import annotations

from app.generation.cag.cache import EstimationCache


def test_from_url_none_uses_memory() -> None:
    """Empty URL falls back to the in-memory backend.

    :return: None.
    :raises AssertionError: If Redis client is unexpectedly set.
    """
    cache = EstimationCache.from_url(None)
    assert cache.redis is None
    key = EstimationCache.make_key(
        system_prompt="a",
        user_message="b",
        model="m",
        prompt_version="v1",
    )
    cache.set(key, {"text": "ok"})
    assert cache.get(key) == {"text": "ok"}


def test_from_url_fakeredis_when_available() -> None:
    """Accept a fakeredis client through the constructor.

    :return: None.
    :raises AssertionError: If Redis roundtrip fails.
    """
    fakeredis = __import__("fakeredis")
    client = fakeredis.FakeRedis(decode_responses=True)
    cache = EstimationCache(ttl=60, redis_client=client)
    key = EstimationCache.make_key(
        system_prompt="a",
        user_message="b",
        model="m",
        prompt_version="v1",
    )
    cache.set(key, {"text": "redis-ok"})
    assert cache.get(key) == {"text": "redis-ok"}
