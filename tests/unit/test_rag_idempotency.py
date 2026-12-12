"""Unit tests for the in-memory idempotency store."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app.generation.rag.idempotency import IdempotencyStore
from app.generation.rag.schemas import Estimate


def test_idempotency_roundtrip() -> None:
    """Set + get should round-trip an Estimate.

    :return: None.
    :raises AssertionError: If cached payload differs.
    """
    store = IdempotencyStore(redis_client=None, ttl=60)
    estimate = Estimate(confidence="medium", reasoning="ok", total_engineer_days=5)
    store.set("abc", estimate)
    loaded = store.get("abc")
    assert loaded is not None
    assert loaded.total_engineer_days == 5
    store.delete("abc")
    assert store.get("abc") is None


def test_idempotency_corrupt_entry_is_miss() -> None:
    """Corrupt JSON should delete the key and return None.

    :return: None.
    :raises AssertionError: If corrupt entry is not treated as a miss.
    """
    store = IdempotencyStore(redis_client=None, ttl=60)
    store._mem["bad"] = ("{not-json", 10**12)
    assert store.get("bad") is None


def test_idempotency_from_settings_falls_back_when_redis_fails() -> None:
    """Redis setup failure should fall back to memory.

    :return: None.
    :raises AssertionError: If redis client is still attached.
    """
    settings = SimpleNamespace(redis_url="redis://localhost:6379/0", idempotency_ttl=30)
    with patch("redis.from_url", side_effect=RuntimeError("no redis")):
        store = IdempotencyStore.from_settings(settings)
    assert store._redis is None


def test_idempotency_redis_backend() -> None:
    """Redis-backed get/set/delete should call the client.

    :return: None.
    :raises AssertionError: If redis methods are not used.
    """
    redis_client = MagicMock()
    redis_client.get.return_value = Estimate(
        confidence="low", reasoning="r", total_engineer_days=1
    ).model_dump_json()
    store = IdempotencyStore(redis_client=redis_client, ttl=10)
    loaded = store.get("k")
    assert loaded is not None
    store.set("k", loaded)
    store.delete("k")
    redis_client.set.assert_called_once()
    redis_client.delete.assert_called_once()
