"""Exact-match cache for one-shot estimation responses.

Default backend is process-local memory (CI / tests without Redis). When
``REDIS_URL`` is set, uses redis-py with the same keying scheme.
"""

from __future__ import annotations

import hashlib
import json
import threading
from typing import Any

import structlog

log = structlog.get_logger()


class EstimationCache:
    """Deterministic exact-match cache keyed by prompt + model knobs."""

    def __init__(self, *, ttl: int = 86400, redis_client: Any | None = None) -> None:
        """Create an exact-match cache.

        :arg ttl: Time-to-live in seconds for Redis entries.
        :arg redis_client: Optional redis client (``decode_responses=True``).
        :return: None.
        :raises: Does not raise under normal operation.
        """
        self.ttl = ttl
        self.redis = redis_client
        self._memory: dict[str, str] = {}
        self._lock = threading.Lock()

    @classmethod
    def from_url(cls, url: str | None, ttl: int = 86400) -> EstimationCache:
        """Build a cache from an optional Redis URL.

        :arg url: Redis URL or ``None`` / empty for in-memory only.
        :arg ttl: Redis TTL seconds.
        :return: Configured ``EstimationCache``.
        :raises: Does not raise under normal operation (falls back to memory).
        """
        if not url:
            return cls(ttl=ttl, redis_client=None)
        try:
            import redis

            client = redis.from_url(url, decode_responses=True)
            client.ping()
            return cls(ttl=ttl, redis_client=client)
        except Exception as exc:  # noqa: BLE001 - keep API usable without Redis
            log.warning(
                "exact_cache_redis_unavailable",
                error_type=type(exc).__name__,
                error=str(exc)[:160],
            )
            return cls(ttl=ttl, redis_client=None)

    @staticmethod
    def make_key(
        *,
        system_prompt: str,
        user_message: str,
        model: str,
        prompt_version: str,
    ) -> str:
        """Build a stable SHA-256 cache key.

        :arg system_prompt: Rendered system prompt.
        :arg user_message: Rendered user prompt.
        :arg model: Model id used for generation.
        :arg prompt_version: Template version string.
        :return: Key prefixed with ``estimation:``.
        :raises: Does not raise under normal operation.
        """
        payload = json.dumps(
            {
                "system_prompt": system_prompt,
                "user_message": user_message,
                "model": model,
                "prompt_version": prompt_version,
            },
            sort_keys=True,
        )
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return f"estimation:{digest}"

    def get(self, key: str) -> dict[str, Any] | None:
        """Return a cached payload or ``None``.

        :arg key: Cache key from ``make_key``.
        :return: Parsed JSON dict or ``None``.
        :raises: Does not raise under normal operation.
        """
        try:
            if self.redis is not None:
                cached = self.redis.get(key)
            else:
                with self._lock:
                    cached = self._memory.get(key)
        except Exception as exc:  # noqa: BLE001
            log.warning("cache_get_failed", error=str(exc)[:160])
            return None
        if cached:
            log.info("cache_hit", kind="exact", key_prefix=key[:24])
            return json.loads(cached)
        log.info("cache_miss", kind="exact", key_prefix=key[:24])
        return None

    def set(self, key: str, response: dict[str, Any]) -> None:
        """Store a response payload.

        :arg key: Cache key.
        :arg response: JSON-serializable payload.
        :return: None.
        :raises: Does not raise under normal operation.
        """
        blob = json.dumps(response)
        try:
            if self.redis is not None:
                self.redis.setex(key, self.ttl, blob)
            else:
                with self._lock:
                    self._memory[key] = blob
            log.info("cache_stored", kind="exact", key_prefix=key[:24], ttl=self.ttl)
        except Exception as exc:  # noqa: BLE001
            log.warning("cache_set_failed", error=str(exc)[:160])
