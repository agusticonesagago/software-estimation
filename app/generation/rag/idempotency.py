"""Idempotency cache for grounded estimate requests."""

from __future__ import annotations

import threading
import time

import structlog

from app.config import Settings, get_settings
from app.generation.rag.schemas import Estimate

log = structlog.get_logger()

_KEY_PREFIX = "idempotency:estimate:"


class IdempotencyStore:
    """Store grounded :class:`Estimate` results keyed by client idempotency key."""

    def __init__(self, redis_client=None, ttl: int = 86400) -> None:
        """Create a store with optional Redis and an in-memory fallback.

        :arg redis_client: Connected Redis client or ``None`` for memory-only.
        :arg ttl: Entry lifetime in seconds.
        :return: None.
        :raises: Does not raise under normal operation.
        """
        self._redis = redis_client
        self._ttl = ttl
        self._mem: dict[str, tuple[str, float]] = {}
        self._lock = threading.Lock()

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> IdempotencyStore:
        """Build the store, preferring Redis and degrading to the dict fallback.

        :arg settings: Optional settings; defaults to ``get_settings()``.
        :return: Configured ``IdempotencyStore``.
        :raises: Does not raise under normal operation.
        """
        cfg = settings or get_settings()
        redis_client = None
        if cfg.redis_url:
            try:
                import redis

                redis_client = redis.from_url(cfg.redis_url, decode_responses=True)
                redis_client.ping()
            except Exception as exc:  # noqa: BLE001 — fall back to in-memory.
                log.warning(
                    "idempotency_redis_unavailable",
                    reason="setup_failed",
                    error_type=type(exc).__name__,
                )
                redis_client = None
        return cls(redis_client=redis_client, ttl=cfg.idempotency_ttl)

    def get(self, key: str) -> Estimate | None:
        """Return the cached estimate for ``key``, or ``None`` on a miss.

        :arg key: Client idempotency key.
        :return: Cached ``Estimate`` or ``None``.
        :raises: Does not raise under normal operation.
        """
        raw = self._get_raw(key)
        if raw is None:
            return None
        try:
            return Estimate.model_validate_json(raw)
        except Exception:  # noqa: BLE001 — a corrupt entry is a miss.
            self.delete(key)
            return None

    def set(self, key: str, estimate: Estimate) -> None:
        """Cache ``estimate`` under ``key`` with the configured TTL.

        :arg key: Client idempotency key.
        :arg estimate: Grounded estimate to store.
        :return: None.
        :raises: Does not raise under normal operation.
        """
        raw = estimate.model_dump_json()
        if self._redis is not None:
            self._redis.set(_KEY_PREFIX + key, raw, ex=self._ttl)
            return
        with self._lock:
            self._mem[key] = (raw, time.monotonic() + self._ttl)

    def delete(self, key: str) -> None:
        """Remove ``key`` from the store (no-op if absent).

        :arg key: Client idempotency key.
        :return: None.
        :raises: Does not raise under normal operation.
        """
        if self._redis is not None:
            self._redis.delete(_KEY_PREFIX + key)
            return
        with self._lock:
            self._mem.pop(key, None)

    def _get_raw(self, key: str) -> str | None:
        """Fetch the raw JSON payload for ``key``.

        :arg key: Client idempotency key.
        :return: JSON string or ``None``.
        :raises: Does not raise under normal operation.
        """
        if self._redis is not None:
            value = self._redis.get(_KEY_PREFIX + key)
            return value if isinstance(value, str) else None
        now = time.monotonic()
        with self._lock:
            entry = self._mem.get(key)
            if entry is None:
                return None
            raw, expires_at = entry
            if expires_at < now:
                del self._mem[key]
                return None
            return raw
