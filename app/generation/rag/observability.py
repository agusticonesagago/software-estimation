"""Per-stage structured logging for the RAG pipeline."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import structlog

log = structlog.get_logger()


@contextmanager
def log_stage(stage: str, request_id: str, **context: Any) -> Iterator[None]:
    """Log started / completed / failed events for one pipeline stage.

    :arg stage: Stage name (e.g. ``reformulation``).
    :arg request_id: Correlates all stages of one request.
    :arg context: Extra structured fields attached to every event.
    :return: Context manager yielding ``None``.
    :raises Exception: Re-raises whatever the wrapped body raises.
    """
    log.info("stage.started", stage=stage, request_id=request_id, **context)
    started = time.perf_counter()
    try:
        yield
    except Exception as exc:
        duration_ms = int((time.perf_counter() - started) * 1000)
        log.error(
            "stage.failed",
            stage=stage,
            request_id=request_id,
            duration_ms=duration_ms,
            error_type=type(exc).__name__,
            error=str(exc)[:300],
            **context,
        )
        raise
    duration_ms = int((time.perf_counter() - started) * 1000)
    log.info(
        "stage.completed",
        stage=stage,
        request_id=request_id,
        duration_ms=duration_ms,
        **context,
    )
