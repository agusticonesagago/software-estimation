"""Cross-encoder reranker wrapper (Session 10 prerequisite).

Bi-encoders encode the query and each document separately; a cross-encoder
scores the ``(query, document)`` pair jointly. This module loads the model
lazily and rescores a candidate list — it does not own recall width or fusion.
Hybrid / RRF orchestration is intentionally out of scope here.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import TypeVar

import structlog

from app.config import get_settings

log = structlog.get_logger()

T = TypeVar("T")


class CrossEncoderReranker:
    """Lazily-loaded cross-encoder that rescores ``(query, document)`` pairs."""

    def __init__(self, model_name: str) -> None:
        """Create a reranker bound to ``model_name`` (weights load on first use).

        :arg model_name: Hugging Face / sentence-transformers cross-encoder id.
        :return: None.
        :raises: Does not raise under normal operation.
        """
        self._model_name = model_name
        self._model = None
        self._load_lock = threading.Lock()

    @classmethod
    def from_settings(cls) -> CrossEncoderReranker:
        """Build a reranker using ``Settings.reranker_model``.

        :return: Configured ``CrossEncoderReranker``.
        :raises: Does not raise under normal operation.
        """
        return cls(get_settings().reranker_model)

    @property
    def model_name(self) -> str:
        """Return the configured model identifier.

        :return: Model name string.
        :raises: Does not raise under normal operation.
        """
        return self._model_name

    def load(self) -> None:
        """Force-load the model now (verify script / warmup).

        :return: None.
        :raises Exception: Propagates download / load failures from the library.
        """
        self._ensure_loaded()

    def _ensure_loaded(self):
        """Load the cross-encoder once under a lock.

        :return: The loaded ``CrossEncoder`` instance.
        :raises Exception: Propagates model download / init failures.
        """
        if self._model is not None:
            return self._model
        with self._load_lock:
            if self._model is not None:
                return self._model
            from sentence_transformers import CrossEncoder

            started = time.perf_counter()
            self._model = CrossEncoder(self._model_name)
            log.info(
                "reranker_loaded",
                model=self._model_name,
                load_ms=int((time.perf_counter() - started) * 1000),
            )
            return self._model

    def score(self, query: str, documents: list[str]) -> list[float]:
        """Score ``query`` against each document (higher = more relevant).

        :arg query: Natural-language query text.
        :arg documents: Candidate document texts in input order.
        :return: One float score per document, same order as ``documents``.
        :raises Exception: Propagates model load / predict failures.
        """
        if not documents:
            return []
        model = self._ensure_loaded()
        pairs = [(query, document) for document in documents]
        started = time.perf_counter()
        scores = model.predict(pairs)
        log.info(
            "reranker_scored",
            model=self._model_name,
            pairs=len(pairs),
            score_ms=int((time.perf_counter() - started) * 1000),
        )
        return [float(score) for score in scores]

    def rerank(
        self,
        query: str,
        candidates: list[T],
        *,
        top_n: int,
        text_of: Callable[[T], str] = lambda candidate: candidate.content,
    ) -> list[T]:
        """Reorder ``candidates`` by cross-encoder score and keep ``top_n``.

        :arg query: Query text scored jointly with each candidate.
        :arg candidates: Recall-set items (any shape; use ``text_of``).
        :arg top_n: Maximum number of items to return after rescoring.
        :arg text_of: Extracts document text from a candidate.
        :return: Top ``top_n`` candidates in descending relevance order.
        :raises Exception: Propagates model load / predict failures.
        """
        if not candidates:
            return []
        scores = self.score(query, [text_of(candidate) for candidate in candidates])
        ranked = sorted(
            zip(candidates, scores, strict=True),
            key=lambda pair: pair[1],
            reverse=True,
        )
        return [candidate for candidate, _score in ranked[:top_n]]
