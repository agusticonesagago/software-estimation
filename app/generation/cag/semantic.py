"""In-process semantic cache for one-shot estimates.

Uses OpenAI embeddings when available; otherwise stays disabled. Avoids
Redis Stack / redisvl so local CI works without vector modules.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Any

import structlog

from app.domain.schemas.estimation import EstimationRequest

log = structlog.get_logger()


def _cosine(a: list[float], b: list[float]) -> float:
    """Return cosine similarity of two equal-length vectors.

    :arg a: First embedding.
    :arg b: Second embedding.
    :return: Similarity in ``[-1, 1]`` (0.0 if either vector is empty).
    :raises: Does not raise under normal operation.
    """
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


@dataclass
class _Entry:
    """One semantic cache row."""

    bucket: str
    embedding: list[float]
    text: str


class EstimationSemanticCache:
    """Bucketed cosine-similarity cache over description embeddings."""

    def __init__(
        self,
        *,
        openai_client: Any | None,
        embedding_model: str = "text-embedding-3-small",
        threshold: float = 0.92,
        log_only: bool = False,
    ) -> None:
        """Create a semantic cache.

        :arg openai_client: OpenAI client or ``None`` to disable lookups.
        :arg embedding_model: Embedding model id.
        :arg threshold: Minimum cosine similarity for a hit.
        :arg log_only: When true, score and log but never return a hit.
        :return: None.
        :raises: Does not raise under normal operation.
        """
        self.openai_client = openai_client
        self.embedding_model = embedding_model
        self.threshold = threshold
        self.log_only = log_only
        self._entries: list[_Entry] = []
        self._lock = threading.Lock()

    @staticmethod
    def bucket_for(request: EstimationRequest, prompt_version: str) -> str:
        """Build the exact form-option bucket tag.

        :arg request: Estimation request.
        :arg prompt_version: Prompt template version.
        :return: Bucket string.
        :raises: Does not raise under normal operation.
        """
        return (
            f"{prompt_version}:{request.project_type.value}:"
            f"{request.detail_level.value}:{request.output_format.value}"
        )

    def _embed(self, text: str) -> list[float] | None:
        """Embed text via OpenAI; return ``None`` when disabled/failed.

        :arg text: Description to embed.
        :return: Embedding vector or ``None``.
        :raises: Does not raise under normal operation.
        """
        if self.openai_client is None:
            return None
        try:
            response = self.openai_client.embeddings.create(
                model=self.embedding_model,
                input=text,
            )
            return list(response.data[0].embedding)
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "semantic_embed_failed",
                error_type=type(exc).__name__,
                error=str(exc)[:160],
            )
            return None

    def lookup(
        self,
        request: EstimationRequest,
        prompt_version: str,
    ) -> str | None:
        """Return cached estimation text on semantic hit, else ``None``.

        :arg request: Incoming estimation request.
        :arg prompt_version: Prompt version for bucketing.
        :return: Cached free-text estimation or ``None``.
        :raises: Does not raise under normal operation.
        """
        embedding = self._embed(request.description)
        if embedding is None:
            return None
        bucket = self.bucket_for(request, prompt_version)
        best_score = -1.0
        best_text: str | None = None
        with self._lock:
            for entry in self._entries:
                if entry.bucket != bucket:
                    continue
                score = _cosine(embedding, entry.embedding)
                if score > best_score:
                    best_score = score
                    best_text = entry.text
        log.info(
            "semantic_cache_lookup",
            bucket=bucket,
            best_score=round(best_score, 4),
            threshold=self.threshold,
            log_only=self.log_only,
        )
        if best_text is None or best_score < self.threshold:
            return None
        if self.log_only:
            return None
        log.info("cache_hit", kind="semantic", score=round(best_score, 4))
        return best_text

    def store(
        self,
        request: EstimationRequest,
        text: str,
        prompt_version: str,
    ) -> None:
        """Store an estimation text under its form bucket.

        :arg request: Request that produced ``text``.
        :arg text: Free-text estimation to cache.
        :arg prompt_version: Prompt version for bucketing.
        :return: None.
        :raises: Does not raise under normal operation.
        """
        embedding = self._embed(request.description)
        if embedding is None:
            return
        entry = _Entry(
            bucket=self.bucket_for(request, prompt_version),
            embedding=embedding,
            text=text,
        )
        with self._lock:
            self._entries.append(entry)
        log.info("cache_stored", kind="semantic", bucket=entry.bucket)
