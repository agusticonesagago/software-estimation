"""``POST /v1/retrieval/search`` — metadata-filtered semantic retrieval."""

from __future__ import annotations

import asyncio
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.dependencies import get_embedder
from app.foundation.persistence.session import get_session
from app.generation.rag.errors import RetrievalError
from app.generation.rag.retriever import retrieve
from app.generation.rag.schemas import ErrorResponse, RetrievalRequest, RetrievalResult
from app.logging_config import get_tracer_logger

router = APIRouter(prefix="/v1/retrieval", tags=["retrieval"])
_trace = get_tracer_logger()


@router.post(
    "/search",
    response_model=RetrievalResult,
    status_code=status.HTTP_200_OK,
    summary="Filtered semantic retrieval",
    description=(
        "Embeds ``query_text``, runs cosine k-NN with an optional distance "
        "threshold and metadata filters, and optionally rescores the recall "
        "set with the Session 10 cross-encoder. Soft-fail "
        "(``low_confidence=true``) is a 200, not an error. Hybrid / RRF is "
        "not enabled on this endpoint yet."
    ),
    response_description="Ranked chunks under the relevance threshold.",
    responses={
        status.HTTP_200_OK: {
            "description": "Retrieval completed (may be low-confidence).",
            "model": RetrievalResult,
        },
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "description": "Request body failed Pydantic validation.",
            "model": ErrorResponse,
        },
        status.HTTP_500_INTERNAL_SERVER_ERROR: {
            "description": "Embedder unavailable.",
            "model": ErrorResponse,
        },
        status.HTTP_502_BAD_GATEWAY: {
            "description": "Vector store or embedding failure.",
            "model": ErrorResponse,
        },
    },
)
async def search_retrieval(
    body: RetrievalRequest,
    session: Annotated[AsyncSession, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> RetrievalResult:
    """Return the best chunks for the query with optional rerank.

    :arg body: Retrieval payload.
    :arg session: Async database session.
    :arg settings: Application settings.
    :return: Filtered retrieval result.
    :raises HTTPException: 500 when embedder is missing; 502 on search failure.
    """
    request_id = str(uuid4())
    use_rerank = (
        settings.reranker_enabled if body.rerank is None else body.rerank
    )
    _trace.info(
        "retrieval.search.received",
        request_id=request_id,
        endpoint="POST /v1/retrieval/search",
        query_text=body.query_text,
        top_k=body.top_k,
        distance_threshold=body.distance_threshold,
        rerank=use_rerank,
    )
    embedder = get_embedder()
    if embedder is None:
        _trace.error("retrieval.search.failed", request_id=request_id, reason="no_embedder")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Embedding service is not available.",
        )
    try:
        query_embedding = await asyncio.to_thread(embedder.embed_one, body.query_text)
        result = await retrieve(
            session,
            query_embedding,
            query_text=body.query_text,
            top_k=body.top_k,
            distance_threshold=body.distance_threshold,
            sectors=body.sectors,
            project_year_min=body.project_year_min,
            project_year_max=body.project_year_max,
            chunk_types=body.chunk_types,
            rerank=use_rerank,
            settings=settings,
        )
        _trace.info(
            "retrieval.search.completed",
            request_id=request_id,
            results=len(result.chunks),
            low_confidence=result.low_confidence,
            candidates_evaluated=result.candidates_evaluated,
        )
        return result
    except RetrievalError as exc:
        _trace.error(
            "retrieval.search.failed",
            request_id=request_id,
            error_type=type(exc).__name__,
            error=str(exc)[:300],
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Retrieval failed.",
        ) from exc
    except Exception as exc:  # noqa: BLE001 — embedding/other failures → 502.
        _trace.exception(
            "retrieval.search.failed",
            request_id=request_id,
            error_type=type(exc).__name__,
            error=str(exc)[:300],
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to run retrieval.",
        ) from exc
