"""HTTP routes for embedding ingest and semantic search."""

from __future__ import annotations

from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.foundation.persistence.session import get_session
from app.generation.rag.schemas import (
    DuplicateIngestResponse,
    ErrorResponse,
    IngestRequest,
    IngestResponse,
    SearchRequest,
    SearchResponse,
)
from app.generation.rag.service import (
    DuplicateDocumentError,
    ingest_budget_document,
    search_chunks,
)
from app.logging_config import get_tracer_logger

router = APIRouter()
_trace = get_tracer_logger()


@router.post(
    "/embeddings/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_200_OK,
    tags=["embeddings"],
    summary="Persist a budget as embedded chunks",
    description=(
        "Chunks one historical budget, embeds components with "
        "``text-embedding-3-small``, and stores ``documents`` + ``chunks`` "
        "in PostgreSQL (pgvector) in a single transaction. Returns ids and "
        "timing only — vectors are not echoed in the response."
    ),
    response_description="Document id and ingest metrics.",
    responses={
        status.HTTP_200_OK: {
            "description": "Document persisted with embedded chunks.",
            "model": IngestResponse,
        },
        status.HTTP_409_CONFLICT: {
            "description": "``source_path`` was already ingested.",
            "model": DuplicateIngestResponse,
        },
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "description": "Request body failed Pydantic validation.",
            "model": ErrorResponse,
        },
        status.HTTP_500_INTERNAL_SERVER_ERROR: {
            "description": "Unexpected OpenAI or database failure.",
            "model": ErrorResponse,
        },
    },
)
async def ingest_embeddings(
    body: IngestRequest,
    session: Annotated[AsyncSession, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> IngestResponse | JSONResponse:
    """Persist one budget document with embedded component chunks.

    :arg body: Ingest payload (``source_path``, ``document_type``, ``content``).
    :arg session: Async database session.
    :arg settings: Application settings.
    :return: Ingest metrics, or a 409 JSON body on duplicate ``source_path``.
    :raises HTTPException: 500 when embedder or persistence fails unexpectedly.
    """
    request_id = str(uuid4())
    _trace.info(
        "embedding.ingest.received",
        request_id=request_id,
        endpoint="POST /embeddings/ingest",
        source_path=body.source_path,
        document_type=body.document_type,
        budget_id=body.content.budget_id,
        component_count=len(body.content.components),
    )
    try:
        return await ingest_budget_document(session, body, settings)
    except DuplicateDocumentError as exc:
        _trace.info(
            "embedding.ingest.duplicate",
            request_id=request_id,
            source_path=body.source_path,
            document_id=exc.document_id,
        )
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={
                "detail": "Document already ingested",
                "document_id": exc.document_id,
            },
        )
    except Exception as exc:  # noqa: BLE001 - map unexpected failures to 500
        await session.rollback()
        _trace.exception(
            "embedding.ingest.failed",
            request_id=request_id,
            error_type=type(exc).__name__,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Embedding provider error",
        ) from exc


@router.post(
    "/search",
    response_model=SearchResponse,
    status_code=status.HTTP_200_OK,
    tags=["embeddings"],
    summary="Semantic search over persisted chunks",
    description=(
        "Embeds the query with ``text-embedding-3-small`` and returns the "
        "``k`` nearest chunks ordered by pgvector cosine distance. No vector "
        "index yet (sequential scan baseline for the live session)."
    ),
    response_description="Ranked nearest chunks with cosine distances.",
    responses={
        status.HTTP_200_OK: {
            "description": "Search completed.",
            "model": SearchResponse,
        },
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "description": "Request body failed Pydantic validation.",
            "model": ErrorResponse,
        },
        status.HTTP_500_INTERNAL_SERVER_ERROR: {
            "description": "Unexpected OpenAI or database failure.",
            "model": ErrorResponse,
        },
    },
)
async def search_embeddings(
    body: SearchRequest,
    session: Annotated[AsyncSession, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> SearchResponse:
    """Run semantic nearest-neighbour search over stored chunks.

    :arg body: Search payload with ``query`` and ``k``.
    :arg session: Async database session.
    :arg settings: Application settings.
    :return: Ranked search hits.
    :raises HTTPException: 500 when embedder or database fails unexpectedly.
    """
    request_id = str(uuid4())
    _trace.info(
        "embedding.search.received",
        request_id=request_id,
        endpoint="POST /search",
        query=body.query,
        k=body.k,
    )
    try:
        return await search_chunks(session, body, settings)
    except Exception as exc:  # noqa: BLE001 - map unexpected failures to 500
        _trace.exception(
            "embedding.search.failed",
            request_id=request_id,
            error_type=type(exc).__name__,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Search provider error",
        ) from exc
